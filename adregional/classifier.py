"""XGBoost classifier with donor-grouped cross-validation, permutation test and SHAP."""
from .settings import BATCH_KEY, COMPARISONS, CV_GROUP_KEY, DEG_LFC, DEG_PADJ, GROUP_KEY, MAIN_DIAGNOSIS, MAIN_SEX, ML_SUBSAMPLE, N_PERM, N_SPLITS, PERM_N_FEATURES, RES, SEED, SHAP_TOP, XGB_PARAMS, filter_cohort, np, pd, sc, sparse

# ---- XGBoost + SHAP (donor-grouped CV, features selected inside each fold, permutation test)
import xgboost as xgb, shap
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score


def _cv_auc(X, y, groups, n_splits):
    """Mean out-of-fold AUC of XGBoost with donor-grouped folds. NaN if no fold has both classes."""
    aucs = []
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for tr, te in sgkf.split(X, y, groups):
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            continue
        m = xgb.XGBClassifier(**XGB_PARAMS).fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs)) if aucs else np.nan


def classify(tag, rf, rs, n_perm=None, n_splits=None):
    """Region classifier with donor-grouped folds; genes are selected inside each training fold.
    The permutation test shuffles region labels between libraries and uses the most variable genes."""
    n_perm = N_PERM if n_perm is None else n_perm
    n_splits = N_SPLITS if n_splits is None else n_splits
    adata = sc.read_h5ad(f"{RES}/{tag}_integrated.h5ad")
    a = filter_cohort(adata, sex=MAIN_SEX, diagnosis=MAIN_DIAGNOSIS)
    del adata
    if a.n_obs > ML_SUBSAMPLE:
        sc.pp.subsample(a, n_obs=ML_SUBSAMPLE, random_state=SEED)
    y = LabelEncoder().fit_transform(a.obs["brain_region"].astype(str).values)
    groups = a.obs[CV_GROUP_KEY].astype(str).values if CV_GROUP_KEY in a.obs else a.obs[GROUP_KEY].astype(str).values
    library = a.obs[BATCH_KEY].astype(str).values
    nonmt = [g for g in a.var_names if not g.upper().startswith("MT-")]
    a = a[:, nonmt].copy()
    Xall = a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X)
    var = np.array(a.var_names)
    pos = {g: i for i, g in enumerate(var)}

    min_groups = pd.Series(groups).groupby(y).nunique().min()
    n_splits = max(2, int(min(n_splits, min_groups)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    aucs, top_sets, freq = [], [], {}
    for tr, te in sgkf.split(Xall, y, groups):
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            continue
        assert not (set(groups[tr]) & set(groups[te])), "a person is in both training and test data"
        atr = a[tr].copy()
        sc.tl.rank_genes_groups(atr, "brain_region", method="wilcoxon")
        dtr = sc.get.rank_genes_groups_df(atr, group=None)
        feats = dtr[(dtr["pvals_adj"] < DEG_PADJ) &
                    (dtr["logfoldchanges"].abs() > DEG_LFC)]["names"].unique().tolist()
        feats = [f for f in feats if f in pos]
        if len(feats) < 2:
            continue
        fi = [pos[f] for f in feats]
        m = xgb.XGBClassifier(**XGB_PARAMS).fit(Xall[tr][:, fi], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(Xall[te][:, fi])[:, 1]))
        te_s = te[:2000] if len(te) > 2000 else te
        sv = shap.TreeExplainer(m).shap_values(Xall[te_s][:, fi])
        if isinstance(sv, list):
            sv = sv[1]
        imp = np.abs(sv).mean(0)
        top = set(np.array(feats)[np.argsort(imp)[::-1][:SHAP_TOP]])
        top_sets.append(top)
        for g in top:
            freq[g] = freq.get(g, 0) + 1
    auc = float(np.mean(aucs)) if aucs else np.nan

    # permutation test on a label-free feature set
    keep = np.argsort(Xall.var(axis=0))[::-1][:min(PERM_N_FEATURES, Xall.shape[1])]
    Xp = np.ascontiguousarray(Xall[:, keep])
    auc_ref = _cv_auc(Xp, y, groups, n_splits)
    lib_label = pd.Series(y).groupby(library).first()
    rng = np.random.default_rng(SEED)
    perm_aucs = []
    for _ in range(n_perm):
        shuffled = dict(zip(lib_label.index, rng.permutation(lib_label.values)))
        yp = np.array([shuffled[l] for l in library])
        v = _cv_auc(Xp, yp, groups, n_splits)
        if v == v:
            perm_aucs.append(v)
    perm_p = (1 + np.sum(np.array(perm_aucs) >= auc_ref)) / (1 + len(perm_aucs)) \
        if perm_aucs and auc_ref == auc_ref else np.nan

    jac = []
    for i in range(len(top_sets)):
        for j in range(i + 1, len(top_sets)):
            u = top_sets[i] | top_sets[j]
            if u:
                jac.append(len(top_sets[i] & top_sets[j]) / len(u))
    (pd.Series(freq, dtype=float) / max(1, len(top_sets))).sort_values(ascending=False).to_csv(f"{RES}/shap_freq_{tag}.csv")
    print(f"{tag}: AUC={auc:.3f} (folds={len(aucs)}), label-free AUC={auc_ref:.3f}, perm_p={perm_p:.3f} "
          f"({len(perm_aucs)} permutations)" + (f", SHAP Jaccard={np.mean(jac):.2f}" if jac else ""))
    del a, Xall, Xp
    return dict(tag=tag, auc=auc, auc_label_free_features=auc_ref, perm_p=perm_p, n_permutations=len(perm_aucs),
                jaccard=float(np.mean(jac)) if jac else np.nan, n_folds=len(aucs))


def run_classification():
    rows = [classify(tag, rf, rs) for tag, rf, rs, _ in COMPARISONS]
    pd.DataFrame(rows).to_csv(f"{RES}/classification_{N_PERM}perm.csv", index=False)
