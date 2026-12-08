"""Classifier performance metrics, baseline and calibration."""
from .settings import COMPARISONS, CV_GROUP_KEY, DEG_LFC, DEG_PADJ, GROUP_KEY, MAIN_DIAGNOSIS, MAIN_SEX, ML_SUBSAMPLE, N_PERM, N_SPLITS, RES, SEED, XGB_PARAMS, filter_cohort, np, os, pd, sc, sparse
from .classifier import LabelEncoder, StratifiedGroupKFold, roc_auc_score, xgb

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             recall_score, confusion_matrix, brier_score_loss)

METRICS = ["roc_auc", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1", "brier"]


def _metrics(y, prob):
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(
        roc_auc=roc_auc_score(y, prob) if len(np.unique(y)) == 2 else np.nan,
        accuracy=accuracy_score(y, pred),
        balanced_accuracy=balanced_accuracy_score(y, pred),
        sensitivity=recall_score(y, pred, pos_label=1, zero_division=0),
        specificity=recall_score(y, pred, pos_label=0, zero_division=0),
        f1=f1_score(y, pred, zero_division=0),
        brier=brier_score_loss(y, prob),
        TP=int(tp), FP=int(fp), TN=int(tn), FN=int(fn))


def classify_metrics(tag):
    adata = sc.read_h5ad(f"{RES}/{tag}_integrated.h5ad")
    a = filter_cohort(adata, sex=MAIN_SEX, diagnosis=MAIN_DIAGNOSIS)
    del adata
    if a.n_obs > ML_SUBSAMPLE:
        sc.pp.subsample(a, n_obs=ML_SUBSAMPLE, random_state=SEED)
    le = LabelEncoder()
    y = le.fit_transform(a.obs["brain_region"].astype(str).values)
    groups = a.obs[CV_GROUP_KEY].astype(str).values if CV_GROUP_KEY in a.obs else a.obs[GROUP_KEY].astype(str).values
    a = a[:, [g for g in a.var_names if not g.upper().startswith("MT-")]].copy()
    Xall = a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X)
    pos = {g: i for i, g in enumerate(a.var_names)}

    min_groups = pd.Series(groups).groupby(y).nunique().min()
    n_splits = max(2, int(min(N_SPLITS, min_groups)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    models = ["xgboost", "logistic_regression"]
    oof = {m: np.full(len(y), np.nan) for m in models}
    fold_rows = []
    for k, (tr, te) in enumerate(sgkf.split(Xall, y, groups), 1):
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
        Xtr, Xte = Xall[tr][:, fi], Xall[te][:, fi]
        oof["xgboost"][te] = xgb.XGBClassifier(**XGB_PARAMS).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
        oof["logistic_regression"][te] = make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
        for name in models:
            fold_rows.append(dict(comparison=tag, model=name, fold=k, n_genes=len(feats),
                                  test_persons=len(set(groups[te])), test_nuclei=len(te),
                                  **_metrics(y[te], oof[name][te])))
        print(f"   {tag} fold {k}/{n_splits}: {len(feats)} genes, "
              f"XGBoost AUC={fold_rows[-2]['roc_auc']:.3f}, logistic regression AUC={fold_rows[-1]['roc_auc']:.3f}")

    folds = pd.DataFrame(fold_rows)
    summary, calibration = [], []
    for name in models:
        f = folds[folds["model"] == name] if len(folds) else folds
        done = ~np.isnan(oof[name])
        if len(f) == 0:
            continue
        pooled = _metrics(y[done], oof[name][done])
        per_person = (pd.DataFrame({"g": groups[done], "y": y[done], "p": oof[name][done]})
                      .groupby(["g", "y"], as_index=False)["p"].mean())      # one unit = donor x region
        pm = _metrics(per_person["y"].values, per_person["p"].values)
        row = dict(comparison=tag, model=name, folds=len(f), nuclei_tested=int(done.sum()),
                   persons=len(set(groups)), class_0=le.classes_[0], class_1_positive=le.classes_[1])
        for c in METRICS:
            row[f"{c}_mean"] = f[c].mean()
            row[f"{c}_sd"] = f[c].std(ddof=1) if len(f) > 1 else np.nan
        row.update({f"pooled_{c}": pooled[c] for c in ["TP", "FP", "TN", "FN"]})
        row.update(person_level_units=len(per_person), person_level_accuracy=pm["accuracy"],
                   person_level_auc=pm["roc_auc"])
        summary.append(row)
        cal = pd.DataFrame({"p": oof[name][done], "y": y[done]})
        cal["bin"] = pd.qcut(cal["p"], 10, labels=False, duplicates="drop")
        cal = cal.groupby("bin").agg(mean_predicted=("p", "mean"), observed_fraction=("y", "mean"),
                                     nuclei=("y", "size")).reset_index()
        cal.insert(0, "model", name)
        cal.insert(0, "comparison", tag)
        calibration.append(cal)
    return folds, pd.DataFrame(summary), calibration


def run(force=False):
    B_OUT = ["classifier_metrics_summary.csv", "classifier_metrics_per_fold.csv", "classifier_calibration.csv"]
    if force or not all(os.path.exists(f"{RES}/{f}") for f in B_OUT):
        parts = [classify_metrics(tag) for tag, _, _, _ in COMPARISONS]
        pd.concat([p[1] for p in parts], ignore_index=True).to_csv(f"{RES}/{B_OUT[0]}", index=False)
        pd.concat([p[0] for p in parts], ignore_index=True).to_csv(f"{RES}/{B_OUT[1]}", index=False)
        pd.concat([c for p in parts for c in p[2]], ignore_index=True).to_csv(f"{RES}/{B_OUT[2]}", index=False)
    else:
        print("classifier metrics: found, skipped")

    clf_summary = pd.read_csv(f"{RES}/{B_OUT[0]}")
    show = ["comparison", "model", "folds", "roc_auc_mean", "roc_auc_sd", "balanced_accuracy_mean",
            "sensitivity_mean", "specificity_mean", "f1_mean", "brier_mean",
            "pooled_TP", "pooled_FP", "pooled_TN", "pooled_FN", "person_level_accuracy"]
    print("\n" + clf_summary[show].round(3).to_string(index=False))
    main_run = f"{RES}/classification_{N_PERM}perm.csv"
    if os.path.exists(main_run):
        print("\nMain run, for comparison (same folds):")
        print(pd.read_csv(main_run)[["tag", "auc"]].round(3).to_string(index=False))
