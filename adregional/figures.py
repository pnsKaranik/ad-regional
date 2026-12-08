"""UMAP, volcano, UpSet, heatmap and SHAP figures."""
from .settings import COMPARISONS, DEG_LFC, DEG_PADJ, MAIN_DIAGNOSIS, MAIN_SEX, ML_SUBSAMPLE, RES, SEED, SHAP_TOP, XGB_PARAMS, filter_cohort, np, pd, sc, sparse
from .classifier import LabelEncoder, shap, xgb

# ---- FIGURES (UMAP / volcano / UpSet / heatmap / SHAP)
import matplotlib.pyplot as plt
plt.rcParams["savefig.dpi"] = 300


def fig_umap_balanced():
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(len(COMPARISONS), 4, figsize=(28, 6.3 * len(COMPARISONS)), squeeze=False)
    for i, (tag, _, _, _) in enumerate(COMPARISONS):
        a = sc.read_h5ad(f"{RES}/{tag}_integrated.h5ad")
        n = a.obs["brain_region"].value_counts().min()
        idx = []
        for reg in a.obs["brain_region"].unique():
            sub = np.where(a.obs["brain_region"].values == reg)[0]
            idx.extend(rng.choice(sub, min(n, len(sub)), replace=False))
        ab = a[np.sort(idx)].copy()
        panels = [("X_umap_before", "brain_region", "Before"),
                  ("X_umap_after",  "brain_region", "After"),
                  ("X_umap_before", "cell_type",    "Before"),
                  ("X_umap_after",  "cell_type",    "After")]
        for k, (emb, color, when) in enumerate(panels):
            ab.obsm["X_umap"] = ab.obsm[emb]
            sc.pl.umap(ab, color=color, ax=axes[i, k], show=False,
                       title=(when if i == 0 else ""), frameon=False, size=8,
                       legend_loc=("right margin" if k in (1, 3) else None))
        axes[i, 0].text(-0.18, 0.5, chr(65 + i), transform=axes[i, 0].transAxes,
                        fontsize=24, fontweight="bold")
        del a, ab
    plt.tight_layout(); plt.savefig(f"{RES}/FIG1_umap.png", bbox_inches="tight"); plt.close()


def fig_shap():
    fig, axes = plt.subplots(1, len(COMPARISONS), figsize=(8 * len(COMPARISONS), 8), squeeze=False)
    axes = axes[0]
    for i, (tag, rf, rs, lab) in enumerate(COMPARISONS):
        a = sc.read_h5ad(f"{RES}/{tag}_integrated.h5ad")
        a = filter_cohort(a, sex=MAIN_SEX, diagnosis=MAIN_DIAGNOSIS)
        deg = pd.read_csv(f"{RES}/deg_{tag}.csv")
        feats = [g for g in deg[deg["significant"]]["gene"]
                 if not g.upper().startswith("MT-") and g in a.var_names]
        if len(feats) < 2:
            axes[i].set_title(f"{chr(65+i)}. {lab}"); axes[i].axis("off"); del a; continue
        if a.n_obs > 2 * ML_SUBSAMPLE:
            sc.pp.subsample(a, n_obs=2 * ML_SUBSAMPLE, random_state=SEED)
        X = a[:, feats].X; X = X.toarray() if sparse.issparse(X) else np.asarray(X)
        y = LabelEncoder().fit_transform(a.obs["brain_region"].astype(str).values)
        m = xgb.XGBClassifier(**XGB_PARAMS); m.fit(X, y)
        sv = shap.TreeExplainer(m).shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        plt.sca(axes[i])
        shap.summary_plot(sv, X, feature_names=feats, max_display=SHAP_TOP, show=False,
                          plot_size=None, color_bar=(i == len(COMPARISONS) - 1))
        axes[i].set_title(f"{chr(65+i)}. {lab}", fontweight="bold")
        del a
    plt.tight_layout(); plt.savefig(f"{RES}/FIG5_shap.png", bbox_inches="tight"); plt.close()
