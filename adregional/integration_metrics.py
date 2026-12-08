"""Batch silhouette, NMI and ARI."""
from .settings import BATCH_KEY, COMPARISONS, RES, np, pd, sc

# ---- INTEGRATION METRICS (batch silhouette + NMI + ARI)
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, silhouette_samples


def batch_asw(a, emb):
    """Mean of 1 - |silhouette of batch| within each cell type (higher = better mixing of batches)."""
    X = a.obsm[emb]; lab = a.obs["cell_type"].values; bat = a.obs[BATCH_KEY].values
    scores = []
    for ct in np.unique(lab):
        m = lab == ct
        if m.sum() < 10 or len(np.unique(bat[m])) < 2:
            continue
        try:
            scores.append(np.mean(1 - np.abs(silhouette_samples(X[m], bat[m]))))
        except Exception:
            pass
    return float(np.mean(scores)) if scores else np.nan


def integration_metrics():
    rows = []
    for tag, _, _, lab in COMPARISONS:
        a = sc.read_h5ad(f"{RES}/{tag}_integrated.h5ad")
        rows.append(dict(
            Comparison=lab,
            Before=round(batch_asw(a, "X_pca"), 3),
            After=round(batch_asw(a, "X_scVI"), 3),
            NMI=round(normalized_mutual_info_score(a.obs["leiden"], a.obs["cell_type"]), 3),
            ARI=round(adjusted_rand_score(a.obs["leiden"], a.obs["cell_type"]), 3)))
        print(rows[-1]); del a
    pd.DataFrame(rows).to_csv(f"{RES}/integration_quality.csv", index=False)
