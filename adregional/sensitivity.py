"""Leave-one-dataset-out analysis."""
from .settings import MAIN_DIAGNOSIS, MAIN_SEX, RES, WATCH_GENES, filter_cohort, np, pd, sc
from .differential_expression import deg_one

# ---- LEAVE-ONE-DATASET-OUT (nucleus-level DEGs)
from scipy.stats import spearmanr


def lodo(tag, rf, rs, watch=None):
    watch = WATCH_GENES if watch is None else watch
    adata = sc.read_h5ad(f"{RES}/{tag}_integrated.h5ad")
    a = filter_cohort(adata, sex=MAIN_SEX, diagnosis=MAIN_DIAGNOSIS)
    del adata
    full = deg_one(a, rf, rs, diagnosis=MAIN_DIAGNOSIS, sex=MAIN_SEX).set_index("gene")
    full_sig = set(full[full["significant"]].index)
    rows = []
    for ds in sorted(a.obs["dataset_id"].unique()):
        sub = a[a.obs["dataset_id"] != ds].copy()
        if sub.obs["brain_region"].nunique() < 2:
            continue
        d = deg_one(sub, rf, rs, diagnosis=MAIN_DIAGNOSIS, sex=MAIN_SEX).set_index("gene")
        sig = set(d[d["significant"]].index)
        jac = len(full_sig & sig) / len(full_sig | sig) if (full_sig | sig) else 0
        common = list(full_sig & set(d.index))
        rho = spearmanr(full.loc[common, "log2fc"], d.loc[common, "log2fc"]).correlation \
            if len(common) > 2 else np.nan
        row = dict(dataset_removed=ds, jaccard=round(jac, 3),
                   spearman_log2fc=round(float(rho), 3) if rho == rho else np.nan)
        for w in watch:
            row[w] = "kept" if (w in sig) else "lost"
        rows.append(row)
    pd.DataFrame(rows).to_csv(f"{RES}/lodo_{tag}.csv", index=False)
    print(f"{tag}: leave-one-dataset-out done ({len(rows)} datasets removed in turn)")
    del a
