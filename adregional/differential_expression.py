"""Nucleus-level Wilcoxon test and donor-level confirmation."""
from .settings import COMPARISONS, DEG_LFC, DEG_PADJ, GROUP_KEY, MAIN_DIAGNOSIS, MAIN_SEX, PB_FDR, RES, filter_cohort, np, pd, sc, sparse

def deg_one(adata, rf, rs, diagnosis=None, sex=None):
    sub = filter_cohort(adata, sex=sex, diagnosis=diagnosis)
    if sub.obs["brain_region"].nunique() < 2:
        return pd.DataFrame()
    sc.tl.rank_genes_groups(sub, "brain_region", groups=[rf], reference=rs, method="wilcoxon")
    d = sc.get.rank_genes_groups_df(sub, group=rf).rename(columns={
        "names": "gene", "logfoldchanges": "log2fc", "pvals_adj": "padj", "pvals": "pval"})
    d["significant"] = (d["padj"] < DEG_PADJ) & (d["log2fc"].abs() > DEG_LFC)
    return d[["gene", "scores", "log2fc", "pval", "padj", "significant"]]


def run_deg():
    for tag, rf, rs, _ in COMPARISONS:
        adata = sc.read_h5ad(f"{RES}/{tag}_integrated.h5ad")
        d = deg_one(adata, rf, rs, diagnosis=MAIN_DIAGNOSIS, sex=MAIN_SEX)
        d.to_csv(f"{RES}/deg_{tag}.csv", index=False)
        print(f"{tag}: {int(d['significant'].sum())} nucleus-level DEGs")
        del adata


# ---- DONOR-LEVEL PSEUDOBULK CONFIRMATION OF THE WILCOXON DEGs
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests


def pseudobulk_confirm(tag, rf, rs):
    a = sc.read_h5ad(f"{RES}/{tag}_integrated.h5ad")
    a = filter_cohort(a, sex=MAIN_SEX, diagnosis=MAIN_DIAGNOSIS)
    deg = pd.read_csv(f"{RES}/deg_{tag}.csv")
    genes = [g for g in deg[deg["significant"]]["gene"] if g in a.var_names]

    cnt = a.layers["counts"]
    cnt = cnt.tocsr() if sparse.issparse(cnt) else sparse.csr_matrix(cnt)
    unit = (a.obs[GROUP_KEY].astype(str) + "|" + a.obs["brain_region"].astype(str)).values
    codes, units = pd.factorize(unit)
    S = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(units), len(codes)))
    pb = np.asarray((S @ cnt).todense())                              # donor x region units, summed raw counts
    logcpm = pd.DataFrame(np.log1p(pb / pb.sum(axis=1, keepdims=True) * 1e6), columns=list(a.var_names), index=units)
    region = np.array([u.split("|", 1)[1] for u in units])

    rows = []
    for g in genes:
        x = logcpm.loc[region == rf, g].values
        y = logcpm.loc[region == rs, g].values
        if len(x) < 2 or len(y) < 2:
            continue
        t, p = ttest_ind(x, y, equal_var=False)
        rows.append((g, float(np.mean(x) - np.mean(y)), float(p)))
    out = pd.DataFrame(rows, columns=["gene", "pb_logFC", "pb_p"]).dropna()
    if len(out):
        out["pb_padj"] = multipletests(out["pb_p"], method="fdr_bh")[1]
        out["pb_confirmed"] = out["pb_padj"] < PB_FDR
    out.to_csv(f"{RES}/pseudobulk_{tag}.csv", index=False)
    nconf = int(out["pb_confirmed"].sum()) if len(out) else 0
    print(f"{tag}: {nconf}/{len(out)} confirmed at donor level (FDR<{PB_FDR})")
    del a
