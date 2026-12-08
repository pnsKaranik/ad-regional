"""Table S1 and the numbers of Figure 1."""
from .settings import COMPARISONS, DESIGN, RES, os, pd, sc

# ---- TABLE S1 AND FIGURE 1 NUMBERS (both from per_sample_QC.csv)
def build_S1_and_figure_numbers():
    ps = pd.read_csv(f"{RES}/per_sample_QC.csv")
    sheet1 = ps.sort_values(["region", "dataset", "sample_id"]).reset_index(drop=True)

    def agg(g):
        ages = g["exact_age"].dropna()
        age_str = "Unknown" if len(ages) == 0 else (f"{ages.min():g}" if ages.min() == ages.max() else f"{ages.min():g}-{ages.max():g}")
        braaks = sorted([b for b in g["braak_stage"].dropna().unique() if b != "Unknown"])
        pmis = g.drop_duplicates("donor_id")["pmi_hours"].dropna()
        return pd.Series({
            "n_persons":              g["person_id"].nunique(),
            "n_libraries":            g["sample_id"].nunique(),
            "cohort_age_range":       age_str,
            "cohort_braak_stages":    ", ".join(braaks),
            "mean_pmi_hours":         f"{pmis.mean():.1f}" if len(pmis) else "N/A",
            "total_nuclei_before_QC": int(g["n_pre_QC"].sum()),
            "total_nuclei_after_QC":  int(g["n_post_QC"].sum()),
            "mean_qc_drop_rate_%":    round(g["qc_drop_off_rate_pct"].mean(), 2),
            "mean_doublet_rate_%":    round(g["estimated_doublet_rate_pct"].mean(), 2),
            "median_genes_postQC":    int(g["median_genes_postQC"].median()),
            "mean_mito_%":            round(g["mean_mito_pct_postQC"].mean(), 2),
            "mean_ribo_%":            round(g["mean_ribo_pct_postQC"].mean(), 2),
        })
    keys = ["region", "dataset", "protocol", "sex", "diagnosis"]
    sheet2 = pd.DataFrame([{**dict(zip(keys, k)), **agg(g)} for k, g in ps.groupby(keys)]) \
        .sort_values(["region", "dataset"]).reset_index(drop=True)
    sheet3 = (ps.groupby("region")
                .agg(n_datasets=("dataset", "nunique"), n_persons=("person_id", "nunique"),
                     n_libraries=("sample_id", "nunique"), total_post_QC_nuclei=("n_post_QC", "sum")).reset_index())

    out_xlsx = f"{RES}/Table_S1.xlsx"
    with pd.ExcelWriter(out_xlsx) as xw:
        sheet1.to_excel(xw, sheet_name="per_sample_QC_distribution", index=False)
        sheet2.to_excel(xw, sheet_name="cohort_metadata", index=False)
        sheet3.to_excel(xw, sheet_name="region_totals", index=False)
        DESIGN.to_excel(xw, sheet_name="comparison_design", index=False)

    reg_tot = sheet3.set_index("region")["total_post_QC_nuclei"].to_dict()
    fig_rows = []
    for tag, rf, rs, lab in COMPARISONS:
        n_cells = reg_tot.get(rf, 0) + reg_tot.get(rs, 0)
        h5 = f"{RES}/{tag}_integrated.h5ad"
        n_obs = n_genes = None
        if os.path.exists(h5):
            a = sc.read_h5ad(h5, backed="r")
            n_obs, n_genes = a.n_obs, a.n_vars
            a.file.close()
        fig_rows.append(dict(comparison=lab, tag=tag, cells_from_S1=n_cells, cells_in_integrated=n_obs,
                             genes_in_integrated=n_genes, match=(n_obs == n_cells) if n_obs is not None else "n/a"))
    fig_df = pd.DataFrame(fig_rows)
    fig_df.to_csv(f"{RES}/Figure1_cell_gene_counts.csv", index=False)

    print("\nTable S1 ->", out_xlsx)
    print(sheet3.to_string(index=False))
    print("\nFigure 1 cell and gene counts:")
    print(fig_df.to_string(index=False))
    chk = fig_df[fig_df["cells_in_integrated"].notna()]
    if len(chk):
        ok = (chk["cells_from_S1"] == chk["cells_in_integrated"]).all()
        print("\nCHECK Figure 1 numbers equal Table S1:", "OK" if ok else "MISMATCH (integration was run on a different QC cache)")
    return fig_df
