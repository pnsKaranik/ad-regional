"""PFC versus EC within the same donors in SEA-AD."""
from .settings import CFG, PB_FDR, RES, ROOT, SHORT, WATCH_GENES, ad, np, os, pd
from .donor_level import MIN_GENE_COUNT, _deseq, stats
from .differential_expression import multipletests

_SEA = CFG["seaad"]
SEAAD_DIR = _SEA["dir"] if os.path.isabs(_SEA["dir"]) else os.path.join(ROOT, _SEA["dir"])
SEAAD_TAG, SEAAD_FIRST, SEAAD_SECOND = _SEA["tag"], _SEA["first"], _SEA["second"]
SEAAD_AD, SEAAD_CONTROL = _SEA["ad_label"], _SEA["control_label"]
SEAAD_CLASS_RULES = [(r["name"], r["pattern"]) for r in _SEA["class_rules"]]
import re

_LONG = {v: k for k, v in SHORT.items()}                   # EC -> Entorhinal Cortex


def _seaad_meta(units):
    return pd.DataFrame({"donor": units["donor"].astype(str), "person_name": units["donor"].astype(str),
                         "region_name": units["region"].map(_LONG), "diagnosis": units["diagnosis"].astype(str)},
                        index=units.index)


def seaad_deseq(counts, meta, label):
    out = {}
    for dx in (SEAAD_AD, SEAAD_CONTROL):
        m = meta[meta["diagnosis"] == dx]
        r, info = _deseq(counts.loc[m.index], m, SEAAD_FIRST, SEAAD_SECOND)
        if r is None:
            print(f"SEA-AD {label} {dx}: not tested ({info})"); continue
        r.insert(0, "diagnosis", dx)
        out[dx] = r
        print(f"SEA-AD {label} {dx} [{info}, {r['units_first'].iloc[0]} donors]: "
              f"{int(r['significant'].sum())} of {len(r)} genes at FDR<{PB_FDR}")
    return out


def seaad_interaction(counts, meta):
    lib = counts.sum(axis=1)
    keep = counts.columns[(counts >= MIN_GENE_COUNT).sum(0) >= len(counts) // 2]
    logcpm = np.log2(counts[keep].div(lib, axis=0) * 1e6 + 1)
    m = meta[meta["diagnosis"].isin([SEAAD_AD, SEAAD_CONTROL])]
    first = m[m["region_name"] == SEAAD_FIRST].set_index("donor")
    second = m[m["region_name"] == SEAAD_SECOND].set_index("donor")
    donors = first.index.intersection(second.index)
    d = pd.DataFrame(logcpm.loc[m.index[m["region_name"] == SEAAD_FIRST]].values, index=first.index, columns=keep).loc[donors] \
        - pd.DataFrame(logcpm.loc[m.index[m["region_name"] == SEAAD_SECOND]].values, index=second.index, columns=keep).loc[donors]
    is_ad = (first.loc[donors, "diagnosis"] == SEAAD_AD).values
    x, y = d[is_ad], d[~is_ad]
    t, p = stats.ttest_ind(x, y, equal_var=False)
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = np.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    est = x.mean() - y.mean()
    half = stats.t.ppf(0.975, df) * se
    out = pd.DataFrame({"gene": keep, "region_effect_AD": x.mean().values, "region_effect_control": y.mean().values,
                        "interaction": est.values, "ci_low": (est - half).values, "ci_high": (est + half).values, "p": p})
    out = out.dropna(subset=["p"])
    out["padj"] = multipletests(out["p"], method="fdr_bh")[1]
    out["significant"] = out["padj"] < PB_FDR
    print(f"SEA-AD interaction [paired within donor, {int(is_ad.sum())} AD and {int((~is_ad).sum())} control donors]: "
          f"{int(out['significant'].sum())} of {len(out)} genes at FDR<{PB_FDR}")
    return out.sort_values("p")


def seaad_vs_geo(sea_ad):
    """Agreement between the GEO comparison (regions from different studies) and SEA-AD (same donors)."""
    sea = sea_ad.set_index("gene")
    rows = []
    for name, f in [("nucleus-level DEGs (Wilcoxon)", f"deg_{SEAAD_TAG}.csv"),
                    ("donor-level DEGs (DESeq2)", f"pseudobulk_deseq2_{SEAAD_TAG}.csv")]:
        geo = pd.read_csv(f"{RES}/{f}")
        geo = geo[geo["significant"]].set_index("gene")
        shared = geo.index.intersection(sea.index)
        same = np.sign(geo.loc[shared, "log2fc"]) == np.sign(sea.loc[shared, "log2fc"])
        conf = same & sea.loc[shared, "significant"]
        rows.append(dict(geo_gene_set=name, geo_genes=len(geo), tested_in_seaad=len(shared),
                         same_direction=int(same.sum()), same_direction_and_significant=int(conf.sum()),
                         spearman_log2fc=round(spearmanr(geo.loc[shared, "log2fc"], sea.loc[shared, "log2fc"])[0], 3) if len(shared) > 2 else np.nan))
    summary = pd.DataFrame(rows)
    geo = pd.read_csv(f"{RES}/pseudobulk_deseq2_{SEAAD_TAG}.csv").set_index("gene")
    both = geo.index.intersection(sea.index)
    table = pd.DataFrame({"geo_log2fc": geo.loc[both, "log2fc"], "geo_padj": geo.loc[both, "padj"],
                          "seaad_log2fc": sea.loc[both, "log2fc"], "seaad_ci_low": sea.loc[both, "ci_low"],
                          "seaad_ci_high": sea.loc[both, "ci_high"], "seaad_padj": sea.loc[both, "padj"]})
    table["replicated"] = (table["geo_padj"] < PB_FDR) & (table["seaad_padj"] < PB_FDR) & \
                          (np.sign(table["geo_log2fc"]) == np.sign(table["seaad_log2fc"]))
    table.index.name = "gene"
    return summary, table.reset_index()


from scipy.stats import spearmanr


def run(force=False):
    D_OUT = [f"seaad_deseq2_{SEAAD_TAG}.csv", f"seaad_interaction_{SEAAD_TAG}.csv",
             f"seaad_vs_geo_{SEAAD_TAG}.csv", f"seaad_vs_geo_summary_{SEAAD_TAG}.csv"]
    if force or not all(os.path.exists(f"{RES}/{f}") for f in D_OUT):
        for f in ("C3_pseudobulk.csv.gz", "C3_units.csv"):
            assert os.path.exists(f"{SEAAD_DIR}/{f}"), f"{f} not found in {SEAAD_DIR}"
        sea_units = pd.read_csv(f"{SEAAD_DIR}/C3_units.csv", index_col=0)
        sea_counts = pd.read_csv(f"{SEAAD_DIR}/C3_pseudobulk.csv.gz", index_col=0).loc[sea_units.index].round().astype(int)
        sea_meta = _seaad_meta(sea_units)
        print("SEA-AD donors per diagnosis:", sea_meta.groupby("diagnosis")["donor"].nunique().to_dict())

        res = seaad_deseq(sea_counts, sea_meta, "all nuclei")
        pd.concat(res.values(), ignore_index=True).to_csv(f"{RES}/{D_OUT[0]}", index=False)
        seaad_interaction(sea_counts, sea_meta).to_csv(f"{RES}/{D_OUT[1]}", index=False)
        summary, table = seaad_vs_geo(res[SEAAD_AD])
        table.to_csv(f"{RES}/{D_OUT[2]}", index=False)
        summary.to_csv(f"{RES}/{D_OUT[3]}", index=False)

        by_type = f"{SEAAD_DIR}/C3_pseudobulk_by_cell_type.csv.gz"
        if os.path.exists(by_type):
            raw = pd.read_csv(by_type, index_col=0)
            cell_type = raw.index.to_series().str.split("|", n=1).str[0]
            unit = raw.index.to_series().str.split("|", n=1).str[1]
            cls = cell_type.map(lambda s: next((c for c, rx in SEAAD_CLASS_RULES if re.search(rx, str(s), re.I)), None))
            ok = cls.notna().values & unit.isin(sea_units.index).values
            grouped = raw[ok].groupby([cls[ok].values, unit[ok].values]).sum()
            parts = []
            for c in sorted(set(cls[ok])):
                cc = grouped.loc[c].round().astype(int)
                r = seaad_deseq(cc, sea_meta.loc[cc.index], c)
                for x in r.values():
                    x.insert(0, "cell_class", c); parts.append(x)
            if parts:
                pd.concat(parts, ignore_index=True).to_csv(f"{RES}/seaad_deseq2_by_class_{SEAAD_TAG}.csv", index=False)
        else:
            print("per-cell-type file not found, D4 skipped")
    else:
        print("SEA-AD: found, skipped")

    # ---- summary ----
    sea_all = pd.read_csv(f"{RES}/{D_OUT[0]}")
    sea_int = pd.read_csv(f"{RES}/{D_OUT[1]}").set_index("gene")
    print("\nGEO versus SEA-AD (AD donors):")
    print(pd.read_csv(f"{RES}/{D_OUT[3]}").to_string(index=False))
    ad = sea_all[sea_all["diagnosis"] == SEAAD_AD].set_index("gene")
    ct = sea_all[sea_all["diagnosis"] == SEAAD_CONTROL].set_index("gene")
    watch = list(WATCH_GENES)
    f_int = f"{RES}/interaction_SFG_vs_EC.csv"
    if os.path.exists(f_int):
        watch += [g for g in pd.read_csv(f_int).query("significant")["gene"] if g not in watch]
    rows = [dict(gene=g, AD_log2fc=ad.loc[g, "log2fc"], AD_ci_low=ad.loc[g, "ci_low"], AD_ci_high=ad.loc[g, "ci_high"],
                 AD_padj=ad.loc[g, "padj"], control_log2fc=ct.loc[g, "log2fc"] if g in ct.index else np.nan,
                 interaction_padj=sea_int.loc[g, "padj"] if g in sea_int.index else np.nan)
            for g in watch if g in ad.index]
    print("\nWatched genes in SEA-AD, PFC versus EC (positive = higher in PFC):")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    f_cls = f"{RES}/seaad_deseq2_by_class_{SEAAD_TAG}.csv"
    if os.path.exists(f_cls):
        bc = pd.read_csv(f_cls)
        print("\nSEA-AD by cell class (genes at FDR<%s):" % PB_FDR)
        print(bc.groupby(["cell_class", "diagnosis"]).agg(donors=("units_first", "first"), genes_tested=("gene", "size"),
                                                          significant=("significant", "sum")).to_string())
