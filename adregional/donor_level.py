"""Donor-level DESeq2 (all nuclei and by cell class) and the region x diagnosis interaction with controls."""
from .settings import CFG, COMPARISONS, CV_GROUP_KEY, DATA, DATASETS, GROUP_KEY, MAIN_DIAGNOSIS, MAIN_SEX, MALE_CONTROL, PB_FDR, RES, SHORT, _tag, ad, filter_cohort, glob, np, os, pd, pickle, sc, sparse
from .loaders import LOADERS
from .differential_expression import multipletests
from .qc import qc_sample

_DL = CFG["donor_level"]
MIN_NUCLEI_PER_UNIT, MIN_UNITS_PER_REGION, MIN_GENE_COUNT = _DL["min_nuclei_per_unit"], _DL["min_units_per_region"], _DL["min_gene_count"]
CLASS_MARKERS = dict(_DL["class_markers"])

from . import loaders
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
from scipy import stats
import statsmodels.formula.api as smf


# ---------------------------------------------------------------- helpers
def _sum_by(counts, labels):
    """Sum the rows of a sparse count matrix by label. Returns (labels, dense matrix)."""
    codes, uniq = pd.factorize(np.asarray(labels))
    S = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(uniq), len(codes)))
    return list(uniq), np.asarray((S @ counts).todense())


def _units(a):
    """Pseudobulk of an AnnData: one row per donor x region. Returns (counts, metadata)."""
    cnt = a.layers["counts"]
    cnt = cnt.tocsr() if sparse.issparse(cnt) else sparse.csr_matrix(cnt)
    key = (a.obs[GROUP_KEY].astype(str) + "|" + a.obs["brain_region"].astype(str)).values
    units, M = _sum_by(cnt, key)
    first = a.obs.assign(_unit=key).groupby("_unit", observed=True).first()
    meta = pd.DataFrame({"donor": [u.split("|")[0] for u in units],
                         "region_name": [u.split("|")[1] for u in units],
                         "person_name": first.loc[units, CV_GROUP_KEY].astype(str).values,
                         "nuclei": pd.Series(key).value_counts().loc[units].values}, index=units)
    return pd.DataFrame(np.rint(M).astype(int), index=units, columns=list(a.var_names)), meta


def _deseq(counts, meta, rf, rs):
    """DESeq2 for region rf versus rs. Paired when at least MIN_UNITS_PER_REGION donors have both regions.
    Returns (results table, design label) or (None, reason)."""
    both = meta.groupby("person_name")["region_name"].nunique()
    paired_persons = both.index[both == 2]
    paired = len(paired_persons) >= MIN_UNITS_PER_REGION
    if paired:
        meta = meta[meta["person_name"].isin(paired_persons)]
    n_first, n_second = (meta["region_name"] == rf).sum(), (meta["region_name"] == rs).sum()
    if min(n_first, n_second) < MIN_UNITS_PER_REGION:
        return None, f"too few units ({n_first} vs {n_second})"
    counts = counts.loc[meta.index]
    counts = counts.loc[:, (counts >= MIN_GENE_COUNT).sum(0) >= min(n_first, n_second)]
    if counts.shape[1] < 50:
        return None, "too few genes with enough counts"
    person_code = {p: f"p{i}" for i, p in enumerate(sorted(meta["person_name"].unique()))}
    md = pd.DataFrame({"region": meta["region_name"].map(SHORT).values,
                       "person": meta["person_name"].map(person_code).values}, index=meta.index)
    design = "~person + region" if paired else "~region"
    dds = DeseqDataSet(counts=counts, metadata=md, design=design, quiet=True)
    dds.deseq2()
    ds = DeseqStats(dds, contrast=["region", SHORT[rf], SHORT[rs]], quiet=True)
    ds.summary()
    r = ds.results_df.rename(columns={"log2FoldChange": "log2fc", "lfcSE": "log2fc_se"})
    r["ci_low"], r["ci_high"] = r["log2fc"] - 1.96 * r["log2fc_se"], r["log2fc"] + 1.96 * r["log2fc_se"]
    r["significant"] = r["padj"] < PB_FDR
    r.index.name = "gene"
    r = r.reset_index()[["gene", "baseMean", "log2fc", "log2fc_se", "ci_low", "ci_high", "pvalue", "padj", "significant"]]
    r.insert(1, "design", "paired" if paired else "unpaired")
    r.insert(2, "units_first", int(n_first)); r.insert(3, "units_second", int(n_second))
    return r.sort_values("pvalue"), ("paired" if paired else "unpaired")


def _cluster_classes(a):
    """Broad class of every Leiden cluster: the marker set with the highest mean z-score in that cluster."""
    X = a.X
    scores = {}
    for cls, genes in CLASS_MARKERS.items():
        g = [x for x in genes if x in a.var_names]
        if g:
            M = a[:, g].X
            M = M.toarray() if sparse.issparse(M) else np.asarray(M)
            per_cluster = pd.DataFrame(M, columns=g).groupby(a.obs["leiden"].astype(str).values).mean()
            z = (per_cluster - per_cluster.mean(0)) / per_cluster.std(0, ddof=0).replace(0, np.nan)
            scores[cls] = z.mean(1)
    table = pd.DataFrame(scores)
    return table.idxmax(axis=1), {c: [x for x in g if x in a.var_names] for c, g in CLASS_MARKERS.items()}


# ---------------------------------------------------------------- C1 + C2
def pseudobulk_deseq(tag, rf, rs):
    a = sc.read_h5ad(f"{RES}/{tag}_integrated.h5ad")
    a = filter_cohort(a, sex=MAIN_SEX, diagnosis=MAIN_DIAGNOSIS)
    counts, meta = _units(a)
    res, info = _deseq(counts, meta, rf, rs)
    if res is None:
        print(f"{tag}: all nuclei skipped ({info})")
    else:
        res.to_csv(f"{RES}/pseudobulk_deseq2_{tag}.csv", index=False)
        wil = pd.read_csv(f"{RES}/deg_{tag}.csv")
        wsig = set(wil[wil["significant"]]["gene"])
        psig = set(res[res["significant"]]["gene"])
        print(f"\n{tag} [{info}, {res['units_first'].iloc[0]} vs {res['units_second'].iloc[0]} units]: "
              f"{len(psig)} of {len(res)} genes at FDR<{PB_FDR}; "
              f"{len(wsig & psig)} of the {len(wsig)} nucleus-level DEGs are significant here")
        print(res.head(15)[["gene", "log2fc", "ci_low", "ci_high", "padj"]].round(4).to_string(index=False))

    cluster_class, used = _cluster_classes(a)
    a.obs["cell_class"] = a.obs["leiden"].astype(str).map(cluster_class).values
    rows, summary = [], []
    for cls in sorted(a.obs["cell_class"].dropna().unique()):
        sub = a[a.obs["cell_class"] == cls]
        c, m = _units(sub)
        keep = m["nuclei"] >= MIN_NUCLEI_PER_UNIT
        r, info = _deseq(c[keep], m[keep], rf, rs)
        if r is None:
            summary.append(dict(comparison=tag, cell_class=cls, nuclei=sub.n_obs, design="not tested", note=info))
            continue
        r.insert(0, "cell_class", cls)
        rows.append(r)
        summary.append(dict(comparison=tag, cell_class=cls, nuclei=sub.n_obs, design=info,
                            units_first=r["units_first"].iloc[0], units_second=r["units_second"].iloc[0],
                            genes_tested=len(r), significant=int(r["significant"].sum()),
                            markers=", ".join(used[cls])))
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(f"{RES}/pseudobulk_deseq2_by_class_{tag}.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(f"{RES}/pseudobulk_deseq2_by_class_summary_{tag}.csv", index=False)
    print(f"\n{tag} by cell class:")
    print(summary.drop(columns=["comparison", "markers"], errors="ignore").to_string(index=False))
    del a


# ---------------------------------------------------------------- C3
def _load_control_samples(dataset):
    """Raw AnnData objects of the male controls of one dataset, tagged like the main cohort."""
    wanted = {d: v["region"] for k, v in MALE_CONTROL.items() if k.split("_")[0] == dataset for d in v["donors"]}
    if not wanted:
        return {}
    out = {}
    if dataset == "GSE138852":
        cnt = pd.read_csv(f"{DATA}/GSE138852/GSE138852_counts.csv.gz", index_col=0).T
        pair = pd.Series(cnt.index, index=cnt.index).str.split("_", n=1).str[1]
        for donor, region in wanted.items():
            rows = (pair == donor).values
            if rows.sum():
                sub = sc.AnnData(sparse.csr_matrix(cnt.values[rows].astype(np.float32)),
                                 obs=pd.DataFrame(index=cnt.index[rows]), var=pd.DataFrame(index=cnt.columns))
                out[f"EC852_{donor}"] = _tag(sub, f"EC852_{donor}", donor, region)
    elif dataset == "GSE129308":
        for f in sorted(glob.glob(f"{DATA}/GSE129308/*_filtered_feature_bc_matrix.h5")):
            name = os.path.basename(f).split("_", 1)[1]
            donor = next((d for d in sorted(wanted, key=len, reverse=True) if name.startswith(d + "-")), None)
            if donor is not None:
                fraction = name[len(donor) + 1:].split("_")[0]
                sid = f"PFC308_{donor}_{fraction}"
                out[sid] = _tag(sc.read_10x_h5(f), sid, donor, wanted[donor])
    else:
        saved = loaders.MALE_AD
        loaders.MALE_AD = MALE_CONTROL                # the dataset loaders read their donor list from MALE_AD
        try:
            out = LOADERS[dataset]()
        finally:
            loaders.MALE_AD = saved
    missing = set(wanted) - {x.obs["donor_id"].iloc[0] for x in out.values()}
    if missing:
        print(f"  WARNING {dataset}: no data found for controls {sorted(missing)}")
    return out


def _unit_table(samples, genes, diagnosis):
    """log2(CPM + 1) of the given genes per donor x region, from QC-filtered samples."""
    total, gene_counts, info = {}, {}, {}
    for a in samples:
        if a.n_obs == 0:
            continue
        unit = f"{a.obs['donor_id'].iloc[0]}|{a.obs['brain_region'].iloc[0]}"
        cnt = a.layers["counts"]
        present = [g for g in genes if g in a.var_names]
        v = pd.Series(np.asarray(a[:, present].layers["counts"].sum(0)).ravel(), index=present).reindex(genes).fillna(0)
        total[unit] = total.get(unit, 0) + float(cnt.sum())
        gene_counts[unit] = gene_counts.get(unit, 0) + v
        info[unit] = dict(donor=a.obs["donor_id"].iloc[0], person=a.obs["person_id"].iloc[0],
                          region=a.obs["brain_region"].iloc[0], dataset=a.obs["dataset_id"].iloc[0], diagnosis=diagnosis)
    out = pd.DataFrame({u: np.log2(gene_counts[u] / total[u] * 1e6 + 1) for u in total}).T
    return pd.concat([pd.DataFrame(info).T, out], axis=1)


def build_interaction_units():
    genes = sorted(set().union(*[set(pd.read_csv(f"{RES}/deg_{t}.csv").query("significant")["gene"])
                                 for t, _, _, _ in COMPARISONS]))
    with open(f"{RES}/cache_qc_FULL.pkl", "rb") as f:
        cache = pickle.load(f)
    ad = _unit_table([x for r in cache for x in cache[r]], genes, "AD")
    del cache
    controls = []
    for dataset in DATASETS:
        try:
            raw = _load_control_samples(dataset)
        except Exception as e:
            print(f"  WARNING {dataset}: controls could not be loaded ({str(e)[:120]})"); continue
        for sid, a in raw.items():
            aq, m = qc_sample(a, dataset)
            if m is None:
                print(f"  {sid}: dropped (too few nuclei after QC)"); continue
            controls.append(aq)
            print(f"  control {sid:22s} {aq.obs['brain_region'].iloc[0]:24s} {aq.n_obs} nuclei")
    units = pd.concat([ad, _unit_table(controls, genes, "Control")])
    units.index.name = "unit"
    units.to_csv(f"{RES}/interaction_units.csv")
    return units


def interaction(tag, rf, rs, units):
    u = units[units["region"].isin([rf, rs])]
    genes = [g for g in pd.read_csv(f"{RES}/deg_{tag}.csv").query("significant")["gene"] if g in u.columns]
    n = u.groupby(["diagnosis", "region"]).size()
    both = u.groupby("person")["region"].nunique()
    paired_persons = both.index[both == 2]
    pdx = u[u["person"].isin(paired_persons)].groupby("person")["diagnosis"].first()
    paired = (pdx == "AD").sum() >= 2 and (pdx == "Control").sum() >= 2
    rows = []
    if paired:                                             # difference within each donor, then AD versus control
        up = u[u["person"].isin(paired_persons)]
        for g in genes:
            wide = up.pivot_table(index="person", columns="region", values=g, aggfunc="mean")
            d = (wide[rf] - wide[rs]).astype(float)
            x, y = d[pdx[d.index] == "AD"].values, d[pdx[d.index] == "Control"].values
            vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
            se = np.sqrt(vx + vy)
            if not np.isfinite(se) or se == 0:
                continue
            df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
            est = x.mean() - y.mean()
            half = stats.t.ppf(0.975, df) * se
            rows.append(dict(gene=g, region_effect_AD=x.mean(), region_effect_control=y.mean(), interaction=est,
                             ci_low=est - half, ci_high=est + half, p=2 * stats.t.sf(abs(est / se), df)))
        design = f"paired within person ({(pdx == 'AD').sum()} AD, {(pdx == 'Control').sum()} control persons)"
    else:                                                  # linear model with a region x diagnosis term
        if len(n) < 4 or n.min() < 2:
            print(f"{tag}: interaction not tested, units per group: {n.to_dict()}"); return
        d = pd.DataFrame({"first": (u["region"] == rf).astype(int).values, "ad": (u["diagnosis"] == "AD").astype(int).values})
        for g in genes:
            d["y"] = u[g].astype(float).values
            fit = smf.ols("y ~ first * ad", data=d).fit()
            ci = fit.conf_int().loc["first:ad"]
            rows.append(dict(gene=g, region_effect_AD=fit.params["first"] + fit.params["first:ad"],
                             region_effect_control=fit.params["first"], interaction=fit.params["first:ad"],
                             ci_low=ci[0], ci_high=ci[1], p=fit.pvalues["first:ad"]))
        design = "linear model, units per group: " + ", ".join(f"{k[0]} {SHORT[k[1]]}={v}" for k, v in n.items())
    out = pd.DataFrame(rows)
    if out.empty:
        print(f"{tag}: interaction not tested, no gene could be tested"); return
    out["padj"] = multipletests(out["p"], method="fdr_bh")[1]
    out["significant"] = out["padj"] < PB_FDR
    out.insert(1, "design", design)
    out.sort_values("p").to_csv(f"{RES}/interaction_{tag}.csv", index=False)
    print(f"\n{tag} [{design}]: region x diagnosis interaction at FDR<{PB_FDR} for "
          f"{int(out['significant'].sum())} of {len(out)} nucleus-level DEGs")
    print(out.sort_values("p").head(15).drop(columns="design").round(4).to_string(index=False))




def run(force=False):
    TAGS_C = [c[0] for c in COMPARISONS]
    _missing = lambda files: force or not all(os.path.exists(f"{RES}/{f}") for f in files)

    if _missing([f"pseudobulk_deseq2_by_class_summary_{t}.csv" for t in TAGS_C]):
        print(">>> C1 + C2: pseudobulk DESeq2, all nuclei and by cell class")
        for tag, rf, rs, _ in COMPARISONS:
            pseudobulk_deseq(tag, rf, rs)
    else:
        print("pseudobulk DESeq2: found, skipped")

    if _missing(["interaction_units.csv"]):
        print("\n>>> C3: loading the male controls")
        interaction_units = build_interaction_units()
    else:
        interaction_units = pd.read_csv(f"{RES}/interaction_units.csv", index_col=0)
    print("\nunits per diagnosis x region:")
    print(interaction_units.groupby(["diagnosis", "region"]).size().to_string())
    for tag, rf, rs, _ in COMPARISONS:
        interaction(tag, rf, rs, interaction_units)
