"""Quality control of every library."""
from .settings import DATASETS, EXACT_DONOR_METADATA, MIN_CELLS_GENE, MIN_CELLS_SAMPLE, MIN_GENES_CELL, MT_PCT_MAX, NORM_TARGET, PCT_TOP, RAW_MIN_COUNTS, RAW_MIN_GENES, RES, SAMPLE_INFO, SCRUBLET_RATE, SHORT, np, pd, pickle, sc
from .loaders import load_dataset

# ---- QC (the same for every sample; returns per-sample metrics for Table S1)
def scrublet_filter(a):
    """Doublet removal with Scrublet. On failure the cells are kept and the rate is NaN (never silent)."""
    if a.n_obs < 50:
        return a, np.nan
    try:
        sc.pp.scrublet(a, expected_doublet_rate=SCRUBLET_RATE, verbose=False)
        pred = a.obs["predicted_doublet"].fillna(False).values.astype(bool)
        return a[~pred].copy(), round(100.0 * pred.sum() / len(pred), 2)
    except Exception as e:
        print("    WARNING scrublet failed, cells kept:", str(e)[:70])
        return a, np.nan


def qc_sample(a, dataset):
    """Uniform QC. Returns (AnnData with raw counts in layers['counts'] and log-normalised X, metrics).
    Returns (empty AnnData, None) when fewer than MIN_CELLS_SAMPLE cells remain."""
    a.var_names_make_unique()
    a.obs["dataset_id"] = dataset

    tot0 = np.asarray(a.X.sum(1)).ravel()
    pre_med_counts = int(np.median(tot0)) if a.n_obs else 0
    pre_med_genes = int(np.median(np.asarray((a.X > 0).sum(1)).ravel())) if a.n_obs else 0
    n_pre = a.n_obs

    if DATASETS[dataset]["raw"]:
        sc.pp.filter_cells(a, min_counts=RAW_MIN_COUNTS)
        sc.pp.filter_cells(a, min_genes=RAW_MIN_GENES)
    if a.n_obs < MIN_CELLS_SAMPLE:
        return a[:0].copy(), None

    a.layers["counts"] = a.X.copy()
    a.var["mt"] = a.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], inplace=True, percent_top=None)

    upper = np.percentile(a.obs["n_genes_by_counts"], PCT_TOP)
    a = a[(a.obs["n_genes_by_counts"] > MIN_GENES_CELL) &
          (a.obs["n_genes_by_counts"] < upper) &
          (a.obs["pct_counts_mt"] < MT_PCT_MAX)].copy()
    sc.pp.filter_genes(a, min_cells=MIN_CELLS_GENE)
    if a.n_obs < MIN_CELLS_SAMPLE:
        return a[:0].copy(), None

    a, d_rate = scrublet_filter(a)
    if a.n_obs < MIN_CELLS_SAMPLE:
        return a[:0].copy(), None

    tot = np.asarray(a.layers["counts"].sum(1)).ravel()
    ribo = a.var_names.str.upper().str.startswith(("RPS", "RPL"))
    mean_ribo = round(float(np.mean(np.asarray(a[:, ribo].layers["counts"].sum(1)).ravel() / tot * 100)), 2) \
        if ribo.sum() > 0 else 0.0
    metrics = dict(
        n_pre_QC=n_pre, n_post_QC=a.n_obs,
        qc_drop_off_rate_pct=round(100.0 * (n_pre - a.n_obs) / n_pre, 2) if n_pre else 0.0,
        estimated_doublet_rate_pct=d_rate,
        median_counts_preQC=pre_med_counts, median_counts_postQC=int(np.median(tot)),
        median_genes_preQC=pre_med_genes,
        median_genes_postQC=int(np.median(np.asarray((a.layers["counts"] > 0).sum(1)).ravel())),
        mean_mito_pct_postQC=round(float(np.mean(a.obs["pct_counts_mt"])), 2), mean_ribo_pct_postQC=mean_ribo)

    a.X = a.layers["counts"].copy()
    sc.pp.normalize_total(a, target_sum=NORM_TARGET)
    sc.pp.log1p(a)
    return a, metrics


def build_cache():
    """QC of every sample of every dataset. Saves the per-region cache and the per-sample QC table."""
    cache = {r: [] for r in SHORT}
    qc_records = []
    for dataset in DATASETS:
        print(f"\n=== {dataset} ===")
        for sid, a in load_dataset(dataset).items():
            donor = a.obs["donor_id"].iloc[0]
            region = a.obs["brain_region"].iloc[0]
            aq, m = qc_sample(a, dataset)
            if aq.n_obs == 0 or m is None:
                print(f"  {sid:20s} dropped (too few cells after QC)")
                continue
            cache[region].append(aq)
            info = SAMPLE_INFO.loc[donor]
            md = EXACT_DONOR_METADATA[donor]
            rec = dict(dataset=dataset, sample_id=sid, donor_id=donor, person_id=info["person_id"], region=region,
                       protocol=DATASETS[dataset]["protocol"], sex=info["sex"], diagnosis=info["diagnosis"],
                       exact_age=md["age"], braak_stage=md["braak"], pmi_hours=md["pmi"])
            for extra in ("cdr", "note"):
                if extra in SAMPLE_INFO.columns:
                    rec[extra] = info[extra]
            rec.update(m)
            qc_records.append(rec)
            print(f"  {sid:20s} {region:24s} pre={m['n_pre_QC']:7d} post={m['n_post_QC']:6d}")
    per_sample = pd.DataFrame(qc_records)
    with open(f"{RES}/cache_qc_FULL.pkl", "wb") as f:
        pickle.dump(cache, f)
    per_sample.to_csv(f"{RES}/per_sample_QC.csv", index=False)
    print("\nsaved: cache_qc_FULL.pkl, per_sample_QC.csv")
    return cache, per_sample
