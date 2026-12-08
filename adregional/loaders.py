"""Readers of the five GEO datasets."""
from .settings import DATA, MALE_AD, SAMPLE_INFO, _tag, glob, gzip, np, os, pd, sc, scipy, sparse

# ---- DATASET LOADERS (main cohort)
def load_GSE129308():
    out, info = {}, MALE_AD["GSE129308"]
    for f in sorted(glob.glob(f"{DATA}/GSE129308/*_filtered_feature_bc_matrix.h5")):
        base = os.path.basename(f)
        donor = base.split("_")[1].split("-")[0]
        if donor not in info["donors"]:
            continue
        try:
            fraction = base.split("-")[1].split("_")[0]
        except IndexError:
            fraction = "NA"
        sid = f"PFC308_{donor}_{fraction}"
        out[sid] = _tag(sc.read_10x_h5(f), sid, donor, info["region"])
        out[sid].obs["fraction"] = fraction
    return out


def load_GSE138852():
    info = MALE_AD["GSE138852"]
    cov = pd.read_csv(f"{DATA}/GSE138852/GSE138852_covariates.csv.gz", index_col=0)
    cnt = pd.read_csv(f"{DATA}/GSE138852/GSE138852_counts.csv.gz", index_col=0).T
    donor_pair = pd.Series(cnt.index, index=cnt.index).str.split("_", n=1).str[1]
    a = sc.AnnData(sparse.csr_matrix(cnt.values.astype(np.float32)),
                   obs=pd.DataFrame(index=cnt.index), var=pd.DataFrame(index=cnt.columns))
    a.obs["donor_pair"] = donor_pair.values
    a.obs["batchCond"] = cov.reindex(a.obs_names)["oupSample.batchCond"].values
    out = {}
    for pair in info["donors"]:
        sub = a[(a.obs["donor_pair"] == pair) & (a.obs["batchCond"] == "AD")].copy()
        if sub.n_obs == 0:
            print(f"  {pair} is not in the count matrix. Libraries in the file: "
                  f"{a.obs.groupby(['donor_pair', 'batchCond'], observed=True).size().to_dict()}")
            continue
        sid = f"EC852_{pair}"
        out[sid] = _tag(sub, sid, pair, info["region"])
    return out


def load_GSE147528():
    out = {}
    wanted = {d: v["region"] for k, v in MALE_AD.items() if k.startswith("GSE147528") for d in v["donors"]}
    for f in sorted(glob.glob(f"{DATA}/GSE147528/*_raw_gene_bc_matrices_h5.h5")):
        donor = os.path.basename(f).split("_")[1]
        if donor in wanted:
            out[donor] = _tag(sc.read_10x_h5(f), donor, donor, wanted[donor])
    return out


def load_GSE157827():
    out, info = {}, MALE_AD["GSE157827"]
    for mf in sorted(glob.glob(f"{DATA}/GSE157827/*_matrix.mtx.gz")):
        donor = os.path.basename(mf).split("_")[1]
        if donor not in info["donors"]:
            continue
        prefix = mf[: -len("matrix.mtx.gz")]
        M = scipy.io.mmread(mf).T.tocsr().astype(np.float32)
        with gzip.open(prefix + "features.tsv.gz", "rt") as fh:
            genes = [ln.rstrip("\n").split("\t")[1] if "\t" in ln else ln.strip() for ln in fh]
        with gzip.open(prefix + "barcodes.tsv.gz", "rt") as fh:
            bcs = [ln.strip() for ln in fh]
        a = sc.AnnData(M, obs=pd.DataFrame(index=bcs), var=pd.DataFrame(index=genes))
        out[donor] = _tag(a, donor, donor, info["region"])
    return out


def load_GSE174367():
    info = MALE_AD["GSE174367"]
    meta = pd.read_csv(f"{DATA}/GSE174367/GSE174367_snRNA-seq_cell_meta.csv.gz").set_index("Barcode")
    a = sc.read_10x_h5(f"{DATA}/GSE174367/GSE174367_snRNA-seq_filtered_feature_bc_matrix.h5")
    a.var_names_make_unique()
    common = a.obs_names.intersection(meta.index)
    a = a[common].copy()
    sample = meta.loc[common, "SampleID"].astype(str).values
    data_sex = pd.Series(meta.loc[common, "Sex"].astype(str).values, index=sample).groupby(level=0).first()
    data_dx = pd.Series(meta.loc[common, "Diagnosis"].astype(str).values, index=sample).groupby(level=0).first()
    out = {}
    for sid in info["donors"]:
        if sid not in data_sex.index:
            continue
        if (data_sex[sid], data_dx[sid]) != (SAMPLE_INFO.loc[sid, "sex"], SAMPLE_INFO.loc[sid, "diagnosis"]):
            print(f"  WARNING GSE174367 {sid}: data says {data_sex[sid]}/{data_dx[sid]}, the sample sheet says "
                  f"{SAMPLE_INFO.loc[sid, 'sex']}/{SAMPLE_INFO.loc[sid, 'diagnosis']}")
        out[sid] = _tag(a[sample == sid].copy(), sid, sid, info["region"])
    return out


LOADERS = {"GSE129308": load_GSE129308, "GSE138852": load_GSE138852, "GSE147528": load_GSE147528,
           "GSE157827": load_GSE157827, "GSE174367": load_GSE174367}


def load_dataset(ds):
    out = LOADERS[ds]()
    expected = {d for k, v in MALE_AD.items() if k.split("_")[0] == ds for d in v["donors"]}
    found = {a.obs["donor_id"].iloc[0] for a in out.values()}
    if expected - found:
        print(f"  WARNING {ds}: no data found for donors {sorted(expected - found)}")
    return out
