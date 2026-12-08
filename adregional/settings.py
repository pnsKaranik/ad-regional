"""Configuration (config/config.yaml) and sample sheet (config/samples.csv)."""
import os, io, glob, gzip, pickle, warnings, shutil, tempfile
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import scipy.io
import yaml
from scipy import sparse

warnings.filterwarnings("ignore")
sc.settings.verbosity = 1

try:                                    # Scrublet / neighbors need a valid thread count
    import numba
    sc.settings.n_jobs = int(numba.config.NUMBA_NUM_THREADS)
except Exception:
    pass


# ============================================================================
# CONFIGURATION AND SAMPLE SHEET
# ============================================================================
CONFIG_PATH = os.path.abspath(os.environ.get("AD_CONFIG", os.path.join(os.path.dirname(__file__), "..", "config", "config.yaml")))


def load_config():
    with open(CONFIG_PATH) as fh:
        cfg = yaml.safe_load(fh)
    cfg["paths"]["root"] = os.environ.get("AD_ROOT", cfg["paths"]["root"])     # optional override, e.g. on a laptop
    for key in ("data", "results"):
        if not os.path.isabs(cfg["paths"][key]):
            cfg["paths"][key] = os.path.join(cfg["paths"]["root"], cfg["paths"][key])
    if not os.path.isabs(cfg["paths"]["samples"]):
        cfg["paths"]["samples"] = os.path.join(os.path.dirname(CONFIG_PATH), cfg["paths"]["samples"])
    os.makedirs(cfg["paths"]["results"], exist_ok=True)
    return cfg


def load_samples(cfg):
    s = pd.read_csv(cfg["paths"]["samples"], dtype={"donor_id": str, "person_id": str})
    required = ["dataset", "donor_id", "person_id", "region", "sex", "diagnosis", "age", "braak", "pmi_hours"]
    missing = [c for c in required if c not in s.columns]
    if missing:
        raise ValueError(f"the sample sheet is missing columns: {missing}")
    if s["donor_id"].duplicated().any():
        raise ValueError(f"the sample sheet has duplicated donor_id: {sorted(s.loc[s['donor_id'].duplicated(), 'donor_id'])}")
    unknown = sorted(set(s["dataset"]) - set(cfg["datasets"]))
    if unknown:
        raise ValueError(f"the sample sheet has datasets that are not in config.yaml: {unknown}")
    bad = sorted(set(s["region"]) - set(cfg["regions"]))
    if bad:
        raise ValueError(f"the sample sheet has regions that are not in config.yaml: {bad}")
    return s


def _donor_table(samples, regions, mask):
    """{'GSE138852': {'region': ..., 'donors': [...]}, 'GSE147528_EC': {...}, ...}
    A dataset with more than one region gets one key per region (dataset + '_' + short region name)."""
    out = {}
    n_regions = samples.groupby("dataset")["region"].nunique()
    for (dataset, region), d in samples[mask].groupby(["dataset", "region"], sort=False):
        key = f"{dataset}_{regions[region]}" if n_regions[dataset] > 1 else dataset
        out[key] = {"region": region, "donors": list(d["donor_id"])}
    return out


CFG = load_config()
SAMPLES = load_samples(CFG)
SAMPLE_INFO = SAMPLES.set_index("donor_id")

ROOT, DATA, RES = CFG["paths"]["root"], CFG["paths"]["data"], CFG["paths"]["results"]
SEED = CFG["seed"]
np.random.seed(SEED)

MAIN_SEX, MAIN_DIAGNOSIS = CFG["cohort"]["sex"], CFG["cohort"]["diagnosis"]
CONTROL_LABEL = CFG["cohort"]["control_label"]
BATCH_KEY, GROUP_KEY, CV_GROUP_KEY = CFG["keys"]["batch"], CFG["keys"]["group"], CFG["keys"]["cv_group"]

RAW_MIN_COUNTS, RAW_MIN_GENES = CFG["qc"]["raw_min_counts"], CFG["qc"]["raw_min_genes"]
MIN_GENES_CELL, MIN_CELLS_GENE = CFG["qc"]["min_genes_per_cell"], CFG["qc"]["min_cells_per_gene"]
PCT_TOP, MT_PCT_MAX = CFG["qc"]["max_genes_percentile"], CFG["qc"]["max_mito_pct"]
SCRUBLET_RATE, MIN_CELLS_SAMPLE = CFG["qc"]["doublet_rate"], CFG["qc"]["min_cells_per_sample"]
NORM_TARGET = CFG["qc"]["normalize_target_sum"]

SCVI_N_HVG, HVG_FLAVOR = CFG["integration"]["n_hvg"], CFG["integration"]["hvg_flavor"]
SCVI_LAYERS, SCVI_LATENT = CFG["integration"]["n_layers"], CFG["integration"]["n_latent"]
SCVI_LIKELIHOOD, SCVI_EPOCHS = CFG["integration"]["gene_likelihood"], CFG["integration"]["max_epochs"]
N_PCS, N_NEIGHBORS, LEIDEN_RES = CFG["integration"]["n_pcs"], CFG["integration"]["n_neighbors"], CFG["integration"]["leiden_resolution"]

MARKER_RESOURCE, MARKER_ORGANS = CFG["annotation"]["marker_resource"], CFG["annotation"]["marker_organs"]
MARKER_MIN = CFG["annotation"]["min_markers"]

DEG_PADJ, DEG_LFC, PB_FDR = CFG["de"]["wilcoxon_padj"], CFG["de"]["wilcoxon_lfc"], CFG["de"]["pseudobulk_fdr"]
ML_SUBSAMPLE, N_SPLITS, SHAP_TOP = CFG["ml"]["subsample"], CFG["ml"]["n_splits"], CFG["ml"]["shap_top"]
N_PERM, PERM_N_FEATURES, XGB_PARAMS = CFG["ml"]["n_perm"], CFG["ml"]["perm_n_features"], dict(CFG["ml"]["xgb_params"])
GO_LIBRARY_NAME, GO_FDR_MAIN = CFG["enrichment"]["library"], CFG["enrichment"]["fdr"]
WATCH_GENES = tuple(CFG["watch_genes"])

SHORT = dict(CFG["regions"])
COMPARISONS = [(c["tag"], c["first"], c["second"], c["label"]) for c in CFG["comparisons"]]
DATASETS = {k: dict(protocol=v["protocol"], raw=bool(v["raw"])) for k, v in CFG["datasets"].items()}

_is_main = SAMPLES["sex"].isin(MAIN_SEX) & SAMPLES["diagnosis"].isin(MAIN_DIAGNOSIS)
_is_ctrl = SAMPLES["sex"].isin(MAIN_SEX) & (SAMPLES["diagnosis"] == CONTROL_LABEL)
MALE_AD = _donor_table(SAMPLES, SHORT, _is_main)            # main cohort
MALE_CONTROL = _donor_table(SAMPLES, SHORT, _is_ctrl)       # controls (used by the later control steps)
EXACT_DONOR_METADATA = {d: {"age": r["age"], "braak": r["braak"] if isinstance(r["braak"], str) else "Unknown",
                            "pmi": r["pmi_hours"]} for d, r in SAMPLE_INFO.iterrows()}


def describe_design():
    """Per comparison: donors, whether it is paired, and whether region is confounded with study."""
    main = SAMPLES[_is_main]
    rows = []
    for tag, rf, rs, _ in COMPARISONS:
        a, b = main[main["region"] == rf], main[main["region"] == rs]
        rows.append(dict(comparison=tag, persons_first=a["person_id"].nunique(), persons_second=b["person_id"].nunique(),
                         datasets_first=a["dataset"].nunique(), datasets_second=b["dataset"].nunique(),
                         persons_with_both_regions=len(set(a["person_id"]) & set(b["person_id"])),
                         datasets_with_both_regions=len(set(a["dataset"]) & set(b["dataset"]))))
    d = pd.DataFrame(rows)
    d["region_confounded_with_study"] = d["datasets_with_both_regions"] == 0
    return d


DESIGN = describe_design()


def report_design():
    """Save and print the design of every comparison."""
    design = DESIGN
    design.to_csv(f"{RES}/comparison_design.csv", index=False)
    print(f"results folder: {RES}")
    print(f"main cohort: {int(_is_main.sum())} donor x region rows, {SAMPLES.loc[_is_main, 'person_id'].nunique()} persons; "
          f"controls: {int(_is_ctrl.sum())} rows, {SAMPLES.loc[_is_ctrl, 'person_id'].nunique()} persons")
    print(design.to_string(index=False))
    for _, _r in design[design["region_confounded_with_study"]].iterrows():
        print(f"WARNING {_r['comparison']}: no dataset contains both regions, so region cannot be separated from study.")
    return design



def _tag(a, sample_id, donor_id, region):
    """Attach the sample-sheet metadata of one donor."""
    info = SAMPLE_INFO.loc[str(donor_id)]
    a.var_names_make_unique()
    a.obs["sample_id"] = sample_id
    a.obs["donor_id"] = str(donor_id)
    a.obs["person_id"] = info["person_id"]
    a.obs["brain_region"] = region
    a.obs["diagnosis"] = info["diagnosis"]
    a.obs["sex"] = info["sex"]
    return a


def filter_cohort(adata, sex=None, diagnosis=None):
    """Subset to sex / diagnosis. None = no restriction on that field."""
    mask = np.ones(adata.n_obs, dtype=bool)
    if sex is not None and "sex" in adata.obs:
        mask &= adata.obs["sex"].isin(sex).values
    if diagnosis is not None and "diagnosis" in adata.obs:
        mask &= adata.obs["diagnosis"].isin(diagnosis).values
    return adata[mask].copy()
