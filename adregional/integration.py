"""scVI integration, Leiden clustering and cell-type annotation."""
from .settings import BATCH_KEY, COMPARISONS, HVG_FLAVOR, LEIDEN_RES, MAIN_DIAGNOSIS, MAIN_SEX, MARKER_MIN, MARKER_ORGANS, MARKER_RESOURCE, N_NEIGHBORS, N_PCS, RES, SCVI_EPOCHS, SCVI_LATENT, SCVI_LAYERS, SCVI_LIKELIHOOD, SCVI_N_HVG, SEED, filter_cohort, np, os, pd, pickle, sc, shutil, sparse, tempfile

# ---- scVI INTEGRATION + LEIDEN + ANNOTATION
def _load_marker_net():
    import decoupler as dc
    try:
        net = dc.get_resource(MARKER_RESOURCE)
    except Exception:
        net = dc.op.resource(MARKER_RESOURCE)
    net.columns = [c.lower() for c in net.columns]
    organ_col = next((c for c in net.columns if "organ" in c), None)
    if organ_col is not None:
        net = net[net[organ_col].isin(MARKER_ORGANS)]
    canon = next((c for c in net.columns if "canonical" in c), None)
    if canon is not None:
        net = net[net[canon].astype(str).str.lower().isin(["true", "1", "yes"])]
    ct_col = next((c for c in net.columns if "cell" in c and "type" in c), None)
    gene_col = next((c for c in net.columns if c in ("genesymbol", "gene", "target")), None)
    net = net.rename(columns={ct_col: "source", gene_col: "target"})
    net = net[["source", "target"]].dropna().drop_duplicates()
    net["weight"] = 1.0
    return net


def annotate(adata):
    """Cell type per Leiden cluster from marker-gene activity (decoupler ULM)."""
    import decoupler as dc
    net = _load_marker_net()
    net = net[net["target"].isin(adata.var_names)]
    net = net.groupby("source").filter(lambda g: len(g) >= MARKER_MIN)
    try:
        dc.mt.ulm(data=adata, net=net, tmin=MARKER_MIN, verbose=False)
        acts = adata.obsm["score_ulm"]
    except Exception:
        dc.run_ulm(mat=adata, net=net, source="source", target="target",
                   weight="weight", min_n=MARKER_MIN, use_raw=False, verbose=False)
        acts = adata.obsm["ulm_estimate"]
    acts = pd.DataFrame(acts, index=adata.obs_names) if not isinstance(acts, pd.DataFrame) else acts
    cl = acts.groupby(adata.obs["leiden"].values, observed=True).mean()
    mapping = {c: cl.loc[c].idxmax() for c in cl.index}
    adata.obs["cell_type"] = adata.obs["leiden"].map(mapping).astype("category")
    print("   cell types:", adata.obs["cell_type"].value_counts().to_dict())
    return adata


def _safe_write(adata, tag, suffix=""):
    """Write locally, verify by reading back, then copy to the results folder (avoids truncated files)."""
    for key in [k for k in adata.obsm.keys() if isinstance(adata.obsm[k], pd.DataFrame)]:
        del adata.obsm[key]                              # per-cell marker score tables: not needed later, and h5ad cannot store their column names
    for frame in (adata.obs, adata.var):
        frame.columns = [str(c).replace("/", "_") for c in frame.columns]
    local = os.path.join(tempfile.gettempdir(), f"{tag}{suffix}_integrated.h5ad")
    dest = f"{RES}/{tag}{suffix}_integrated.h5ad"
    adata.write(local, compression="gzip")
    _ = sc.read_h5ad(local); del _
    if os.path.exists(dest):
        os.remove(dest)
    shutil.copy(local, dest)
    os.remove(local)


def select_hvg(adata):
    """Batch-aware highly variable genes for scVI; falls back to simpler settings if a batch is too small."""
    attempts = [dict(flavor=HVG_FLAVOR, layer="counts", batch_key=BATCH_KEY),
                dict(flavor="seurat", batch_key=BATCH_KEY),
                dict(flavor="seurat")]
    for kw in attempts:
        try:
            sc.pp.highly_variable_genes(adata, n_top_genes=min(SCVI_N_HVG, adata.n_vars), subset=False, **kw)
            print(f"   HVG: {int(adata.var['highly_variable'].sum())} genes ({kw})")
            return
        except Exception as e:
            print(f"   HVG selection with {kw} failed ({str(e)[:60]}), trying the next option")
    adata.var["highly_variable"] = True


def integrate(tag, rf, rs, cache):
    """scVI integration of the main cohort for one pair of regions.
    scVI is used for clustering, annotation and visualisation only; expression tests use raw counts."""
    import scvi, torch
    scvi.settings.seed = SEED; torch.manual_seed(SEED)
    adata = sc.concat([x for x in cache[rf] + cache[rs] if x.n_obs > 0], join="inner")
    adata.obs_names_make_unique()
    adata = filter_cohort(adata, sex=MAIN_SEX, diagnosis=MAIN_DIAGNOSIS)
    print(f"{tag}: {adata.n_obs} nuclei, {adata.n_vars} genes")
    M = adata.layers["counts"]
    if sparse.issparse(M):
        M.data = np.nan_to_num(M.data)
    adata.layers["counts"] = M.astype(np.float32)

    select_hvg(adata)

    # before integration: PCA on the highly variable genes and its own UMAP
    sc.pp.pca(adata, n_comps=N_PCS, mask_var="highly_variable")
    sc.pp.neighbors(adata, use_rep="X_pca", n_neighbors=N_NEIGHBORS, key_added="before")
    sc.tl.umap(adata, neighbors_key="before", random_state=SEED)
    adata.obsm["X_umap_before"] = adata.obsm["X_umap"].copy()

    # scVI on the highly variable genes, one batch per sequencing library
    hv = adata[:, adata.var["highly_variable"].values].copy()
    scvi.model.SCVI.setup_anndata(hv, layer="counts", batch_key=BATCH_KEY)
    vae = scvi.model.SCVI(hv, n_layers=SCVI_LAYERS, n_latent=SCVI_LATENT, gene_likelihood=SCVI_LIKELIHOOD)
    vae.train(max_epochs=SCVI_EPOCHS, early_stopping=True)
    adata.obsm["X_scVI"] = vae.get_latent_representation()
    del hv

    sc.pp.neighbors(adata, use_rep="X_scVI", n_neighbors=N_NEIGHBORS)
    sc.tl.leiden(adata, resolution=LEIDEN_RES, key_added="leiden",
                 flavor="igraph", n_iterations=2, directed=False, random_state=SEED)
    sc.tl.umap(adata, random_state=SEED)
    adata.obsm["X_umap_after"] = adata.obsm["X_umap"].copy()
    adata = annotate(adata)
    _safe_write(adata, tag)
    print(f"{tag}: written ({adata.n_obs} nuclei)")
    return adata


def run_integration():
    with open(f"{RES}/cache_qc_FULL.pkl", "rb") as f:
        cache = pickle.load(f)
    for tag, rf, rs, _ in COMPARISONS:
        integrate(tag, rf, rs, cache)
