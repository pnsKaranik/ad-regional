"""Gene Ontology enrichment."""
from .settings import GO_FDR_MAIN, GO_LIBRARY_NAME, RES, pd

import gseapy as gp

_GO_LIBRARY = {}


def enrichment(tag):
    deg = pd.read_csv(f"{RES}/deg_{tag}.csv")
    background = deg["gene"].astype(str).tolist()
    genes = deg[deg["significant"]]["gene"].astype(str).tolist()
    if len(genes) < 5:
        print(f"{tag}: fewer than 5 DEGs, skipped"); return
    if GO_LIBRARY_NAME not in _GO_LIBRARY:
        _GO_LIBRARY[GO_LIBRARY_NAME] = gp.get_library(GO_LIBRARY_NAME)
    enr = gp.enrich(gene_list=genes, gene_sets=_GO_LIBRARY[GO_LIBRARY_NAME], background=background, outdir=None)
    res = enr.results if isinstance(enr.results, pd.DataFrame) else pd.DataFrame()
    if len(res):
        res = res[res["Adjusted P-value"] < GO_FDR_MAIN].sort_values("Adjusted P-value")
    res.to_csv(f"{RES}/go_AD_{tag}.csv", index=False)
    print(f"{tag}: {len(res)} GO terms at FDR<{GO_FDR_MAIN}")
    if len(res):
        print(res[["Term", "Overlap", "Adjusted P-value"]].head(10).to_string(index=False))

