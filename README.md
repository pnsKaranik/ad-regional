# Regional transcriptomic signatures in Alzheimer's disease

Code for the manuscript "Explainable AI for prioritizing regional transcriptomic signatures in Alzheimer's disease"
(single-nucleus RNA-seq of entorhinal cortex, prefrontal cortex and superior frontal gyrus; male donors).

## Layout

```
config/config.yaml     every path, threshold, parameter, marker list and figure setting
config/samples.csv     one row per donor x region: dataset, sex, diagnosis, age, Braak stage, PMI
adregional/
  settings.py              reads the two files above
  loaders.py               readers of the five GEO datasets
  qc.py                    quality control per library
  integration.py           scVI, Leiden clustering, cell-type annotation
  differential_expression.py  nucleus-level Wilcoxon test and donor-level confirmation
  classifier.py            XGBoost, person-grouped cross-validation, permutation test, SHAP
  classifier_metrics.py    performance metrics, logistic regression baseline, calibration
  sensitivity.py           leave-one-dataset-out
  enrichment.py            Gene Ontology enrichment
  integration_metrics.py   batch silhouette, NMI, ARI
  donor_level.py           DESeq2 (all nuclei and by cell class), region x diagnosis interaction with controls
  seaad.py                 PFC versus EC within the same donors (SEA-AD)
  figures.py, manuscript_figures.py, tables.py   figures and tables of the manuscript
  run.py                   command line entry point
```

No threshold, donor, gene list or path is written in the Python files.

## Data

All paths are set in `config/config.yaml` (`paths` and `seaad.dir`); nothing is hard-coded.

1. Download the supplementary files of GSE147528, GSE138852, GSE129308, GSE157827 and GSE174367 from GEO
   into `<data>/<accession>/`.
2. For the SEA-AD step, place the donor x region pseudobulk counts of the SEA-AD atlas
   (`C3_pseudobulk.csv.gz`, `C3_units.csv`, optionally `C3_pseudobulk_by_cell_type.csv.gz`) in `seaad.dir`.
   The step is skipped if the folder is missing.

## Run

```
pip install -r requirements.txt
python -m adregional.run            # runs every step whose output is missing
python -m adregional.run --list     # steps and their outputs
python -m adregional.run --steps donor_level figures
python -m adregional.run --force    # recompute everything
```

`AD_CONFIG=<file>` selects another configuration file and `AD_ROOT=<folder>` overrides `paths.root`.
Results are written to `<root>/<paths.results>/`. scVI training is much faster on a GPU.

## Reproducibility

One random seed (`seed` in the configuration) is used for scVI, Leiden, UMAP, subsampling, XGBoost and the permutation test.
