"""Command line entry point: python -m adregional.run [--steps ...] [--force] [--list].
A step runs only if its outputs are missing; later steps then run too."""
import argparse
import os

from .settings import COMPARISONS, N_PERM, RES, report_design
from .qc import build_cache
from .integration import run_integration
from .differential_expression import run_deg, pseudobulk_confirm
from .classifier import run_classification
from .sensitivity import lodo
from .enrichment import enrichment
from .integration_metrics import integration_metrics
from .figures import fig_umap_balanced, fig_shap
from .tables import build_S1_and_figure_numbers
from . import classifier_metrics, donor_level, seaad, manuscript_figures

TAGS = [c[0] for c in COMPARISONS]


def _seaad(force):
    if os.path.exists(os.path.join(seaad.SEAAD_DIR, "C3_units.csv")):
        seaad.run(force=force)
    else:
        print(f"SEA-AD files not found in {seaad.SEAAD_DIR}, step skipped")


def _figures(force):
    fig_umap_balanced()
    fig_shap()
    manuscript_figures.run()


# name, outputs that mark the step as done, function(force)
STEPS = [
    ("qc",                 ["cache_qc_FULL.pkl", "per_sample_QC.csv"],          lambda force: build_cache()),
    ("integration",        [f"{t}_integrated.h5ad" for t in TAGS],              lambda force: run_integration()),
    ("deg",                [f"deg_{t}.csv" for t in TAGS],                      lambda force: run_deg()),
    ("pseudobulk",         [f"pseudobulk_{t}.csv" for t in TAGS],               lambda force: [pseudobulk_confirm(t, rf, rs) for t, rf, rs, _ in COMPARISONS]),
    ("classifier",         [f"classification_{N_PERM}perm.csv"],                lambda force: run_classification()),
    ("leave_one_out",      [f"lodo_{t}.csv" for t in TAGS],                     lambda force: [lodo(t, rf, rs) for t, rf, rs, _ in COMPARISONS]),
    ("enrichment",         [f"go_AD_{t}.csv" for t in TAGS],                    lambda force: [enrichment(t) for t in TAGS]),
    ("integration_metrics", ["integration_quality.csv"],                        lambda force: integration_metrics()),
    ("table_s1",           ["Table_S1.xlsx"],                                   lambda force: build_S1_and_figure_numbers()),
    ("classifier_metrics", ["classifier_metrics_summary.csv"],                  lambda force: classifier_metrics.run(force=force)),
    ("donor_level",        [f"interaction_{t}.csv" for t in TAGS],              lambda force: donor_level.run(force=force)),
    ("seaad",              [f"seaad_deseq2_{seaad.SEAAD_TAG}.csv"],             _seaad),
    ("figures",            ["FIG7_classification.png"],                         _figures),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", nargs="+", choices=[s[0] for s in STEPS], help="run only these steps")
    parser.add_argument("--force", action="store_true", help="recompute even if the outputs exist")
    parser.add_argument("--list", action="store_true", help="list the steps and exit")
    args = parser.parse_args()
    if args.list:
        for name, outputs, _ in STEPS:
            print(f"{name:20s} {', '.join(outputs)}")
        return
    report_design()
    rerun = args.force
    for name, outputs, run in STEPS:
        if args.steps:
            if name in args.steps:
                print(f"\n>>> {name}")
                run(True)
            continue
        # a step runs if its output is missing; every later step then runs too, so results belong to one run
        rerun = rerun or not all(os.path.exists(f"{RES}/{f}") for f in outputs)
        if rerun:
            print(f"\n>>> {name}")
            run(True)
        else:
            print(f"{name}: found, skipped")
    print("\ndone")


if __name__ == "__main__":
    main()
