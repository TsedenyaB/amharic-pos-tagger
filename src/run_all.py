"""
One command that retrains the model from the raw corpus and reproduces every
reported number:

    python src/run_all.py [--gpac PATH_TO_GPAC.txt]

Steps: preprocess WIC -> tune on validation + train + export parameters ->
worked Viterbi example -> test evaluation -> tagger demo -> GPAC application ->
GPAC manual evaluation and annotator agreement (needs data/gpac/gpac_manual_gold.tsv
and the two annotator files) -> error analysis -> JSON/CSV exports -> Word report.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from config import DEFAULT_GPAC, GPAC_DIR

HERE = Path(__file__).resolve().parent


def run(*args):
    print(f"\n===== python {' '.join(args)} =====", flush=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    subprocess.run([sys.executable, *args], cwd=HERE, check=True, env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpac", default=str(DEFAULT_GPAC), help="path to GPAC.txt")
    a = ap.parse_args()

    run("preprocess.py")            # Task 1
    run("train.py")                 # Task 2 (validation grid, final model, pi/A/B exports)
    run("worked_example.py")        # Task 3
    run("evaluate.py")              # Task 5
    run("tagger.py", "--demo")      # Task 4
    if Path(a.gpac).exists():
        run("gpac.py", "apply", "--gpac", a.gpac)     # Task 6 application
    else:
        print(f"GPAC not found at {a.gpac}: skipping the application step")
    if (GPAC_DIR / "gpac_manual_gold.tsv").exists():
        run("gpac.py", "evaluate")                    # Task 6 evaluation
        if (GPAC_DIR / "annotator_A.xlsx").exists() and (GPAC_DIR / "annotator_B.xlsx").exists():
            run("gpac.py", "agreement")               # Task 6 annotator agreement
        run("error_analysis.py")                      # Task 7
    run("export_formats.py")                          # JSON/CSV copies of data, model, metrics
    run("build_report_docx.py")                       # REPORT.md -> report/final_report.docx
    print("\nAll done. Results are in results/, parameters in models/.")


if __name__ == "__main__":
    main()
