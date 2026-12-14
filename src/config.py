"""Paths and fixed settings shared by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_WIC = ROOT / "data" / "raw" / "wic.vert.gz"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
GPAC_DIR = ROOT / "data" / "gpac"

# GPAC is ~1 GB, so it is not shipped in the zip. Put it at data/raw/GPAC.txt
# (preferred), or leave it in your Downloads folder, or pass --gpac PATH.
_GPAC_IN_PROJECT = ROOT / "data" / "raw" / "GPAC.txt"
DEFAULT_GPAC = _GPAC_IN_PROJECT if _GPAC_IN_PROJECT.exists() else Path.home() / "Downloads" / "GPAC.txt"

SEED = 42
SPLIT = (0.8, 0.1, 0.1)          # train / validation / test share of ARTICLES

# Validation grid (Task 2D/2E). The test set is never used to choose these.
ALPHAS = [1.0, 0.1, 0.01, 0.001]
KS = [1, 2]
UNK_MODES = ["single", "classes", "suffix", "suffix_classes"]
# The submitted model is chosen among the modes the specification defines
# (Task 2D/2E: one <UNK>, or surface-feature <UNK> classes), whose unknown-word
# emissions all live in the saved B matrix. The suffix modes are an
# improvement experiment (Task 7): scored in the same grid, but never submitted.
SUBMITTED_UNK_MODES = ["single", "classes"]
HOMOPHONES = [False, True]

for p in (PROCESSED, MODELS, RESULTS, GPAC_DIR):
    p.mkdir(parents=True, exist_ok=True)
