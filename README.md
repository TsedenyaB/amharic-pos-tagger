# Amharic POS Tagger: supervised HMM + Viterbi (NLP Assignment 2)

A first-order HMM part-of-speech tagger for Amharic. It is trained by
maximum-likelihood counting with add-α smoothing on the WIC corpus, decoded with a
Viterbi algorithm written from scratch in log space, and applied to GPAC.
The full write-up is in [REPORT.md](REPORT.md) and, as a Word file,
[report/final_report.docx](report/final_report.docx).

Group: Teyiba Aman (UGR/7407/15), Hikma Oumer (UGR/6192/15), Entisar Elias (UGR/4241/15),
Bethelihem Wonimneh (UGR/7686/15), Tsedenya Bazezew (UGR/9693/15).

## Setup

Python 3.10+ (tested with 3.13).

```powershell
pip install -r requirements.txt
```

No HMM or tagging library is used. scikit-learn is only used for the metrics.

Data:

* `data/raw/wic.vert.gz`: WIC corpus (already included), from https://nlp.fi.muni.cz/projects/habit/download/wic.vert.gz
* GPAC (`GPAC.txt`, about 1 GB): too large to ship in the zip. **Put it at
  `data/raw/GPAC.txt`** (next to `wic.vert.gz`) and it is found automatically. Otherwise it is
  read from `%USERPROFILE%\Downloads\GPAC.txt`, or you can pass `--gpac PATH`.

## Reproduce everything (one command)

```powershell
python src/run_all.py
```

This takes about 2–3 minutes. It retrains the model from the raw corpus and
regenerates every number in the report (all seeds are fixed to 42).

| step | script | task |
|---|---|---|
| parse WIC, normalise, split by article | `src/preprocess.py` | 1 |
| validation grid (α, k, UNK mode, homophone folding), final training, π/A/B exports | `src/train.py` | 2 |
| worked Viterbi example, underflow demo, example sentences | `src/worked_example.py` | 3 |
| command-line / GUI tagger, 5-sentence demo | `src/tagger.py` | 4 |
| test-set evaluation, baseline, confusion matrix | `src/evaluate.py` | 5 |
| GPAC sampling + tagging, manual-sample evaluation, annotator agreement | `src/gpac.py` | 6 |
| error extraction and diagnostics | `src/error_analysis.py` | 7 |
| JSON/CSV copies of the data, model and metrics | `src/export_formats.py` | – |
| Word version of REPORT.md (with figures) | `src/build_report_docx.py` | report |

Core modules: `src/amharic_text.py` (the shared normalisation and tokenisation
rules, plus UNK classes), `src/hmm.py` (counting and smoothing, save/load),
`src/viterbi.py` (decoder), `src/metrics.py` (baseline and metrics).

**Improvement experiment (not the submitted model).** `src/hmm.py` also has a
TnT-style suffix model for unknown words (`unk_mode` `suffix` / `suffix_classes`).
The validation grid scores it, but the submitted model is chosen only among the
modes the specification defines (`SUBMITTED_UNK_MODES` in `src/config.py`).
`src/train.py` compares the best suffix setting with the submitted model on **validation**
(`results/task2_suffix_experiment_val.csv`, REPORT.md §5.5), and `src/gpac.py evaluate` scores
it on the GPAC manual sample (`results/task6_gpac_suffix_experiment.csv`).

## GPAC manual annotation (Task 6)

| file | what it is |
|---|---|
| `data/gpac/gpac_manual_template.tsv` | the 25 sentences (225 tokens) to annotate, gold column empty |
| `data/gpac/annotator_A.xlsx` | team 1 (Teyiba Aman, Hikma Oumer, Entisar Elias), independent annotation |
| `data/gpac/annotator_B.xlsx` | team 2 (Bethelihem Wonimneh, Tsedenya Bazezew), independent annotation |
| `data/gpac/gpac_manual_draft.tsv` | drafted reference consulted during adjudication |
| `data/gpac/gpac_manual_gold.tsv` | **final gold**: the group's adjudicated tags (`data/gpac/Annotator_final.docx`) after the WIC-convention check |

| `data/gpac/Annotator_final.docx` | the group's adjudication record (all 25 sentences with the agreed tags) |

`python src/gpac.py agreement` writes `results/task6_gpac_annotation_agreement.md`
(team A vs team B: 94.2%, Cohen's κ = 0.936). The gold file is hand-made data: `run_all.py`
reads it and never overwrites it.

**The test set is used exactly once**: `src/evaluate.py` scores the submitted model on it.
Every other comparison (α, k, UNK mode, the suffix experiment, the α = 1 smoothing diagnostic
in Task 7) is made on the validation set.


## Using the tagger (Task 4)

The tagger loads the saved parameters from `models/`. It never retrains.

```powershell
python src/tagger.py "ጉባኤው ዛሬ ተጠናቀቀ ።"
```

```powershell
python src/tagger.py --gui
```

```powershell
python src/tagger.py --file my_text.txt
```

```powershell
python src/tagger.py --demo
```

Run `python src/tagger.py` with no arguments for an interactive prompt (an empty line quits).
Words that are mapped to an `<UNK…>` symbol are marked with `*`. In the GUI they are highlighted in yellow.

## Output files

| folder | contents |
|---|---|
| `data/processed/` | `train.tsv`, `val.tsv`, `test.tsv`, `all.tsv` (columns `sent_id doc_id word tag`) |
| `models/` | `hmm_params.npz` (smoothed π, A, B and the raw counts), `hmm_meta.json`, `vocabulary.txt`, `B_full.tsv` |
| `results/task1_*` | corpus summary, tag inventory, preprocessing log |
| `results/task2_*` | validation grid, α and k tables, π, A (CSV + heatmap), top words of B, suffix experiment on validation |
| `results/task3_*` | worked example with every table, V and backpointer matrices |
| `results/task4_demo_output.txt` | tagger demo on 5 new sentences |
| `results/task5_*` | summary vs baseline, per-tag P/R/F1, confusion matrix (CSV + PNG), top confusions, all predictions |
| `data/gpac/` | **Application:** `gpac_sample_sentences.txt`, `gpac_auto_tagged.tsv`. **Evaluation:** `gpac_manual_template.tsv`, `gpac_manual_gold.tsv` |
| `results/task6_*` | GPAC application report and unknown words; manual-sample evaluation; annotator agreement |
| `results/task7_error_examples.md` | the extracted error examples and diagnostics |
| `report/final_report.docx` | the technical report as a Word document |

`src/export_formats.py` (run by `run_all.py`) also writes plain JSON/CSV copies:
`data/processed/{train,validation,test}.json`,
`models/{initial,transition,emission}_probabilities.json`, `models/vocabulary.json`,
`results/metrics.json`, `results/confusion_matrix.csv`, and `results/gpac_tagged.csv`
(columns `Sentence ID, Word, Predicted tag`).

REPORT.md is written by hand from these results. After editing it, rebuild the Word file with
`python src/build_report_docx.py`.
