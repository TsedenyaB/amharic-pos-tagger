"""
Writes the project outputs in the plain JSON/CSV layout of the suggested
project structure, alongside the TSV/NPZ files the pipeline already uses:

  data/processed/train.json, validation.json, test.json
      [{"sent_id", "doc_id", "words": [...], "tags": [...]}, ...]
  models/initial_probabilities.json      {tag: pi}
  models/transition_probabilities.json   {prev_tag: {next_tag: A}}
  models/emission_probabilities.json     {tag: {"seen": {word: B}, "unseen": floor}}
  models/vocabulary.json                 {"vocabulary": [...], "unk_symbols": [...], "tags": [...]}
  results/metrics.json                   WIC test + baseline + per-tag + GPAC manual eval
  results/confusion_matrix.csv           row-normalised confusion matrix
  results/gpac_tagged.csv                Sentence ID, Word, Predicted tag
"""
import json
import shutil
import sys

import pandas as pd

from config import PROCESSED, MODELS, RESULTS, GPAC_DIR
from hmm import HMMTagger


def dump(obj, path):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", path.relative_to(path.parents[1]))


def main():
    # processed corpus as JSON
    for src, dst in (("train", "train"), ("val", "validation"), ("test", "test")):
        df = pd.read_csv(PROCESSED / f"{src}.tsv", sep="\t", dtype=str, keep_default_na=False, quoting=3)
        sents = [{"sent_id": int(sid), "doc_id": g.doc_id.iloc[0],
                  "words": g.word.tolist(), "tags": g.tag.tolist()}
                 for sid, g in df.groupby(df.sent_id.astype(int), sort=True)]
        dump(sents, PROCESSED / f"{dst}.json")

    # model parameters as JSON (the smoothed values the tagger uses)
    m = HMMTagger.load(MODELS)
    T = m.tags
    dump({t: float(m.pi[i]) for i, t in enumerate(T)}, MODELS / "initial_probabilities.json")
    dump({tp: {t: float(m.A[i, j]) for j, t in enumerate(T)} for i, tp in enumerate(T)},
         MODELS / "transition_probabilities.json")
    S = len(m.symbols)
    emis = {}
    for i, t in enumerate(T):
        seen = {m.symbols[j]: float(m.B[i, j]) for j in range(S) if m.c_emit[i, j] > 0}
        emis[t] = {"seen": seen, "unseen": float(m.alpha / (m.c_tag[i] + m.alpha * S))}
    dump({"note": "B(t,w) for every observed (tag, word) pair; any other word in the "
                  "vocabulary gets the tag's 'unseen' (smoothed) value",
          "alpha": m.alpha, "emissions": emis}, MODELS / "emission_probabilities.json")
    dump({"tags": T, "unk_symbols": list(m.unk_symbols), "vocabulary": sorted(m.vocab),
          "settings": {"alpha": m.alpha, "k": m.k, "unk_mode": m.unk_mode, "homophones": m.homophones}},
         MODELS / "vocabulary.json")

    # metrics
    metrics = {"wic_test": pd.read_csv(RESULTS / "task5_summary.csv").to_dict("records"),
               "per_tag_hmm": pd.read_csv(RESULTS / "task5_per_tag_hmm.csv").to_dict("records"),
               "top_confusions": pd.read_csv(RESULTS / "task5_top_confusions.csv").head(5).to_dict("records"),
               "validation_grid": pd.read_csv(RESULTS / "task2_validation_grid.csv").to_dict("records")}
    if (RESULTS / "task6_gpac_manual_eval.csv").exists():
        metrics["gpac_manual"] = pd.read_csv(RESULTS / "task6_gpac_manual_eval.csv").to_dict("records")
    dump(metrics, RESULTS / "metrics.json")
    shutil.copyfile(RESULTS / "task5_confusion_matrix.csv", RESULTS / "confusion_matrix.csv")

    # GPAC automatic output with the column names from the specification
    auto = GPAC_DIR / "gpac_auto_tagged.tsv"
    if auto.exists():
        g = pd.read_csv(auto, sep="\t", dtype=str, keep_default_na=False, quoting=3)
        g.rename(columns={"sentence_id": "Sentence ID", "word": "Word", "predicted_tag": "Predicted tag"})[
            ["Sentence ID", "Word", "Predicted tag"]].to_csv(RESULTS / "gpac_tagged.csv", index=False,
                                                            encoding="utf-8-sig")
        print("wrote results/gpac_tagged.csv")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
