"""
Task 5 - final, single evaluation on the WIC TEST set (settings were fixed on
validation in train.py; nothing here feeds back into the model).

Outputs in results/:
  task5_summary.csv              HMM vs baseline: accuracy (all/known/unknown), macro & weighted F1
  task5_per_tag_hmm.csv          P/R/F1 per tag for the HMM
  task5_per_tag_baseline.csv
  task5_confusion_matrix.csv     row-normalised (gold rows, predicted columns)
  task5_confusion_matrix.png
  task5_top_confusions.csv       the most frequent gold->pred confusions
  task5_test_predictions.tsv     every test token with gold and both predictions

The suffix unknown-word experiment (Task 7, not the submitted model) is scored on
VALIDATION in train.py, so the test set is used exactly once, here, for the submitted model.
"""
import sys
import collections

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from config import MODELS, RESULTS
from hmm import HMMTagger
from metrics import MostFrequentTagBaseline, predict, accuracy, macro_f1, weighted_f1, per_tag_report
from preprocess import read_split


def main():
    train, test = read_split("train"), read_split("test")
    hmm = HMMTagger.load(MODELS)
    base = MostFrequentTagBaseline(hmm.norm).fit(train)

    words, gold, pred_h = predict(hmm, test)
    _, _, pred_b = predict(base, test)
    g, ph, pb = map(np.array, (gold, pred_h, pred_b))
    known = np.array([hmm.is_known(w) for w in words])                      # in HMM vocabulary V
    seen = np.array([hmm.norm(w) in base.lex for w in words])               # seen at all in training

    rows = []
    for name, p in (("HMM + Viterbi", ph), ("Most-frequent-tag baseline", pb)):
        rows.append({"system": name,
                     "accuracy": accuracy(g, p),
                     "acc_known (in V)": accuracy(g[known], p[known]),
                     "acc_unknown (-> <UNK>)": accuracy(g[~known], p[~known]),
                     "acc_seen_in_train": accuracy(g[seen], p[seen]),
                     "acc_unseen_in_train": accuracy(g[~seen], p[~seen]),
                     "macro_F1": macro_f1(gold, list(p)),
                     "weighted_F1": weighted_f1(gold, list(p))})
    summary = pd.DataFrame(rows).round(4)
    summary.to_csv(RESULTS / "task5_summary.csv", index=False)
    print(summary.T.to_string())
    print(f"test tokens={len(g)}  unknown (not in V)={(~known).sum()} ({(~known).mean():.2%})  "
          f"unseen in train={(~seen).sum()} ({(~seen).mean():.2%})")
    with open(RESULTS / "task5_counts.txt", "w") as f:
        f.write(f"test_tokens={len(g)}\nunknown_not_in_V={(~known).sum()}\nunknown_rate={(~known).mean():.4f}\n"
                f"unseen_in_train={(~seen).sum()}\nunseen_rate={(~seen).mean():.4f}\n")

    per_tag_report(gold, pred_h).to_csv(RESULTS / "task5_per_tag_hmm.csv", index=False)
    per_tag_report(gold, pred_b).to_csv(RESULTS / "task5_per_tag_baseline.csv", index=False)

    labels = sorted(set(gold) | set(pred_h))
    cm = confusion_matrix(gold, pred_h, labels=labels)
    with np.errstate(invalid="ignore"):
        cm_norm = np.nan_to_num(cm / cm.sum(axis=1, keepdims=True))
    pd.DataFrame(cm_norm.round(4), index=labels, columns=labels).to_csv(RESULTS / "task5_confusion_matrix.csv")
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(RESULTS / "task5_confusion_counts.csv")
    plt.figure(figsize=(15, 13))
    annot = np.where(cm_norm >= 0.05, np.char.mod("%.2f", cm_norm), "")
    sns.heatmap(cm_norm, xticklabels=labels, yticklabels=labels, cmap="Blues", vmin=0, vmax=1,
                annot=annot, fmt="", annot_kws={"size": 6})
    plt.title("HMM confusion matrix on WIC test (row-normalised: gold rows, predicted columns)")
    plt.xlabel("predicted tag"); plt.ylabel("gold tag")
    plt.tight_layout(); plt.savefig(RESULTS / "task5_confusion_matrix.png", dpi=150); plt.close()

    conf = collections.Counter((a, b) for a, b in zip(gold, pred_h) if a != b)
    gold_count = collections.Counter(gold)
    top = pd.DataFrame([{"gold": a, "predicted": b, "count": c,
                         "share_of_gold_tag_%": round(100 * c / gold_count[a], 2),
                         "share_of_all_errors_%": round(100 * c / sum(conf.values()), 2)}
                        for (a, b), c in conf.most_common(10)])
    top.to_csv(RESULTS / "task5_top_confusions.csv", index=False)
    print(top.head(5).to_string(index=False))

    # token-level predictions, with sentence ids, for error analysis
    out, i = [], 0
    for sid, s in enumerate(test, 1):
        for w, t in s:
            out.append((sid, w, t, pred_h[i], pred_b[i], hmm.symbol(w)))
            i += 1
    pd.DataFrame(out, columns=["sent_id", "word", "gold", "hmm", "baseline", "symbol"]).to_csv(
        RESULTS / "task5_test_predictions.tsv", sep="\t", index=False, encoding="utf-8", quoting=3)



if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
