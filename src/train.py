"""
Task 2 - choose settings on VALIDATION, train the final HMM on TRAINING data,
save the parameters and export pi, A, B.

Outputs
  results/task2_validation_grid.csv      accuracy for every (alpha, k, unk, homophones)
  results/task2_suffix_experiment.json   best suffix-model setting (experiment, not submitted)
  results/task2_suffix_experiment_val.csv  that setting vs the submitted model, on VALIDATION
  results/task2_alpha_results.csv        accuracy per alpha (other settings at best values)
  results/task2_pi.csv                   initial probabilities
  results/task2_A.csv / task2_A_heatmap.png
  results/task2_B_top_words.csv          top-10 words per tag
  models/B_full.tsv                       the full emission matrix (long format)
  models/hmm_params.npz, hmm_meta.json, vocabulary.txt
"""
import itertools
import json
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import MODELS, RESULTS, ALPHAS, KS, UNK_MODES, HOMOPHONES, SUBMITTED_UNK_MODES
from hmm import HMMTagger
from metrics import predict, accuracy, macro_f1, weighted_f1
from preprocess import read_split


def tune(train, val):
    rows = []
    for alpha, k, unk, hom in itertools.product(ALPHAS, KS, UNK_MODES, HOMOPHONES):
        t0 = time.time()
        m = HMMTagger(alpha, k, unk, hom).fit(train)
        words, gold, pred = predict(m, val)
        known = np.array([m.is_known(w) for w in words])
        g, p = np.array(gold), np.array(pred)
        rows.append(dict(alpha=alpha, k=k, unk_mode=unk, homophones=hom,
                         val_accuracy=round(accuracy(g, p), 4),
                         val_known_acc=round(accuracy(g[known], p[known]), 4),
                         val_unknown_acc=round(accuracy(g[~known], p[~known]), 4),
                         val_macro_f1=round(macro_f1(gold, pred), 4),
                         val_unknown_rate=round(1 - known.mean(), 4),
                         seconds=round(time.time() - t0, 1)))
        print(rows[-1])
    return pd.DataFrame(rows)


def suffix_experiment(train, val, settings, experiment):
    """Improvement experiment (Task 7), NOT the submitted model: the best suffix
    unknown-word setting vs the submitted setting, both scored on VALIDATION.
    The test set is never used here, so it stays a single final evaluation."""
    rows = []
    for name, s in (("submitted HMM (" + settings["unk_mode"] + ")", settings),
                    (f"experiment: HMM + {experiment['unk_mode']} (alpha={experiment['alpha']})", experiment)):
        m = HMMTagger(**s).fit(train)
        words, gold, pred = predict(m, val)
        known = np.array([m.is_known(w) for w in words])
        g, p = np.array(gold), np.array(pred)
        rows.append({"system": name, "val_accuracy": accuracy(g, p),
                     "acc_known (in V)": accuracy(g[known], p[known]),
                     "acc_unknown": accuracy(g[~known], p[~known]),
                     "macro_F1": macro_f1(gold, pred), "weighted_F1": weighted_f1(gold, pred)})
    df = pd.DataFrame(rows).round(4)
    df.to_csv(RESULTS / "task2_suffix_experiment_val.csv", index=False)
    print(df.to_string(index=False))


def export_parameters(m):
    T = m.tags
    pi = pd.DataFrame({"tag": T, "count_start": m.c_start.astype(int), "pi": m.pi.round(6)})
    pi.sort_values("pi", ascending=False).to_csv(RESULTS / "task2_pi.csv", index=False)

    A = pd.DataFrame(m.A, index=T, columns=T)
    A.index.name = "prev_tag \\ next_tag"
    A.round(6).to_csv(RESULTS / "task2_A.csv")
    plt.figure(figsize=(14, 12))
    sns.heatmap(A, cmap="viridis", square=True, cbar_kws={"label": "P(t | t')"})
    plt.title(f"Transition matrix A (alpha={m.alpha}); rows = previous tag t', columns = next tag t")
    plt.xlabel("next tag t"); plt.ylabel("previous tag t'")
    plt.tight_layout(); plt.savefig(RESULTS / "task2_A_heatmap.png", dpi=150); plt.close()

    top = []
    for i, t in enumerate(T):
        order = np.argsort(-m.c_emit[i])[:10]
        for rank, j in enumerate(order, 1):
            if m.c_emit[i, j] > 0:
                top.append(dict(tag=t, rank=rank, word=m.symbols[j],
                                count=int(m.c_emit[i, j]), B=round(float(m.B[i, j]), 6)))
    pd.DataFrame(top).to_csv(RESULTS / "task2_B_top_words.csv", index=False, encoding="utf-8")

    # Full B in long format (only observed pairs + the shared smoothed floor per tag)
    with open(MODELS / "B_full.tsv", "w", encoding="utf-8") as f:
        f.write("tag\tword\tcount\tB\n")
        for i, t in enumerate(T):
            for j in np.nonzero(m.c_emit[i])[0]:
                f.write(f"{t}\t{m.symbols[j]}\t{int(m.c_emit[i, j])}\t{m.B[i, j]:.8g}\n")
            floor = m.alpha / (m.c_tag[i] + m.alpha * len(m.symbols))
            f.write(f"{t}\t*UNSEEN*\t0\t{floor:.8g}\n")
    np.save(MODELS / "B_full_matrix.npy", m.B)


def main():
    train, val = read_split("train"), read_split("val")
    grid = tune(train, val)
    grid.to_csv(RESULTS / "task2_validation_grid.csv", index=False)

    # stable sort: on a tie the earlier (simpler) grid entry wins
    def pick(rows):
        b = rows.sort_values(["val_accuracy", "val_macro_f1"], ascending=False, kind="mergesort").iloc[0]
        return dict(alpha=float(b.alpha), k=int(b.k), unk_mode=b.unk_mode, homophones=bool(b.homophones))

    settings = pick(grid[grid.unk_mode.isin(SUBMITTED_UNK_MODES)])
    experiment = pick(grid[~grid.unk_mode.isin(SUBMITTED_UNK_MODES)])
    (RESULTS / "task2_suffix_experiment.json").write_text(json.dumps(experiment, indent=2))
    print("Suffix experiment, best on validation:", experiment)
    # alpha table: other settings fixed at their best values
    alpha_tab = grid[(grid.k == settings["k"]) & (grid.unk_mode == settings["unk_mode"])
                     & (grid.homophones == settings["homophones"])]
    alpha_tab.to_csv(RESULTS / "task2_alpha_results.csv", index=False)
    k_tab = grid[(grid.alpha == settings["alpha"]) & (grid.unk_mode == settings["unk_mode"])
                 & (grid.homophones == settings["homophones"])]
    k_tab.to_csv(RESULTS / "task2_k_results.csv", index=False)
    (RESULTS / "task2_chosen_settings.json").write_text(json.dumps(settings, indent=2))
    print("Chosen on validation:", settings)

    suffix_experiment(train, val, settings, experiment)

    m = HMMTagger(**settings).fit(train)          # final model: training set only
    m.save(MODELS)
    export_parameters(m)
    print(f"|T|={len(m.tags)}  |V|={len(m.vocab)}  |U|={len(m.unk_symbols)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
