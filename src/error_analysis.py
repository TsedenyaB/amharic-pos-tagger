"""
Task 7 - error analysis on the WIC test set and the GPAC manual sample.

Finds concrete errors for each cause listed in the specification and writes
results/task7_error_examples.md, plus two small diagnostic experiments:
  * smoothing: the alpha = 1 model vs the chosen model on the VALIDATION set
  * domain shift: GPAC unknown-token rate with homophone folding switched on
(These are analyses only; the model chosen on validation is not changed.)
"""
import collections
import sys

import numpy as np
import pandas as pd

from config import MODELS, RESULTS, GPAC_DIR
from hmm import HMMTagger
from preprocess import read_split

N_PER_CAUSE = 2


def context(sent_words, i, width=4):
    lo, hi = max(0, i - width), min(len(sent_words), i + width + 1)
    return " ".join(("[" + w + "]") if j == i else w for j, w in enumerate(sent_words[lo:hi], lo))


def main():
    m = HMMTagger.load(MODELS)
    train = read_split("train")
    train_tags = collections.Counter(t for s in train for _, t in s)
    word_tags = collections.defaultdict(collections.Counter)
    for s in train:
        for w, t in s:
            word_tags[m.norm(w)][t] += 1

    pred = pd.read_csv(RESULTS / "task5_test_predictions.tsv", sep="\t", dtype=str,
                       keep_default_na=False, quoting=3)
    sents = {sid: g.reset_index(drop=True) for sid, g in pred.groupby(pred.sent_id.astype(int))}
    T = m.tag_index

    found = collections.defaultdict(list)
    for sid, g in sents.items():
        words = g.word.tolist()
        for i, r in g.iterrows():
            if r.gold == r.hmm:
                continue
            w = m.norm(r.word)
            known = m.is_known(r.word)
            prev_ok = i == 0 or g.hmm[i - 1] == g.gold[i - 1]
            ex = dict(source="WIC test", sent_id=sid, word=r.word, gold=r.gold, pred=r.hmm,
                      context=context(words, i), symbol=r.symbol,
                      train_tags=dict(word_tags[w].most_common(4)) if w in word_tags else {})
            if " " in r.word:
                found["6 tokenisation / preprocessing"].append(ex)
            elif not known:
                found["2 unknown word (rich morphology)"].append(ex)
            elif train_tags[r.gold] < 300:
                found["4 rare tag"].append(ex)
            elif len(word_tags[w]) >= 2 and prev_ok:
                bg, bp = m.B[T[r.gold], m.sym_index[w]], m.B[T[r.hmm], m.sym_index[w]]
                if bg > bp:
                    ex["note"] = (f"B(gold)={bg:.2e} > B(pred)={bp:.2e}: the emission favours the gold tag, "
                                  f"but the single previous tag ({g.hmm[i - 1] if i else 'START'}) "
                                  f"pulled the path to {r.hmm}")
                    found["5 first-order limit (transition overrides word evidence)"].append(ex)
                else:
                    found["1 ambiguous word (tag depends on context)"].append(ex)

    # Smoothing: alpha = 1 vs chosen alpha, measured on VALIDATION (the test set is
    # used only once, in evaluate.py; this mirrors the alpha table of Task 2)
    big = HMMTagger(1.0, m.k, m.unk_mode, m.homophones).fit(train)
    val = read_split("val")
    flips, gold_all, pb_all, ps_all = [], [], [], []
    for s in val:
        ws = [w for w, _ in s]
        p_big, p_small = big.tag(ws), m.tag(ws)
        for i, (w, t) in enumerate(s):
            gold_all.append(t); pb_all.append(p_big[i]); ps_all.append(p_small[i])
            if p_small[i] == t and p_big[i] != t and len(flips) < 50:
                flips.append(dict(source="WIC validation", word=w, gold=t, pred=p_big[i], context=context(ws, i),
                                  note=f"alpha=1 predicts {p_big[i]}; chosen alpha={m.alpha} gets {t}"))
    rare = [t for t, c in train_tags.items() if c < 300]
    pb_all, gold_all = np.array(pb_all), np.array(gold_all)
    rare_mask = np.isin(gold_all, rare)
    hmm_pred = np.array(ps_all)
    smooth_stats = dict(acc_alpha1=float((pb_all == gold_all).mean()),
                        acc_chosen=float((hmm_pred == gold_all).mean()),
                        rare_recall_alpha1=float((pb_all[rare_mask] == gold_all[rare_mask]).mean()),
                        rare_recall_chosen=float((hmm_pred[rare_mask] == gold_all[rare_mask]).mean()))
    # prefer flips on rare/unknown words for illustration
    found["7 smoothing (alpha)"] = flips

    # GPAC errors (manual sample)
    gp = pd.read_csv(RESULTS / "task6_gpac_manual_predictions.tsv", sep="\t", dtype=str,
                     keep_default_na=False, quoting=3)
    homo_chars = set("ሐሑሒሓሔሕሖኀኁኂኃኄኅኆሠሡሢሣሤሥሦዐዑዒዓዔዕዖፀፁፂፃፄፅፆ")
    for sid, g in gp.groupby(gp.sentence_id.astype(int)):
        g = g.reset_index(drop=True)
        words = g.word.tolist()
        for i, r in g.iterrows():
            if r.gold != r.predicted:
                ex = dict(source="GPAC manual", sent_id=sid, word=r.word, gold=r.gold, pred=r.predicted,
                          context=context(words, i), symbol=m.symbol(r.word))
                if set(r.word) & homo_chars:
                    ex["note"] = "spelled with a homophone letter that never occurs in WIC"
                found["3 domain shift (WIC news -> GPAC)"].append(ex)

    # Homophone ablation on GPAC application sample
    auto = pd.read_csv(GPAC_DIR / "gpac_auto_tagged.tsv", sep="\t", dtype=str, keep_default_na=False, quoting=3)
    hm = HMMTagger(m.alpha, m.k, m.unk_mode, True).fit(train)
    unk_plain = 1 - auto.word.map(m.is_known).mean()
    unk_homo = 1 - auto.word.map(hm.is_known).mean()
    has_homo = auto.word.map(lambda w: bool(set(w) & homo_chars)).mean()

    with open(RESULTS / "task7_error_examples.md", "w", encoding="utf-8") as f:
        f.write("# Task 7 - error examples (automatically extracted, then interpreted in REPORT.md)\n\n")
        f.write("Error counts per cause on WIC test (first matching rule wins):\n\n")
        for cause in sorted(found):
            if not cause.startswith(("3", "7")):
                f.write(f"* {cause}: {len(found[cause])}\n")
        f.write(f"* 3 domain-shift errors in the GPAC manual sample: {len(found['3 domain shift (WIC news -> GPAC)'])}\n\n")
        for cause in sorted(found):
            f.write(f"## {cause}\n\n")
            exs = found[cause]
            # pick diverse examples: different gold->pred pairs
            seen, chosen = set(), []
            for ex in exs:
                key = (ex["gold"], ex["pred"])
                if key not in seen:
                    seen.add(key); chosen.append(ex)
                if len(chosen) == (6 if cause.startswith("3") else 4):
                    break
            for ex in chosen:
                f.write(f"* **{ex['word']}** gold `{ex['gold']}` -> predicted `{ex['pred']}` "
                        f"({ex['source']}{', sent ' + str(ex['sent_id']) if 'sent_id' in ex else ''})  \n"
                        f"  context: {ex['context']}  \n")
                if ex.get("symbol") and ex["symbol"] != m.norm(ex["word"]):
                    f.write(f"  observation symbol: `{ex['symbol']}`  \n")
                if ex.get("train_tags"):
                    f.write(f"  training tags of this word: {ex['train_tags']}  \n")
                if ex.get("note"):
                    f.write(f"  {ex['note']}  \n")
            f.write("\n")
        f.write("## Diagnostics\n\n")
        f.write(f"* Smoothing, WIC validation: accuracy alpha=1: {smooth_stats['acc_alpha1']:.4f} vs alpha={m.alpha}: "
                f"{smooth_stats['acc_chosen']:.4f}; recall on rare tags (<300 training tokens): "
                f"{smooth_stats['rare_recall_alpha1']:.4f} vs {smooth_stats['rare_recall_chosen']:.4f}\n")
        f.write(f"* GPAC sample tokens containing a homophone letter absent from WIC: {has_homo:.2%}\n")
        f.write(f"* GPAC unknown-token rate: {unk_plain:.2%} without vs {unk_homo:.2%} with homophone folding\n")
    print({k: len(v) for k, v in found.items()})
    print(smooth_stats, f"GPAC unk {unk_plain:.4f} -> {unk_homo:.4f} with folding; homo tokens {has_homo:.4f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
