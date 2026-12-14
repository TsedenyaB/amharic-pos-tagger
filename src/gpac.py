"""
Task 6 - Application to GPAC (unannotated) and a small manual evaluation.

  python gpac.py apply [--gpac PATH]   sample + segment + tag >= 500 sentences
  python gpac.py evaluate              score the manually tagged sample
  python gpac.py agreement             inter-annotator agreement of the two teams

APPLICATION (automatic, no gold tags)
  data/gpac/gpac_sample_sentences.txt       the selected raw sentences
  data/gpac/gpac_auto_tagged.tsv            sentence_id, word, predicted_tag, unknown
  results/task6_gpac_unknown_words.csv      most frequent unknown words
  results/task6_gpac_application.md         selection procedure + unknown-token share

EVALUATION (manual gold tags)
  data/gpac/gpac_manual_template.tsv        20+ sentences to annotate (gold column empty)
  data/gpac/gpac_manual_gold.tsv            the annotated copy (filled in by hand)
  results/task6_gpac_manual_eval.*          accuracy / macro F1 against the manual tags
  results/task6_gpac_suffix_experiment.csv  the suffix experiment (Task 7) on the same sample

AGREEMENT (who annotated, and how consistently)
  data/gpac/annotator_A.xlsx, annotator_B.xlsx   the two teams' independent annotations
  data/gpac/gpac_manual_draft.tsv                 AI-drafted reference consulted in adjudication
  results/task6_gpac_annotation_agreement.md      % agreement and Cohen's kappa, all disagreements

Selection: GPAC.txt is ~1 GB with almost no line breaks, so reading it whole is
wasteful. We read N_CHUNKS blocks of CHUNK bytes at offsets drawn with the fixed
seed, spread over the whole file (so several sources/genres are covered), decode
them as UTF-8, drop the first and last (cut) sentence of every block, segment with
the Task 1 rules (። / ፡፡ / ? / ! / ፧) and keep sentences that
  * have 4-40 tokens,
  * are >= 95% Ethiopic script among letters (no mostly-Latin text),
  * end with a sentence-final mark, are not duplicates, and do not occur in WIC.
From that pool N_SAMPLE sentences are drawn with the same seed.
"""
import argparse
import collections
import json
import os
import random
import re
import sys

import pandas as pd

from config import DEFAULT_GPAC, GPAC_DIR, MODELS, RESULTS, PROCESSED, SEED
from hmm import HMMTagger
from amharic_text import tokenise, split_sentences, SENT_END
from metrics import accuracy, macro_f1, weighted_f1, per_tag_report
from preprocess import read_split

N_CHUNKS, CHUNK, N_SAMPLE, N_MANUAL = 40, 1_000_000, 600, 25
_ETH = re.compile("[ሀ-፿]")
_LETTER = re.compile(r"[^\W\d_]")


def candidate_sentences(path, seed=SEED):
    size = os.path.getsize(path)
    rng = random.Random(seed)
    offsets = sorted(rng.randrange(0, size - CHUNK) for _ in range(N_CHUNKS))
    pool = []
    with open(path, "rb") as f:
        for off in offsets:
            f.seek(off)
            text = f.read(CHUNK).decode("utf-8", "ignore")
            sents = split_sentences(tokenise(text))[1:-1]          # drop cut first/last
            pool += [(off, s) for s in sents]
    return pool, offsets, size


def keep(sent):
    if not (4 <= len(sent) <= 40) or sent[-1] not in SENT_END:
        return False
    letters = _LETTER.findall("".join(sent))
    return bool(letters) and sum(bool(_ETH.match(c)) for c in letters) / len(letters) >= 0.95


def apply(gpac_path):
    model = HMMTagger.load(MODELS)
    pool, offsets, size = candidate_sentences(gpac_path)
    wic = set(pd.read_csv(PROCESSED / "all.tsv", sep="\t", dtype=str, keep_default_na=False, quoting=3)
              .groupby("sent_id").word.apply(" ".join))
    seen, kept = set(), []
    filt = collections.Counter()
    for off, s in pool:
        key = " ".join(s)
        if not keep(s):
            filt["length/script/ending filter"] += 1
        elif key in seen:
            filt["duplicate"] += 1
        elif key in wic:
            filt["also in WIC"] += 1
        else:
            seen.add(key)
            kept.append((off, s))
    rng = random.Random(SEED)
    sample = rng.sample(kept, min(N_SAMPLE, len(kept)))

    rows, unk = [], collections.Counter()
    with open(GPAC_DIR / "gpac_sample_sentences.txt", "w", encoding="utf-8") as f:
        for sid, (off, s) in enumerate(sample, 1):
            f.write(f"{sid}\t{off}\t{' '.join(s)}\n")
            for w, t in zip(s, model.tag(s)):
                u = not model.is_known(w)
                rows.append((sid, w, t, int(u)))
                if u:
                    unk[w] += 1
    df = pd.DataFrame(rows, columns=["sentence_id", "word", "predicted_tag", "unknown"])
    df.to_csv(GPAC_DIR / "gpac_auto_tagged.tsv", sep="\t", index=False, encoding="utf-8", quoting=3)

    unk_df = pd.DataFrame(unk.most_common(), columns=["word", "count"])
    unk_df["unk_symbol"] = unk_df.word.map(model.symbol)
    unk_df.to_csv(RESULTS / "task6_gpac_unknown_words.csv", index=False, encoding="utf-8")

    # Unknown rate, by symbol class, and the same figure for WIC test for comparison
    test = pd.read_csv(PROCESSED / "test.tsv", sep="\t", dtype=str, keep_default_na=False, quoting=3)
    wic_unk = 1 - test.word.map(model.is_known).mean()
    by_class = df[df.unknown == 1].word.map(model.symbol).value_counts()
    tag_dist = pd.concat([df.predicted_tag.value_counts(normalize=True).rename("GPAC predicted"),
                          test.tag.value_counts(normalize=True).rename("WIC test gold")], axis=1).fillna(0)

    with open(RESULTS / "task6_gpac_application.md", "w", encoding="utf-8") as f:
        f.write("# Task 6 - GPAC application (automatic tagging, no gold tags)\n\n")
        f.write(f"* GPAC file size: {size:,} bytes; {N_CHUNKS} blocks of {CHUNK:,} bytes read at seeded "
                f"random offsets (seed {SEED}), first offset {offsets[0]:,}, last {offsets[-1]:,}.\n")
        f.write(f"* candidate sentences after segmentation: {len(pool):,}\n")
        for k, v in filt.items():
            f.write(f"* removed ({k}): {v:,}\n")
        f.write(f"* eligible sentences: {len(kept):,}; sampled: **{len(sample)}** sentences, "
                f"**{len(df):,}** tokens\n\n")
        f.write(f"## Unknown words\n\n* GPAC tokens not in the training vocabulary V: "
                f"**{df.unknown.sum():,} / {len(df):,} = {df.unknown.mean():.2%}**\n")
        f.write(f"* WIC test set, same model: {wic_unk:.2%} -> domain shift adds "
                f"{100 * (df.unknown.mean() - wic_unk):.1f} percentage points\n")
        f.write(f"* distinct unknown word types: {len(unk):,}\n\n")
        f.write("Unknown tokens by <UNK> class:\n\n" + by_class.rename("tokens").to_markdown() + "\n\n")
        f.write("Most frequent unknown words:\n\n" + unk_df.head(25).to_markdown(index=False) + "\n\n")
        f.write("## Predicted tag distribution vs WIC test gold distribution\n\n"
                + (tag_dist * 100).round(2).sort_values("GPAC predicted", ascending=False).to_markdown() + "\n")
    print(f"GPAC: pool={len(pool)} kept={len(kept)} sample={len(sample)} tokens={len(df)} "
          f"unknown={df.unknown.mean():.2%} (WIC test {wic_unk:.2%})")

    # ---- manual evaluation template: N_MANUAL short sentences, drawn separately
    short = [(off, s) for off, s in kept if 5 <= len(s) <= 14 and (off, s) not in sample]
    manual = random.Random(SEED + 1).sample(short, N_MANUAL)
    tmpl = [(sid, i, w, "") for sid, (off, s) in enumerate(manual, 1) for i, w in enumerate(s, 1)]
    out = GPAC_DIR / "gpac_manual_template.tsv"
    pd.DataFrame(tmpl, columns=["sentence_id", "token_id", "word", "gold_tag"]).to_csv(
        out, sep="\t", index=False, encoding="utf-8", quoting=3)
    print("manual-annotation template:", out)


def evaluate():
    gold_file = GPAC_DIR / "gpac_manual_gold.tsv"
    if not gold_file.exists():
        sys.exit(f"{gold_file} not found: copy gpac_manual_template.tsv, fill the gold_tag column.")
    model = HMMTagger.load(MODELS)
    g = pd.read_csv(gold_file, sep="\t", dtype=str, keep_default_na=False, quoting=3)
    if (g.gold_tag.str.strip() == "").any():
        sys.exit("some gold_tag cells are empty")
    bad = set(g.gold_tag) - set(model.tags)
    if bad:
        sys.exit(f"tags not in the WIC tagset: {bad}")
    rows = []
    for sid, grp in g.groupby(g.sentence_id.astype(int)):
        words = grp.word.tolist()
        for w, gt, pt in zip(words, grp.gold_tag, model.tag(words)):
            rows.append((sid, w, gt, pt, int(not model.is_known(w))))
    df = pd.DataFrame(rows, columns=["sentence_id", "word", "gold", "predicted", "unknown"])
    df.to_csv(RESULTS / "task6_gpac_manual_predictions.tsv", sep="\t", index=False, encoding="utf-8", quoting=3)
    kn, uk = df[df.unknown == 0], df[df.unknown == 1]
    summary = pd.DataFrame([{
        "sentences": df.sentence_id.nunique(), "tokens": len(df),
        "accuracy": accuracy(df.gold, df.predicted),
        "acc_known": accuracy(kn.gold, kn.predicted), "acc_unknown": accuracy(uk.gold, uk.predicted),
        "unknown_rate": df.unknown.mean(),
        "macro_F1": macro_f1(list(df.gold), list(df.predicted)),
        "weighted_F1": weighted_f1(list(df.gold), list(df.predicted))}]).round(4)
    summary.to_csv(RESULTS / "task6_gpac_manual_eval.csv", index=False)
    per_tag_report(list(df.gold), list(df.predicted)).to_csv(RESULTS / "task6_gpac_manual_per_tag.csv", index=False)
    print(summary.T.to_string())

    # Improvement experiment (not the submitted model): suffix UNK model on the same sample
    exp_file = RESULTS / "task2_suffix_experiment.json"
    if exp_file.exists():
        settings = json.loads(exp_file.read_text())
        exp = HMMTagger(**settings).fit(read_split("train"))
        pred_e = []
        for _, grp in g.groupby(g.sentence_id.astype(int)):
            pred_e += exp.tag(grp.word.tolist())
        rows = [{"system": name, "accuracy": accuracy(df.gold, p), "correct": int((df.gold == p).sum()),
                 "macro_F1": macro_f1(list(df.gold), list(p))}
                for name, p in (("submitted HMM (UNK classes)", df.predicted),
                                (f"experiment: HMM + {settings['unk_mode']}", pd.Series(pred_e)))]
        pd.DataFrame(rows).round(4).to_csv(RESULTS / "task6_gpac_suffix_experiment.csv", index=False)


# Tags of sentence.docx (the group's adjudicated version) that were corrected
# afterwards to follow WIC's own conventions; sentence.docx was then updated too.
CONVENTION_FIXES = [
    ("2", "8", "መሆኑስ", "VNC", "VN", "VNC is not a WIC tag; WIC tags መሆኑም as VN"),
    ("2", "2", "በተካረረ", "VREL", "VP", "በ-/ለ-/ከ- + relative verb is VP 2,104× in WIC training"),
    ("5", "5", "በሆነ", "VREL", "VP", "በሆነ is VP 25× in WIC training"),
    ("16", "6", "ወደተለያዩ", "VREL", "VP", "ወደ + verb is VP 7 of 11× in WIC training"),
    ("16", "8", "እየተንቀሳቀሱ", "VP", "V", "እየ- verbs are V 372× vs VP 66× in WIC training"),
]
TEAMS = {"A": "team 1: Teyiba Aman, Hikma Oumer, Entisar Elias",
         "B": "team 2: Bethelihem Wonimneh, Tsedenya Bazezew"}


def agreement():
    from sklearn.metrics import cohen_kappa_score

    def read_team(name):
        d = pd.read_excel(GPAC_DIR / f"annotator_{name}.xlsx", sheet_name="POS Annotations", dtype=str)
        return d.fillna("").gold_tag.str.strip()

    tsv = lambda f: pd.read_csv(GPAC_DIR / f, sep="\t", dtype=str, keep_default_na=False, quoting=3)
    G = tsv("gpac_manual_gold.tsv")
    A, B, g = read_team("A"), read_team("B"), G.gold_tag
    ai = tsv("gpac_manual_draft.tsv").gold_tag
    assert len(A) == len(B) == len(G) == len(ai)

    comps = [("Annotator A vs Annotator B (inter-annotator)", A, B), ("Annotator A vs final gold", A, g),
             ("Annotator B vs final gold", B, g), ("AI draft vs final gold", ai, g)]
    stats = "\n".join(f"| {n} | {(x == y).sum()} / {len(G)} | {(x == y).mean():.1%} | "
                      f"{cohen_kappa_score(x, y):.3f} |" for n, x, y in comps)
    d = G[["sentence_id", "token_id", "word"]].assign(A=A, B=B, final=g, ai=ai)
    dis = d[A != B].copy()
    dis["final follows"] = [("A" if f == a else "B" if f == b else "neither")
                            for a, b, f in zip(dis.A, dis.B, dis.final)]
    ovr = d[(A == B) & (A != g)]
    ren = {"sentence_id": "sent", "token_id": "tok", "final": "final gold", "ai": "AI draft"}
    fixes = pd.DataFrame(CONVENTION_FIXES, columns=["sent", "tok", "word", "group (before)",
                                                    "final gold", "reason"])
    text = f"""# GPAC manual annotation: agreement check

Annotator A = {TEAMS['A']} (`data/gpac/annotator_A.xlsx`).
Annotator B = {TEAMS['B']} (`data/gpac/annotator_B.xlsx`).
Each team tagged the {G.sentence_id.nunique()} sentences ({len(G)} tokens) independently with the WIC
tagset. The group then adjudicated all differences (`data/gpac/sentence.docx`), and a final check against
WIC conventions corrected the tags listed below, giving `data/gpac/gpac_manual_gold.tsv`.
Cohen's kappa is computed with scikit-learn.

| comparison | agreeing tokens | % agreement | Cohen's kappa |
|---|---|---|---|
{stats}

Data notes: team 1 left one token untagged (`?` for እ, sentence 1), counted as a disagreement.
Team 2's file has the word ባል where the sentence has ባልና (sentence 5, token 2), a typing slip in
the word column; tags are compared by position.

## Corrections after checking WIC conventions

{fixes.to_markdown(index=False)}

## A-B disagreements and how they were resolved ({len(dis)})

{dis[["sentence_id", "token_id", "word", "A", "B", "final", "final follows"]].rename(columns=ren).to_markdown(index=False)}

## Tags changed in adjudication although A and B agreed ({len(ovr)})

{ovr[["sentence_id", "token_id", "word", "A", "B", "final", "ai"]].rename(columns=ren).to_markdown(index=False)}
"""
    (RESULTS / "task6_gpac_annotation_agreement.md").write_text(text, encoding="utf-8")
    print(text.split("Data notes")[0])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["apply", "evaluate", "agreement"])
    ap.add_argument("--gpac", default=str(DEFAULT_GPAC))
    a = ap.parse_args()
    {"apply": lambda: apply(a.gpac), "evaluate": evaluate, "agreement": agreement}[a.step]()
