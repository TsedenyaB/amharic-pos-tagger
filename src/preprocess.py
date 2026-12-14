"""
Task 1 - WIC corpus preprocessing.

Reads data/raw/wic.vert.gz (vertical format) and writes sentence-level files:

    data/processed/{train,val,test,all}.tsv   columns: sent_id doc_id word tag

plus results/task1_*.csv/.md with corpus statistics and the preprocessing log.

WIC format (found by inspecting the file, see REPORT.md ch. 3):
  * <doc id="...">            article start (1,065 of them; there is no </doc>)
  * <title> ... </title>       headline tokens, one per line
  * <dateline ... />           place/date metadata, no tokens
  * token line                 word <TAB> POS-tag <TAB> Latin transliteration
  * no sentence markup         sentences end at the token "።" (or ?, !)
"""
import gzip
import collections
import random
import sys

import pandas as pd

from config import RAW_WIC, PROCESSED, RESULTS, SEED, SPLIT
from amharic_text import normalise, is_sentence_end

csv_kw = dict(index=False, encoding="utf-8")


def parse_wic(path=RAW_WIC):
    """Return (docs, log). docs = list of (doc_id, [sentence]), sentence = [(w, t)]."""
    log = collections.Counter()
    raw = gzip.open(path, "rb").read()
    docs, cur_doc, cur_sent = [], None, []

    def close_sentence():
        nonlocal cur_sent
        if cur_sent:
            cur_doc[1].append(cur_sent)
        cur_sent = []

    for line_no, braw in enumerate(raw.split(b"\n"), 1):
        # 8 lines contain stray Windows-1252 bytes (only in the transliteration
        # column, which we do not use) -> decode with replacement.
        try:
            line = braw.decode("utf-8")
        except UnicodeDecodeError:
            line = braw.decode("utf-8", "replace")
            log["lines with invalid UTF-8 bytes (decoded with replacement; only translit column affected)"] += 1
        if not line.strip():
            continue

        if line.startswith("<"):                       # structural markup
            if line.startswith("<doc"):
                if cur_doc is not None:
                    close_sentence()
                doc_id = line.split('"')[1]
                cur_doc = (doc_id, [])
                docs.append(cur_doc)
            elif line.startswith("</title"):
                if cur_sent:                           # a headline is its own sentence
                    log["BOUNDARY: sentence closed at </title> (headline without ።)"] += 1
                close_sentence()
            continue

        parts = line.split("\t")
        if len(parts) == 2:
            if parts[0].strip() == "።":                # '።\t::' - tag column missing
                parts = ["።", "PUNC", "::"]
                log["FIX: token '።' with missing tag -> PUNC"] += 1
            else:                                      # '1\t1', '75\t75', '1 298\t1 298'
                log["DROP: 2-column lines with page numbers at article end (no tag)"] += 1
                continue
        if len(parts) != 3:
            log[f"DROP: lines with {len(parts)} columns"] += 1
            continue

        word_raw, tag, _translit = parts
        tag = tag.strip()
        word = normalise(word_raw)
        if word != word_raw.strip():
            if any("\u0080" <= c <= "\u009f" for c in word_raw):
                log["NORMALISE: stray C1 control characters removed / mapped to quotes"] += 1
            else:
                log["NORMALISE: whitespace / ፡፡ -> ። / NFC changes in token"] += 1
        if not word:
            log["DROP: empty token (word column empty)"] += 1
            continue
        if not tag:
            log["DROP: empty tag"] += 1
            continue
        if " " in word:
            log["KEEP: multi-word tokens (contain a space, one WIC tag)"] += 1

        cur_sent.append((word, tag))
        if is_sentence_end(word):
            close_sentence()

    close_sentence()
    return docs, log


def split_docs(docs, seed=SEED, shares=SPLIT):
    ids = [d for d, _ in docs]
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_tr, n_va = round(shares[0] * n), round(shares[1] * n)
    return {"train": set(ids[:n_tr]), "val": set(ids[n_tr:n_tr + n_va]), "test": set(ids[n_tr + n_va:])}


def to_frame(docs):
    rows, sid = [], 0
    for doc_id, sents in docs:
        for s in sents:
            sid += 1
            rows += [(sid, doc_id, w, t) for w, t in s]
    return pd.DataFrame(rows, columns=["sent_id", "doc_id", "word", "tag"])


def read_split(name):
    """Load a processed subset as a list of sentences [(word, tag), ...]."""
    df = pd.read_csv(PROCESSED / f"{name}.tsv", sep="\t", dtype=str, keep_default_na=False,
                     quoting=3)
    return [list(zip(g.word, g.tag)) for _, g in df.groupby(df.sent_id.astype(int), sort=True)]


def main():
    docs, log = parse_wic()
    full = to_frame(docs)
    full.to_csv(PROCESSED / "all.tsv", sep="\t", quoting=3, **csv_kw)

    split = split_docs(docs)
    stats = []
    for name in ("train", "val", "test"):
        sub = full[full.doc_id.isin(split[name])]
        sub.to_csv(PROCESSED / f"{name}.tsv", sep="\t", quoting=3, **csv_kw)
    for name, sub in [("train", full[full.doc_id.isin(split["train"])]),
                      ("val", full[full.doc_id.isin(split["val"])]),
                      ("test", full[full.doc_id.isin(split["test"])]),
                      ("overall", full)]:
        stats.append({"subset": name, "articles": sub.doc_id.nunique(),
                      "sentences": sub.sent_id.nunique(), "tokens": len(sub),
                      "word_types": sub.word.nunique(), "tags": sub.tag.nunique()})
    stats = pd.DataFrame(stats)
    stats.to_csv(RESULTS / "task1_corpus_summary.csv", **csv_kw)

    inv = full.tag.value_counts().rename_axis("tag").reset_index(name="count")
    inv["share_%"] = (100 * inv["count"] / inv["count"].sum()).round(2)
    inv.to_csv(RESULTS / "task1_tag_inventory.csv", **csv_kw)

    # Leakage check: no article in two subsets
    assert not (split["train"] & split["val"] or split["train"] & split["test"] or split["val"] & split["test"])

    sent_len = full.groupby("sent_id").size()
    punc = full[full.tag == "PUNC"].word.value_counts().head(10)
    with open(RESULTS / "task1_preprocessing_log.md", "w", encoding="utf-8") as f:
        f.write("# Task 1 - preprocessing decisions and counts\n\n")
        f.write(f"Random seed for the article split: **{SEED}** (Python `random.Random(seed).shuffle`)\n\n")
        f.write("| Decision | Count |\n|---|---|\n")
        for k, v in sorted(log.items()):
            if v:
                f.write(f"| {k} | {v} |\n")
        f.write("| Sentence boundary = token that is/ends with ። ? ! ፧, plus end of headline and article | "
                f"{full.sent_id.nunique()} sentences |\n")
        f.write(f"| PUNC tokens kept with their WIC tag (they mark boundaries) | {(full.tag=='PUNC').sum()} |\n")
        f.write(f"| Tagset kept unchanged (no merges) | {full.tag.nunique()} tags |\n\n")
        f.write(f"Sentence length: mean {sent_len.mean():.1f}, median {sent_len.median():.0f}, "
                f"max {sent_len.max()} tokens.\n\n")
        f.write("Most frequent PUNC tokens: " + ", ".join(f"`{w}` ({c})" for w, c in punc.items()) + "\n\n")
        f.write("## Corpus summary\n\n" + stats.to_markdown(index=False) + "\n\n")
        f.write("## Tag inventory\n\n" + inv.to_markdown(index=False) + "\n")
    print(stats.to_string(index=False))
    print("\n".join(f"  {k}: {v}" for k, v in sorted(log.items()) if v))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
