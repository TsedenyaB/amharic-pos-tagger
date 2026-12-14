"""Evaluation helpers (scikit-learn is used for metrics only) and the baseline."""
import collections

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, f1_score


class MostFrequentTagBaseline:
    """Known word -> its most frequent training tag; unknown -> most frequent tag overall."""

    def __init__(self, norm):
        self.norm = norm

    def fit(self, sentences):
        per_word = collections.defaultdict(collections.Counter)
        all_tags = collections.Counter()
        for s in sentences:
            for w, t in s:
                per_word[self.norm(w)][t] += 1
                all_tags[t] += 1
        self.lex = {w: c.most_common(1)[0][0] for w, c in per_word.items()}
        self.default = all_tags.most_common(1)[0][0]
        return self

    def tag(self, words):
        return [self.lex.get(self.norm(w), self.default) for w in words]


def predict(tagger, sentences):
    gold, pred, words = [], [], []
    for s in sentences:
        ws = [w for w, _ in s]
        words += ws
        gold += [t for _, t in s]
        pred += tagger.tag(ws)
    return words, gold, pred


def accuracy(gold, pred):
    gold, pred = np.asarray(gold), np.asarray(pred)
    return float((gold == pred).mean()) if len(gold) else float("nan")


def macro_f1(gold, pred):
    labels = sorted(set(gold))
    return float(f1_score(gold, pred, labels=labels, average="macro", zero_division=0))


def weighted_f1(gold, pred):
    labels = sorted(set(gold))
    return float(f1_score(gold, pred, labels=labels, average="weighted", zero_division=0))


def per_tag_report(gold, pred):
    labels = sorted(set(gold) | set(pred))
    p, r, f, s = precision_recall_fscore_support(gold, pred, labels=labels, zero_division=0)
    return pd.DataFrame({"tag": labels, "precision": p.round(4), "recall": r.round(4),
                         "f1": f.round(4), "support": s}).sort_values("support", ascending=False)
