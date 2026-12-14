"""
Task 2 - supervised first-order HMM: Maximum-Likelihood counts + add-alpha smoothing.

    pi(t)      = (C(sentences starting with t) + a) / (C(sentences) + a|T|)
    A(t' -> t) = (C(t', t) + a)                     / (C(t', .) + a|T|)
    B(t, w)    = (C(t, w)  + a)                     / (C(t) + a(|V| + |U|))

V = training words with frequency > k, U = the <UNK> symbol(s).
With one <UNK> symbol |U| = 1, i.e. exactly the |V|+1 of the specification.
All counts come from the TRAINING sentences only. Transitions are counted
inside each sentence, so no transition crosses a sentence boundary.

Unknown words (unk_mode):
  "single"         one <UNK> column of B
  "classes"        hand-written <UNK-...> classes (amharic_text.unk_class)
  "suffix"         TnT-style suffix model (Brants 2000): P(t | last i characters)
                   from rare training words (freq <= RARE_MAX), combined over
                   i = 1..SUFFIX_LEN by successive interpolation with weight
                   theta = std. dev. of the tag prior. Emission of an unknown
                   word: P(w | t) proportional to P(t | suffix) / P(t).
  "suffix_classes" as "suffix", but gated by the <UNK-...> class: the chain
                   starts from P(t | unk_class(w)) instead of P(t), and the
                   suffix tables are kept separately per class, so e.g. -ው
                   after the genitive prefix የ- and -ው on a bare stem get
                   different tag distributions. Amharic prepositions and
                   genitives are prefixes, which a suffix-only model cannot see.
"""
import collections
import json
from pathlib import Path

import numpy as np

from amharic_text import normalise, unk_class, UNK, UNK_CLASSES

SUFFIX_MODES = ("suffix", "suffix_classes")
SUFFIX_LEN = 5        # longest suffix used (Ethiopic characters = syllables)
RARE_MAX = 10         # words with training frequency <= RARE_MAX feed the suffix model


class HMMTagger:
    def __init__(self, alpha=0.1, k=1, unk_mode="single", homophones=False):
        self.alpha, self.k = alpha, k
        self.unk_mode, self.homophones = unk_mode, homophones

    # ------------------------------------------------------------------ words
    def norm(self, word):
        return normalise(word, self.homophones)

    def unk_symbol(self, word):
        return unk_class(word) if self.unk_mode == "classes" else UNK

    @property
    def uses_suffix(self):
        return self.unk_mode in SUFFIX_MODES

    def symbol(self, word):
        """Observation symbol for a word: itself if in V, else its <UNK> symbol."""
        w = self.norm(word)
        return w if w in self.vocab else self.unk_symbol(w)

    def is_known(self, word):
        return self.norm(word) in self.vocab

    # ------------------------------------------------------------- training
    def fit(self, sentences):
        a = self.alpha
        word_freq = collections.Counter(self.norm(w) for s in sentences for w, _ in s)
        # V: words seen more than k times; rarer words are replaced by <UNK>
        self.vocab = {w for w, c in word_freq.items() if c > self.k}
        self.unk_symbols = list(UNK_CLASSES) if self.unk_mode == "classes" else [UNK]

        self.tags = sorted({t for s in sentences for _, t in s})
        self.tag_index = {t: i for i, t in enumerate(self.tags)}
        self.symbols = sorted(self.vocab) + self.unk_symbols
        self.sym_index = {w: i for i, w in enumerate(self.symbols)}
        T, S = len(self.tags), len(self.symbols)

        # ----- raw counts --------------------------------------------------
        self.c_start = np.zeros(T)                  # C(sentences starting with t)
        self.c_trans = np.zeros((T, T))             # C(t', t)
        self.c_emit = np.zeros((T, S))              # C(t, w)
        for sent in sentences:
            tag_ids = [self.tag_index[t] for _, t in sent]
            self.c_start[tag_ids[0]] += 1
            for prev, cur in zip(tag_ids[:-1], tag_ids[1:]):   # within sentence only
                self.c_trans[prev, cur] += 1
            for (w, _), t in zip(sent, tag_ids):
                wn = self.norm(w)
                sym = wn if wn in self.vocab else self.unk_symbol(wn)
                self.c_emit[t, self.sym_index[sym]] += 1
        self.n_sentences = len(sentences)
        self.c_tag = self.c_emit.sum(axis=1)        # C(t)

        # ----- smoothed probabilities (add-alpha) --------------------------
        self.pi = (self.c_start + a) / (self.n_sentences + a * T)
        self.A = (self.c_trans + a) / (self.c_trans.sum(axis=1, keepdims=True) + a * T)
        self.B = (self.c_emit + a) / (self.c_tag[:, None] + a * S)   # S = |V| + |U|
        if self.uses_suffix:
            self._fit_suffix(sentences, word_freq)
        self._logs()
        return self

    # ------------------------------------------------- suffix unknown-word model
    def _fit_suffix(self, sentences, word_freq):
        T = len(self.tags)
        suf, cls = {}, {}
        rare_tags = np.zeros(T)
        for sent in sentences:
            for w, t in sent:
                wn = self.norm(w)
                if word_freq[wn] > RARE_MAX:
                    continue
                ti = self.tag_index[t]
                rare_tags[ti] += 1
                gate = self._gate(wn)
                for i in range(1, min(SUFFIX_LEN, len(wn)) + 1):
                    suf.setdefault(gate + wn[-i:], np.zeros(T))[ti] += 1
                cls.setdefault(unk_class(wn), np.zeros(T))[ti] += 1
        self.suffix_keys = sorted(suf)
        self.c_suffix = np.array([suf[k] for k in self.suffix_keys]).reshape(-1, T)
        self.class_keys = sorted(cls)
        self.c_class = np.array([cls[k] for k in self.class_keys]).reshape(-1, T)
        self.c_rare = rare_tags
        self._suffix_derived()

    def _gate(self, wn):
        """Key prefix for the suffix tables: the word's class in suffix_classes mode."""
        return unk_class(wn) + "|" if self.unk_mode == "suffix_classes" else ""

    def _suffix_derived(self):
        T = len(self.tags)
        self.suffix_index = {k: i for i, k in enumerate(self.suffix_keys)}
        self.class_index = {k: i for i, k in enumerate(self.class_keys)}
        # add-alpha prior over rare-word tags, so no tag is ever impossible
        self.p_rare = (self.c_rare + self.alpha) / (self.c_rare.sum() + self.alpha * T)
        p_tag = self.c_tag / self.c_tag.sum()
        self.theta = float(np.std(p_tag, ddof=1))
        self.log_p_tag = np.log(np.maximum(p_tag, 1e-12))
        self._unk_cache = {}

    def _unk_log_emission(self, wn):
        """log P(w | t) up to a constant (the same for every tag) for an unknown word."""
        if wn in self._unk_cache:
            return self._unk_cache[wn]
        th = self.theta
        p = self.p_rare
        if self.unk_mode == "suffix_classes":
            j = self.class_index.get(unk_class(wn))
            if j is not None:
                c = self.c_class[j]
                p = (c / c.sum() + th * p) / (1 + th)
        gate = self._gate(wn)
        for i in range(1, min(SUFFIX_LEN, len(wn)) + 1):
            j = self.suffix_index.get(gate + wn[-i:])
            if j is None:
                break
            c = self.c_suffix[j]
            p = (c / c.sum() + th * p) / (1 + th)
        out = np.log(p) - self.log_p_tag
        self._unk_cache[wn] = out
        return out

    def _logs(self):
        self.log_pi, self.log_A, self.log_B = np.log(self.pi), np.log(self.A), np.log(self.B)

    # ----------------------------------------------------------- decoding
    def observations(self, words):
        return [self.sym_index[self.symbol(w)] for w in words]

    def log_emissions(self, words):
        """(T, n) matrix of log emission scores, one column per word."""
        cols = []
        for w in words:
            wn = self.norm(w)
            if self.uses_suffix and wn not in self.vocab:
                cols.append(self._unk_log_emission(wn))
            else:
                cols.append(self.log_B[:, self.sym_index[self.symbol(w)]])
        return np.column_stack(cols)

    def decode(self, words):
        """(tag-index path, log score) for a list of words."""
        from viterbi import viterbi
        return viterbi(list(range(len(words))), self.log_pi, self.log_A, self.log_emissions(words))

    def tag(self, words):
        if not words:
            return []
        path, _ = self.decode(words)
        return [self.tags[i] for i in path]

    # ------------------------------------------------------------- save/load
    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        arrays = dict(pi=self.pi, A=self.A, B=self.B,
                      c_start=self.c_start, c_trans=self.c_trans, c_emit=self.c_emit)
        meta = dict(alpha=self.alpha, k=self.k, unk_mode=self.unk_mode,
                    homophones=self.homophones, tags=self.tags, symbols=self.symbols,
                    unk_symbols=self.unk_symbols, n_sentences=self.n_sentences)
        if self.uses_suffix:
            arrays.update(c_suffix=self.c_suffix, c_class=self.c_class, c_rare=self.c_rare)
            meta.update(suffix_keys=self.suffix_keys, class_keys=self.class_keys,
                        suffix_len=SUFFIX_LEN, rare_max=RARE_MAX)
        np.savez_compressed(folder / "hmm_params.npz", **arrays)
        (folder / "hmm_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        (folder / "vocabulary.txt").write_text("\n".join(sorted(self.vocab)), encoding="utf-8")

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        meta = json.loads((folder / "hmm_meta.json").read_text(encoding="utf-8"))
        m = cls(meta["alpha"], meta["k"], meta["unk_mode"], meta["homophones"])
        z = np.load(folder / "hmm_params.npz")
        m.pi, m.A, m.B = z["pi"], z["A"], z["B"]
        m.c_start, m.c_trans, m.c_emit = z["c_start"], z["c_trans"], z["c_emit"]
        m.tags, m.symbols, m.unk_symbols = meta["tags"], meta["symbols"], meta["unk_symbols"]
        m.n_sentences = meta["n_sentences"]
        m.tag_index = {t: i for i, t in enumerate(m.tags)}
        m.sym_index = {w: i for i, w in enumerate(m.symbols)}
        m.vocab = set(m.symbols) - set(m.unk_symbols)
        m.c_tag = m.c_emit.sum(axis=1)
        if m.uses_suffix:
            m.c_suffix, m.c_class, m.c_rare = z["c_suffix"], z["c_class"], z["c_rare"]
            m.suffix_keys, m.class_keys = meta["suffix_keys"], meta["class_keys"]
            m._suffix_derived()
        m._logs()
        return m
