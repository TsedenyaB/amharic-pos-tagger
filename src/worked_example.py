"""
Task 3 deliverables:
  (a) worked Viterbi example on a 4-word sentence, every table written to
      results/task3_worked_example.md (+ CSVs), checked against the code;
  (b) the log-space / underflow demonstration;
  (c) tagged output for example sentences, one with unknown words.

The hand trace uses a REDUCED tag set (the few tags that can plausibly emit the
words) so it can be followed with a calculator; the same values come straight
from the trained model. The script then checks that
    reduced-trace result == viterbi() on the reduced matrices
                         == viterbi_loops() (plain Python)
                         == viterbi() on the FULL 31-tag model.
"""
import math
import sys

import numpy as np
import pandas as pd

from config import MODELS, RESULTS
from hmm import HMMTagger
from viterbi import viterbi, viterbi_loops
from preprocess import read_split

SENTENCE = ["ጉባኤው", "ዛሬ", "ተጠናቀቀ", "።"]          # "The conference ended today."
EXAMPLES = [
    "ዋልታ ኢንፎርሜሽን ማእከል እንደዘገበው ጉባኤው ዛሬ ተጠናቀቀ ።",
    "የክልሉ መንግስት ለአርሶ አደሩ ማዳበሪያ አከፋፈለ ።",
    "ስቲቭጆብስና ዙከርበርግ ስለ ኮምፒዩተራይዜሽን ተወያዩ ።",     # deliberately unknown words
]


def md(df, floatfmt=".4f"):
    return df.to_markdown(floatfmt=floatfmt) + "\n\n"


def worked_example(m, out):
    obs = m.observations(SENTENCE)
    # Reduced tag set: every tag that emitted one of the words in training
    cand = sorted({int(t) for o in obs for t in np.nonzero(m.c_emit[:, o])[0]})
    tags = [m.tags[t] for t in cand]
    pi, A, B = m.pi[cand], m.A[np.ix_(cand, cand)], m.B[cand][:, obs]   # B: tags x positions

    out.write("# Task 3 - Worked Viterbi example\n\n")
    out.write(f"Sentence: **{' '.join(SENTENCE)}** (\"The conference ended today.\")\n\n")
    out.write(f"Model: alpha = {m.alpha}, k = {m.k}, unk_mode = {m.unk_mode}. "
              f"Reduced tag set for the hand trace (every tag seen with one of the words in training, "
              f"C(t,w) > 0): {', '.join(tags)}.\n\n")
    out.write("All numbers are natural logs. Probabilities come from the trained model "
              "(not renormalised over the reduced set).\n\n")

    out.write("## 1. Parameters used\n\n### pi (initial)\n\n")
    out.write(md(pd.DataFrame({"pi": pi, "log pi": np.log(pi)}, index=tags), ".6g"))
    out.write("### A (transition, row = previous tag t', column = next tag t)\n\n")
    out.write(md(pd.DataFrame(A, index=tags, columns=tags), ".6g"))
    out.write("### log A\n\n" + md(pd.DataFrame(np.log(A), index=tags, columns=tags), ".3f"))
    out.write("### B (emission P(word | tag))\n\n")
    out.write(md(pd.DataFrame(B, index=tags, columns=SENTENCE), ".6g"))
    out.write("### log B\n\n" + md(pd.DataFrame(np.log(B), index=tags, columns=SENTENCE), ".3f"))

    # ---- hand trace (explicit loops, every candidate written out) -------
    n, T = len(SENTENCE), len(tags)
    V = np.full((n, T), -np.inf)
    bp = np.full((n, T), -1)
    out.write("## 2. Initialisation  V1(t) = log pi(t) + log B(t, w1)\n\n")
    rows = []
    for t in range(T):
        V[0, t] = math.log(pi[t]) + math.log(B[t, 0])
        rows.append((tags[t], math.log(pi[t]), math.log(B[t, 0]), V[0, t]))
    out.write(md(pd.DataFrame(rows, columns=["t", "log pi(t)", f"log B(t,{SENTENCE[0]})", "V1(t)"]).set_index("t"), ".3f"))

    for i in range(1, n):
        out.write(f"## 3.{i} Recursion, position {i + 1} (word {SENTENCE[i]})\n\n")
        out.write("Each cell: V_{i-1}(t') + log A(t' -> t). The max of each column (bold) "
                  "is added to log B(t, w_i).\n\n")
        cells = np.zeros((T, T))
        for t in range(T):
            for tp in range(T):
                cells[tp, t] = V[i - 1, tp] + math.log(A[tp, t])
            bp[i, t] = int(np.argmax(cells[:, t]))
            V[i, t] = cells[bp[i, t], t] + math.log(B[t, i])
        tab = pd.DataFrame([[(f"**{cells[tp, t]:.3f}**" if tp == bp[i, t] else f"{cells[tp, t]:.3f}")
                             for t in range(T)] for tp in range(T)],
                           index=[f"from {x}" for x in tags], columns=[f"to {x}" for x in tags])
        out.write(tab.to_markdown() + "\n\n")
        res = pd.DataFrame({"best t' (backpointer)": [tags[b] for b in bp[i]],
                            "max": [cells[bp[i, t], t] for t in range(T)],
                            f"log B(t,{SENTENCE[i]})": np.log(B[:, i]),
                            f"V{i + 1}(t)": V[i]}, index=tags)
        out.write(md(res, ".3f"))

    out.write("## 4. Full V matrix (rows = tags, columns = positions)\n\n")
    Vdf = pd.DataFrame(V.T, index=tags, columns=[f"{j + 1}:{w}" for j, w in enumerate(SENTENCE)])
    out.write(md(Vdf, ".3f"))
    out.write("## 5. Backpointer matrix\n\n")
    bpdf = pd.DataFrame([["-" if b < 0 else tags[b] for b in bp[:, t]] for t in range(T)],
                        index=tags, columns=Vdf.columns)
    out.write(bpdf.to_markdown() + "\n\n")
    Vdf.to_csv(RESULTS / "task3_worked_V.csv")
    bpdf.to_csv(RESULTS / "task3_worked_backpointers.csv")

    last = int(np.argmax(V[n - 1]))
    out.write(f"## 6. Termination\n\nt*_{n} = argmax_t V{n}(t) = **{tags[last]}** "
              f"(score {V[n - 1, last]:.3f}).\n\n## 7. Backtracking\n\n")
    path = [last]
    for i in range(n - 1, 0, -1):
        prev = int(bp[i, path[-1]])
        out.write(f"* t*_{i} = bp_{i + 1}({tags[path[-1]]}) = **{tags[prev]}**\n")
        path.append(prev)
    path.reverse()
    hand = [tags[t] for t in path]
    out.write("\n## 8. Output\n\n| word | tag |\n|---|---|\n" +
              "".join(f"| {w} | {t} |\n" for w, t in zip(SENTENCE, hand)) + "\n")

    # ---- checks: code must match the hand trace --------------------------
    p_np, s_np = viterbi(list(range(n)), np.log(pi), np.log(A), np.log(B))
    p_loop, s_loop = viterbi_loops(list(range(n)), pi, A, B)
    full = m.tag(SENTENCE)
    out.write("## 9. Code check\n\n| implementation | tags | score |\n|---|---|---|\n")
    out.write(f"| hand trace (above) | {' '.join(hand)} | {V[n - 1, last]:.6f} |\n")
    out.write(f"| `viterbi()` NumPy, reduced tags | {' '.join(tags[t] for t in p_np)} | {s_np:.6f} |\n")
    out.write(f"| `viterbi_loops()` plain Python, reduced tags | {' '.join(tags[t] for t in p_loop)} | {s_loop:.6f} |\n")
    _, s_full = m.decode(SENTENCE)
    out.write(f"| `viterbi()` full model, all {len(m.tags)} tags | {' '.join(full)} | {s_full:.6f} |\n\n")
    assert [tags[t] for t in p_np] == hand == [tags[t] for t in p_loop]
    assert abs(s_np - V[n - 1, last]) < 1e-9 and abs(s_loop - s_np) < 1e-9
    assert full == hand, "full model disagrees with reduced trace"
    out.write("All four agree (asserted in `worked_example.py`).\n\n")
    print("worked example:", list(zip(SENTENCE, hand)))


def _raw_vs_log(m, words):
    obs = m.observations(words)
    path, log_score = viterbi(obs, m.log_pi, m.log_A, m.log_B)
    prod = float(m.pi[path[0]] * m.B[path[0], obs[0]])
    first_zero = None
    for i in range(1, len(obs)):
        prod *= float(m.A[path[i - 1], path[i]] * m.B[path[i], obs[i]])
        if prod == 0.0 and first_zero is None:
            first_zero = i + 1
    return prod, log_score, first_zero


def underflow_demo(m, out):
    out.write("# Underflow demonstration (why log space)\n\n")
    out.write("The probability of the best path, P(W, T*) = pi(t1) B(t1,w1) prod A(t_{i-1},t_i) B(t_i,w_i), "
              "multiplied out in float64, versus the log score returned by `viterbi()`.\n\n")
    out.write("| input | tokens | raw float64 product | log score | = 10^x |\n|---|---|---|---|---|\n")
    test = read_split("test")
    longest = [w for w, _ in max(test, key=len)]
    # A whole test article read as one long observation sequence (no sentence breaks)
    df = pd.read_csv(RESULTS.parent / "data" / "processed" / "test.tsv", sep="\t", dtype=str,
                     keep_default_na=False, quoting=3)
    doc = df[df.doc_id == df.doc_id.iloc[0]].word.tolist()
    for name, words in (("longest WIC test sentence", longest),
                        (f"whole test article {df.doc_id.iloc[0]} as one sequence", doc)):
        prod, log_score, first_zero = _raw_vs_log(m, words)
        note = f" (0.0 from token {first_zero})" if first_zero else ""
        out.write(f"| {name} | {len(words)} | **{prod!r}**{note} | {log_score:.3f} | "
                  f"{log_score / math.log(10):.1f} |\n")
        print(f"underflow demo [{name}]: n={len(words)} raw={prod!r} log={log_score:.3f} "
              f"(10^{log_score / math.log(10):.1f}) zero from token {first_zero}")
    out.write("\nfloat64 cannot represent anything below about 4.9e-324 (10^-323.3): the long sequence's "
              "product is exactly 0.0, so every path would tie at 0 and the argmax would be meaningless. "
              "The sum of logs stays an ordinary number.\n\n")


def examples(m, out):
    out.write("# Tagged example sentences\n\n`*` marks a word mapped to an <UNK> symbol.\n\n")
    from amharic_text import tokenise
    for s in EXAMPLES:
        toks = tokenise(s)
        tags = m.tag(toks)
        out.write(f"**{s}**\n\n| word | tag | symbol |\n|---|---|---|\n")
        for w, t in zip(toks, tags):
            sym = m.symbol(w)
            out.write(f"| {w}{' *' if sym != m.norm(w) else ''} | {t} | {sym} |\n")
        out.write("\n")
        print(" ".join(f"{w}/{t}" for w, t in zip(toks, tags)))


def main():
    m = HMMTagger.load(MODELS)
    with open(RESULTS / "task3_worked_example.md", "w", encoding="utf-8") as out:
        worked_example(m, out)
        underflow_demo(m, out)
        examples(m, out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
