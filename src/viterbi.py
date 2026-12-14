"""
Task 3 - Viterbi decoding in log space, written from scratch (NumPy arrays only).

    1. Initialisation   V_1(t) = log pi(t) + log B(t, w_1)
    2. Recursion        V_i(t) = max_t' [V_{i-1}(t') + log A(t' -> t)] + log B(t, w_i)
                        bp_i(t) = argmax_t' [ ... ]
    3. Termination      t*_n = argmax_t V_n(t)
    4. Backtracking     t*_{i-1} = bp_i(t*_i),  i = n ... 2

Time O(n |T|^2), memory O(n |T|) (the V and bp matrices are n x |T|).
"""
import numpy as np


def viterbi(obs, log_pi, log_A, log_B, return_trace=False):
    """Most probable tag-index sequence for observation indices `obs`.

    obs     : list of n observation (symbol) indices
    log_pi  : (T,)   log initial probabilities
    log_A   : (T, T) log transition probabilities, row = previous tag
    log_B   : (T, S) log emission probabilities
    returns : (path, best_log_score) or (path, score, V, bp) if return_trace
    """
    n, T = len(obs), log_pi.shape[0]
    V = np.full((n, T), -np.inf)          # V[i, t]  best log score of a path ending in t at i
    bp = np.zeros((n, T), dtype=int)      # bp[i, t] best previous tag for (i, t)

    # 1. Initialisation ---------------------------------------------------
    V[0] = log_pi + log_B[:, obs[0]]
    bp[0] = -1                             # no predecessor at position 1

    # 2. Recursion --------------------------------------------------------
    for i in range(1, n):
        # scores[t', t] = V_{i-1}(t') + log A(t' -> t)
        scores = V[i - 1][:, None] + log_A
        bp[i] = np.argmax(scores, axis=0)                  # best t' for every t
        V[i] = scores[bp[i], np.arange(T)] + log_B[:, obs[i]]

    # 3. Termination ------------------------------------------------------
    last = int(np.argmax(V[n - 1]))
    best_score = float(V[n - 1, last])

    # 4. Backtracking -----------------------------------------------------
    path = [last]
    for i in range(n - 1, 0, -1):
        path.append(int(bp[i, path[-1]]))
    path.reverse()

    if return_trace:
        return path, best_score, V, bp
    return path, best_score


def viterbi_loops(obs, pi, A, B):
    """Plain-Python reference implementation (scalar loops, math.log) used only
    to verify the NumPy version and to reproduce the hand trace exactly."""
    import math
    n, T = len(obs), len(pi)
    V = [[-math.inf] * T for _ in range(n)]
    bp = [[-1] * T for _ in range(n)]
    for t in range(T):
        V[0][t] = math.log(pi[t]) + math.log(B[t][obs[0]])
    for i in range(1, n):
        for t in range(T):
            best, arg = -math.inf, -1
            for tp in range(T):
                s = V[i - 1][tp] + math.log(A[tp][t])
                if s > best:
                    best, arg = s, tp
            V[i][t] = best + math.log(B[t][obs[i]])
            bp[i][t] = arg
    last = max(range(T), key=lambda t: V[n - 1][t])
    path = [last]
    for i in range(n - 1, 0, -1):
        path.append(bp[i][path[-1]])
    return path[::-1], V[n - 1][last]
