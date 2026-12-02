"""Generalised Nested Rollout Policy Adaptation (GNRPA) for fixed-anatomy hairpin design.

Adapted from the author's Montparnasse implementation (itself after Cazenave's NRPA / GNRPA): a rollout walks along a target
dot-bracket; unpaired positions pick one of A/C/G/U, opening positions pick one of 6 base pairs (closing positions are set by their
opener). The policy pi holds learned weights, the prior beta is fixed, actions are drawn from softmax(pi + beta), and ADAPT moves
pi toward the best sequence found at that level. Changes: lower-is-better score is any callable, a hard budget of evaluations is
enforced (so methods can be compared at equal cost), every evaluated sequence is logged.
"""
from __future__ import annotations

import math
import random

NUCS = ["A", "C", "G", "U"]
PAIRS = ["GC", "CG", "AU", "UA", "GU", "UG"]


class BudgetExceeded(Exception):
    pass


class BudgetedEvaluator:
    """score_fn(seq) -> float, HIGHER is better; the search minimises, so the sign is flipped here."""

    def __init__(self, score_fn, budget):
        self.fn, self.budget, self.n, self.log = score_fn, budget, 0, []

    def score(self, seq):
        if self.n >= self.budget:
            raise BudgetExceeded
        self.n += 1
        v = float(self.fn(seq)); self.log.append((self.n, seq, v))
        return -v


def match_brackets(db):
    stack, partner = [], [-1] * len(db)
    for i, c in enumerate(db):
        if c == "(": stack.append(i)
        elif c == ")": j = stack.pop(); partner[i], partner[j] = j, i
    return partner


class GNRPA:
    def __init__(self, target_db, evaluator, seed=0, prior=None):
        """prior: optional dict position -> {nucleotide or pair: bias}"""
        self.db, self.N, self.partner, self.ev = target_db, len(target_db), match_brackets(target_db), evaluator
        self.rng = random.Random(seed)
        self.actions, self.beta = [None] * self.N, [None] * self.N
        for i, c in enumerate(target_db):
            if c == ".":
                self.actions[i] = NUCS
            elif c == "(":
                self.actions[i] = PAIRS
            if self.actions[i]:
                self.beta[i] = [float((prior or {}).get(i, {}).get(a, 0.0)) for a in self.actions[i]]
        self.best_seq, self.best_score = None, None

    def _new_policy(self):
        return [([0.0] * len(self.actions[i]) if self.actions[i] else None) for i in range(self.N)]

    def _probs(self, pi, i):
        z = [pi[i][k] + self.beta[i][k] for k in range(len(self.actions[i]))]
        m = max(z); ez = [math.exp(v - m) for v in z]; s = sum(ez)
        return [e / s for e in ez]

    def _sample(self, probs):
        r, c = self.rng.random(), 0.0
        for k, p in enumerate(probs):
            c += p
            if r <= c: return k
        return len(probs) - 1

    def rollout(self, pi):
        x = [None] * self.N
        for i in range(self.N):
            if x[i] is not None or self.actions[i] is None:
                continue
            a = self.actions[i][self._sample(self._probs(pi, i))]
            if self.db[i] == ".":
                x[i] = a
            else:
                x[i], x[self.partner[i]] = a[0], a[1]
        seq = "".join(x)
        return seq, self.ev.score(seq)

    def _action_index(self, i, seq):
        return NUCS.index(seq[i]) if self.db[i] == "." else PAIRS.index(seq[i] + seq[self.partner[i]])

    def adapt(self, pi, seq, alpha):
        pi2 = [row[:] if row else None for row in pi]
        for i in range(self.N):
            if self.actions[i] is None:
                continue
            pi2[i][self._action_index(i, seq)] += alpha
            p = self._probs(pi, i)
            for k in range(len(self.actions[i])):
                pi2[i][k] -= alpha * p[k]
        return pi2

    def search(self, level, pi, max_iter, late_stop):
        if level == 0:
            return self.rollout(pi)
        best_seq, best_score, no_improve, it = None, None, 0, 0
        while True:
            seq, score = self.search(level - 1, pi, max_iter, late_stop)
            if best_score is None or score < best_score:
                best_seq, best_score, no_improve = seq, score, 0
            else:
                no_improve += 1
            if self.best_score is None or best_score < self.best_score:
                self.best_score, self.best_seq = best_score, best_seq
            it += 1
            if level == 1:
                if no_improve >= late_stop: break
                pi = self.adapt(pi, best_seq, 0.1)
            else:
                if it >= max_iter: break
                pi = self.adapt(pi, best_seq, 1.0)
        return best_seq, best_score

    def run(self, level=2, max_iter=10, late_stop=60):
        try:
            self.search(level, self._new_policy(), max_iter, late_stop)
        except BudgetExceeded:
            pass
        return self.best_seq, -self.best_score if self.best_score is not None else None


def random_search(target_db, evaluator, seed=0):
    """best-of-N uniform sampling of the same action space, same budget (the control for the search)."""
    g = GNRPA(target_db, evaluator, seed); pi = g._new_policy(); best = (None, None)
    try:
        while True:
            seq, s = g.rollout(pi)
            if best[1] is None or s < best[1]: best = (seq, s)
    except BudgetExceeded:
        pass
    return best[0], -best[1]
