"""The context mixer: model APIs as predictors, weighted by recent surprise, kept by price.

This is the learning law applied to a pool of model APIs. Each model is a predictor of the answer
to a task whose truth comes from outside (tests that pass, a count that is right). The mixer's
surprise on a task is -log2 P(truth). Learning is that surprise going down.

The mixing is PAQ-style logistic mixing, generalised from bits to answers: P(a) is proportional to
prod_i q_i(a)^w_i, where q_i puts the model's recent accuracy on its own answer and spreads the
rest over the answer space. Two things are learned online from surprise alone: each model's
accuracy per task kind (counts that fade, so it tracks the *recent* past) and each model's weight
(gradient steps on log loss, which is how a context mixer learns how far to trust each input,
including how much agreeing models overlap).

Keep-or-drop is the nucleation rule from GENERALISED.md, `n x saved > upkeep + floor`, read per
call: a model stays in the pool while the bits it saves the mixer (with it versus without it)
beat its price in bits plus a floor. Dropped models are not deleted. They are re-probed now and
then, because a model that was useless on yesterday's tasks may not be on today's.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Vote:
    """One model's graded answer to one task."""

    predictor: str
    key: str  # the answer, normalized so equal answers compare equal
    correct: bool  # judged against outside ground truth
    cost_usd: float
    kind: str = "any"  # task kind: accuracy is tracked per kind


@dataclass
class MixerConfig:
    lr: float = 0.02  # weight learning rate (per bit of surprise)
    w_init: float = 0.5
    w_max: float = 2.0
    decay: float = 0.95  # forgetting per observation for the accuracy counts
    acc_clip: float = 0.02  # no model is ever trusted more than 1 - this, or less than this
    bits_per_usd: float = 2000.0  # the price: how many bits a dollar must buy to be worth it
    floor_bits: float = 0.05  # a model must save at least this many bits per call beyond its price
    min_calls: int = 5  # calls before a model can be dropped
    probe_every: int = 10  # a dropped model is re-probed about once per this many tasks
    ema: float = 0.2  # smoothing for per-model saved bits and cost
    seed: int = 0


@dataclass
class PredictorStats:
    w: float = 0.5
    hits: dict[str, float] = field(default_factory=dict)  # faded counts of right answers, per kind
    tries: dict[str, float] = field(default_factory=dict)  # faded counts of answers, per kind
    kept: bool = True
    calls: int = 0
    correct: int = 0
    spent_usd: float = 0.0
    saved_bits: float = 0.0  # running sum of with-versus-without bits
    saved_ema: float = 0.0
    cost_ema: float = 0.0
    surprise_sum: float = 0.0  # the model's own surprise, summed over its calls
    drops: int = 0
    rejoins: int = 0
    history: list[tuple[int, str]] = field(default_factory=list)  # (task index, "drop"/"keep")

    def accuracy(self, kind: str, clip: float) -> float:
        # Beta(1, 1) prior: an unheard model is a coin flip about whether it is right
        a = (self.hits.get(kind, 0.0) + 1.0) / (self.tries.get(kind, 0.0) + 2.0)
        return min(1.0 - clip, max(clip, a))


@dataclass(frozen=True)
class Step:
    """What one task taught the mixer."""

    index: int
    task: str
    called: list[str]
    probed: list[str]
    answer: str | None
    answer_correct: bool
    surprise: float  # mixer, -log2 P(truth), with what it has learned
    surprise_naive: float  # same answers, nothing learned: equal weights, every model a coin flip
    prior_bits: float  # log2 of the answer space: surprise before asking anyone
    saved: dict[str, float]  # with-versus-without bits per called model
    model_surprise: dict[str, float]
    cost_usd: float


@dataclass(frozen=True)
class Expert:
    key: str
    acc: float
    w: float


def mix(experts: list[Expert], space: int) -> tuple[dict[str, float], float]:
    """Logistic mixing over answers. Returns P per voted answer and P of each unvoted answer.

    log P(a) = sum_i w_i log q_i(a) - log Z, with q_i(a) = acc_i on the model's answer and
    (1 - acc_i) / (space - 1) on each other answer.
    """
    keys = sorted({e.key for e in experts})
    if not experts:
        return {}, 1.0 / space

    def score(a: str | None) -> float:
        return sum(
            e.w * math.log(e.acc if a == e.key else (1 - e.acc) / max(space - 1, 1))
            for e in experts
        )

    s = {k: score(k) for k in keys}
    s_other = score(None)
    n_other = max(space - len(keys), 0)
    m = max([*s.values(), s_other])
    z = sum(math.exp(v - m) for v in s.values()) + n_other * math.exp(s_other - m)
    return {k: math.exp(v - m) / z for k, v in s.items()}, math.exp(s_other - m) / z


def surprise_of(experts: list[Expert], votes: list[Vote], space: int) -> float:
    """-log2 P(truth). The truth is the key of any correct vote, else an answer nobody gave.

    `votes` may include models left out of `experts`; a truth only they gave counts as unvoted.
    """
    p, p_other = mix(experts, space)
    right = next((v.key for v in votes if v.correct), None)
    return -math.log2(max(p.get(right, p_other) if right is not None else p_other, 1e-300))


class Mixer:
    def __init__(self, predictors: list[str], cfg: MixerConfig | None = None) -> None:
        self.cfg = cfg or MixerConfig()
        self.stats = {p: PredictorStats(w=self.cfg.w_init) for p in predictors}
        self.rng = random.Random(self.cfg.seed)
        self.t = 0

    # -- which models to call ------------------------------------------------------------------

    def plan(self, available: list[str]) -> tuple[list[str], list[str]]:
        """Kept models are called; each dropped one is re-probed with chance 1 / probe_every."""
        kept = [p for p in available if self.stats[p].kept]
        probed = [
            p
            for p in available
            if not self.stats[p].kept and self.rng.random() < 1.0 / self.cfg.probe_every
        ]
        if not kept and not probed and available:
            # never ask nobody: fall back to the dropped model that was worth most
            probed = [max(available, key=self.worth)]
        return kept, probed

    def experts(self, votes: list[Vote]) -> list[Expert]:
        c = self.cfg.acc_clip
        return [
            Expert(v.key, self.stats[v.predictor].accuracy(v.kind, c), self.stats[v.predictor].w)
            for v in votes
        ]

    # -- learning from one task ----------------------------------------------------------------

    def observe(self, task: str, votes: list[Vote], space: int, probed: list[str]) -> Step:
        cfg = self.cfg
        ex = self.experts(votes)
        probs, p_other = mix(ex, space)
        s_mix = surprise_of(ex, votes, space)
        naive = [Expert(e.key, 0.5, cfg.w_init) for e in ex]
        s_naive = surprise_of(naive, votes, space)
        pick = max(probs, key=lambda k: probs[k]) if probs else None
        pick_ok = any(v.correct and v.key == pick for v in votes)

        saved: dict[str, float] = {}
        own: dict[str, float] = {}
        for i, v in enumerate(votes):
            rest = ex[:i] + ex[i + 1 :]
            saved[v.predictor] = surprise_of(rest, votes, space) - s_mix
            e = ex[i]
            own[v.predictor] = -math.log2(e.acc if v.correct else (1 - e.acc) / max(space - 1, 1))

        # weights: one gradient step on the mixer's log loss (in bits).
        # d(-log2 P(truth))/dw_i = -(log2 q_i(truth) - E_P[log2 q_i])
        for v, e in zip(votes, ex, strict=True):
            lq_hit, lq_miss = math.log2(e.acc), math.log2((1 - e.acc) / max(space - 1, 1))
            p_own = probs.get(e.key, 0.0)
            expected = p_own * lq_hit + (1 - p_own) * lq_miss
            truth = lq_hit if v.correct else lq_miss
            st = self.stats[v.predictor]
            st.w = min(cfg.w_max, max(0.0, st.w + cfg.lr * (truth - expected)))

        for v in votes:
            st = self.stats[v.predictor]
            st.hits[v.kind] = cfg.decay * st.hits.get(v.kind, 0.0) + float(v.correct)
            st.tries[v.kind] = cfg.decay * st.tries.get(v.kind, 0.0) + 1.0
            st.calls += 1
            st.correct += int(v.correct)
            st.spent_usd += v.cost_usd
            st.saved_bits += saved[v.predictor]
            st.surprise_sum += own[v.predictor]
            a = cfg.ema if st.calls > 1 else 1.0
            st.saved_ema += a * (saved[v.predictor] - st.saved_ema)
            st.cost_ema += a * (v.cost_usd - st.cost_ema)
        self._keep_or_drop([v.predictor for v in votes])

        step = Step(
            index=self.t,
            task=task,
            called=[v.predictor for v in votes if v.predictor not in probed],
            probed=[v.predictor for v in votes if v.predictor in probed],
            answer=pick,
            answer_correct=pick_ok,
            surprise=s_mix,
            surprise_naive=s_naive,
            prior_bits=math.log2(space),
            saved=saved,
            model_surprise=own,
            cost_usd=sum(v.cost_usd for v in votes),
        )
        self.t += 1
        return step

    def worth(self, p: str) -> float:
        """Bits saved per call beyond the price of the call: the keep-or-drop margin."""
        st = self.stats[p]
        return st.saved_ema - self.cfg.bits_per_usd * st.cost_ema

    def _keep_or_drop(self, heard: list[str]) -> None:
        ready = [p for p in heard if self.stats[p].calls >= self.cfg.min_calls]
        # a probed model that now pays its way rejoins
        for p in ready:
            st = self.stats[p]
            if not st.kept and self.worth(p) > self.cfg.floor_bits:
                st.kept = True
                st.rejoins += 1
                st.history.append((self.t, "keep"))
        # drop at most one model per task, the one furthest below the line. Redundant models
        # each save little *given the others*, so dropping them all at once would empty the pool.
        losing = [p for p in ready if self.stats[p].kept and self.worth(p) <= self.cfg.floor_bits]
        if losing and sum(st.kept for st in self.stats.values()) > 1:
            p = min(losing, key=self.worth)
            self.stats[p].kept = False
            self.stats[p].drops += 1
            self.stats[p].history.append((self.t, "drop"))
