"""Statistics for the scorecard — intervals, agreement, and honest multiplicity control.

Three things here are not optional if the numbers are going to be reported anywhere:

**The bootstrap resamples CASES, not observations.** A case contributes many claims and
many rubric items, and those are correlated — one bad envelope makes every claim in that
case wrong together. Resampling observations would treat them as independent and produce
intervals roughly √k too narrow. This is the same reason the HCI side clusters by
participant.

**Every proportion gets an interval, and small denominators are not hidden.** A Wilson
interval is used for the closed form because at n≈50 with p near 1 the normal
approximation puts the upper bound above 1, which reviewers notice.

**Reporting many metrics at once is a multiplicity problem.** ``benjamini_hochberg``
mirrors the FDR control the group's HCI paper already used, so a regression claim across
~20 metrics is not just the luckiest of twenty.

``ppi_mean`` implements prediction-powered inference: with judge labels on every item and
human labels on a subsample, the human-only estimate is corrected by the judge's measured
bias on the labelled part. It yields a valid interval over the full set from a few hundred
human labels — the ARES arrangement — and degrades to the human-only estimate when the
judge is uninformative, which is the property that makes it safe to use.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass
class Interval:
    point: float
    low: float
    high: float
    n: int

    def __str__(self) -> str:
        return f"{self.point:.3f} [{self.low:.3f}, {self.high:.3f}] (n={self.n})"


def wilson(successes: float, total: float, z: float = 1.96) -> Interval:
    """Wilson score interval for a proportion."""
    if total <= 0:
        return Interval(float("nan"), float("nan"), float("nan"), 0)
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return Interval(p, max(0.0, centre - margin), min(1.0, centre + margin), int(total))


def cluster_bootstrap_ratio(
    per_case: Sequence[Tuple[float, float]],
    iterations: int = 5000,
    alpha: float = 0.05,
    seed: int = 20260812,
) -> Interval:
    """Percentile bootstrap CI for a pooled ratio, resampling whole cases.

    ``per_case`` is one (numerator, denominator) pair per case.
    """
    cases = [pair for pair in per_case if pair[1] > 0]
    if not cases:
        return Interval(float("nan"), float("nan"), float("nan"), 0)
    total_num = sum(n for n, _ in cases)
    total_den = sum(d for _, d in cases)
    point = total_num / total_den if total_den else float("nan")
    rng = random.Random(seed)
    draws: List[float] = []
    size = len(cases)
    for _ in range(iterations):
        num = den = 0.0
        for _ in range(size):
            n, d = cases[rng.randrange(size)]
            num += n
            den += d
        if den > 0:
            draws.append(num / den)
    if not draws:
        return Interval(point, float("nan"), float("nan"), size)
    draws.sort()
    low = draws[int((alpha / 2) * len(draws))]
    high = draws[min(len(draws) - 1, int((1 - alpha / 2) * len(draws)))]
    return Interval(point, low, high, size)


def benjamini_hochberg(pvalues: Sequence[float], q: float = 0.05) -> List[bool]:
    """BH step-up: which hypotheses survive at FDR ``q``."""
    indexed = sorted(enumerate(pvalues), key=lambda pair: pair[1])
    m = len(pvalues)
    keep = [False] * m
    threshold_rank = -1
    for rank, (_, p) in enumerate(indexed, start=1):
        if p <= q * rank / m:
            threshold_rank = rank
    for rank, (index, _) in enumerate(indexed, start=1):
        if rank <= threshold_rank:
            keep[index] = True
    return keep


def two_proportion_p(s1: float, n1: float, s2: float, n2: float) -> float:
    """Two-sided normal-approximation p-value — for baseline-vs-candidate regressions."""
    if n1 <= 0 or n2 <= 0:
        return 1.0
    p1, p2 = s1 / n1, s2 / n2
    pooled = (s1 + s2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = (p1 - p2) / se
    return math.erfc(abs(z) / math.sqrt(2))


# ---------------------------------------------------------------------------
# Agreement
# ---------------------------------------------------------------------------

def percent_agreement(a: Sequence[Any], b: Sequence[Any]) -> float:
    pairs = list(zip(a, b))
    return sum(1 for x, y in pairs if x == y) / len(pairs) if pairs else float("nan")


def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> float:
    """Chance-corrected agreement between two raters on categorical labels."""
    pairs = [(x, y) for x, y in zip(a, b)]
    if not pairs:
        return float("nan")
    labels = sorted({x for x, _ in pairs} | {y for _, y in pairs})
    n = len(pairs)
    po = sum(1 for x, y in pairs if x == y) / n
    pe = sum(
        (sum(1 for x, _ in pairs if x == label) / n) * (sum(1 for _, y in pairs if y == label) / n)
        for label in labels
    )
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def gwet_ac1(a: Sequence[Any], b: Sequence[Any]) -> float:
    """Gwet's AC1 — the statistic to report when one label dominates.

    Kappa collapses toward 0 under high prevalence (the paradox: 95% agreement, κ≈0.1),
    which is exactly the regime a benchmark on a working system lives in. AC1 does not,
    so reporting both is the honest move rather than picking whichever looks better.
    """
    pairs = [(x, y) for x, y in zip(a, b)]
    if not pairs:
        return float("nan")
    labels = sorted({x for x, _ in pairs} | {y for _, y in pairs})
    n = len(pairs)
    po = sum(1 for x, y in pairs if x == y) / n
    pi = [
        (sum(1 for x, _ in pairs if x == label) + sum(1 for _, y in pairs if y == label)) / (2 * n)
        for label in labels
    ]
    q = len(labels)
    pe = sum(p * (1 - p) for p in pi) / (q - 1) if q > 1 else 0.0
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def fleiss_kappa(ratings: Sequence[Sequence[Any]]) -> float:
    """Fleiss' kappa for k>2 raters; ``ratings[i]`` is the labels item i received."""
    items = [list(r) for r in ratings if r]
    if not items:
        return float("nan")
    k = len(items[0])
    if any(len(r) != k for r in items) or k < 2:
        return float("nan")
    labels = sorted({label for row in items for label in row})
    n = len(items)
    p_bar = sum(
        (sum(row.count(label) * (row.count(label) - 1) for label in labels)) / (k * (k - 1))
        for row in items
    ) / n
    p_e = sum(
        (sum(row.count(label) for row in items) / (n * k)) ** 2 for label in labels
    )
    return (p_bar - p_e) / (1 - p_e) if p_e < 1 else float("nan")


# ---------------------------------------------------------------------------
# Prediction-powered inference
# ---------------------------------------------------------------------------

def ppi_mean(
    judge_all: Sequence[float],
    judge_labeled: Sequence[float],
    human_labeled: Sequence[float],
    alpha: float = 0.05,
) -> Interval:
    """PPI estimate of the human-label mean over the full set.

    θ̂ = mean(judge over ALL items) + mean(human − judge over the LABELLED items).
    The first term is cheap and biased; the second measures and removes that bias. The
    interval is valid whatever the judge does — a useless judge widens it back toward the
    human-only interval rather than corrupting it.
    """
    N, n = len(judge_all), len(human_labeled)
    if n == 0 or N == 0 or len(judge_labeled) != n:
        return Interval(float("nan"), float("nan"), float("nan"), n)
    mean_all = sum(judge_all) / N
    rectifier = [h - j for h, j in zip(human_labeled, judge_labeled)]
    mean_rect = sum(rectifier) / n
    point = mean_all + mean_rect

    def _var(xs: Sequence[float], mean: float) -> float:
        return sum((x - mean) ** 2 for x in xs) / (len(xs) - 1) if len(xs) > 1 else 0.0

    se = math.sqrt(_var(judge_all, mean_all) / N + _var(rectifier, mean_rect) / n)
    z = 1.96 if abs(alpha - 0.05) < 1e-9 else 2.576
    return Interval(point, max(0.0, point - z * se), min(1.0, point + z * se), n)


def required_labels_for_halfwidth(p: float, halfwidth: float) -> int:
    """How many human labels a target precision needs — the answer to "how many items?".

    n ≈ z²p(1−p)/h². Reported rather than asserted, because "we labelled 200" is a claim a
    reviewer can check and "we labelled enough" is not.
    """
    z = 1.96
    p = min(max(p, 1e-6), 1 - 1e-6)
    return int(math.ceil(z * z * p * (1 - p) / (halfwidth * halfwidth)))


# ---------------------------------------------------------------------------
# Per-class precision / recall / F1 — for the one metric where a confusion
# matrix is the right instrument
# ---------------------------------------------------------------------------

def prf1(gold: Sequence[str], pred: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Per-class precision, recall and F1 plus macro/micro averages.

    Accuracy is the wrong headline for a 13-class taxonomy with a skewed distribution: a
    router that never emits ``forecast_db`` can still score 0.95, and the one class it
    silently drops is invisible. Per-class recall names it. Macro-F1 is the number to
    report when the classes matter equally, which they do here — a rare intent is not a
    less important one.
    """
    labels = sorted(set(gold) | set(pred))
    out: Dict[str, Dict[str, float]] = {}
    for label in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == label and p == label)
        fp = sum(1 for g, p in zip(gold, pred) if g != label and p == label)
        fn = sum(1 for g, p in zip(gold, pred) if g == label and p != label)
        precision = tp / (tp + fp) if tp + fp else float("nan")
        recall = tp / (tp + fn) if tp + fn else float("nan")
        f1 = (2 * precision * recall / (precision + recall)
              if precision == precision and recall == recall and precision + recall > 0 else 0.0)
        out[label] = {"precision": precision, "recall": recall, "f1": f1,
                      "support": tp + fn, "tp": tp, "fp": fp, "fn": fn}
    scored = [v for v in out.values() if v["support"]]
    out["__macro__"] = {
        "f1": sum(v["f1"] for v in scored) / len(scored) if scored else float("nan"),
        "support": sum(v["support"] for v in scored),
    }
    out["__micro__"] = {
        "f1": sum(1 for g, p in zip(gold, pred) if g == p) / len(gold) if gold else float("nan"),
        "support": len(gold),
    }
    return out


def confusion(gold: Sequence[str], pred: Sequence[str]) -> Dict[str, Dict[str, int]]:
    """gold -> predicted counts, for the rows that disagree."""
    matrix: Dict[str, Dict[str, int]] = {}
    for g, p in zip(gold, pred):
        matrix.setdefault(g, {})
        matrix[g][p] = matrix[g].get(p, 0) + 1
    return matrix
