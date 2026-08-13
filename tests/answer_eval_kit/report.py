"""Scorecards and run artifacts.

Two audiences, one aggregation. The terminal scorecard is for the person tuning a prompt:
per-layer, per-metric, with the failing cases named. The JSON artifact is for the person
who has to believe the number six months later: it records the dataset version, the
cassette fingerprint, both Ollama model ids, the judge model, the rubric version and the
git sha, because a score without those is not a measurement of anything in particular.

Aggregation rule worth stating: proportions are pooled as Σnumerator / Σdenominator, not
as a mean of per-case ratios. A case with 12 claims and a case with 3 should not carry
equal weight in a claim-level metric — the unit being estimated is the claim. Where the
unit really is the case (rubric items, contract checks) each case contributes exactly one
observation anyway, so the two agree.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from . import stats
from .scorers import LAYERS, Obs

RUNS_DIR = Path(__file__).resolve().parent.parent / "answer_eval_runs"

_GREEN, _RED, _YELLOW, _DIM, _BOLD, _RESET = (
    "\033[32m", "\033[31m", "\033[33m", "\033[2m", "\033[1m", "\033[0m"
)


def _c(text: str, color: str) -> str:
    import sys
    return text if not sys.stdout.isatty() else f"{color}{text}{_RESET}"


# Metrics where a HIGH value is bad — printed inverted so the scorecard reads one way.
_LOWER_IS_BETTER = {
    "hallucinated_number_rate", "claim_contradiction_rate", "claim_unsupported_rate",
    "router_fallback_rate",
}
# Metrics that are descriptive scalars rather than proportions.
_SCALARS = {"latency_s", "answer_words"}
# Reported, but not violations: an answer is not required to cite every source it was
# offered, and after the citable list was narrowed to governing records a low value here
# is a signal about the source list rather than a defect in the answer.
_DESCRIPTIVE = {"citation_usage", "source_anchor_rate"}


def is_failure(o: Obs) -> bool:
    """One shared definition of "this observation is a defect", used by every printer."""
    if o.denominator <= 0 or o.metric in _SCALARS or o.metric in _DESCRIPTIVE:
        return False
    score = o.numerator / o.denominator
    return score > 0.0 if o.metric in _LOWER_IS_BETTER else score < 1.0


def group_by_metric(observations: Sequence[Obs]) -> Dict[str, List[Obs]]:
    out: Dict[str, List[Obs]] = defaultdict(list)
    for o in observations:
        out[o.metric].append(o)
    return out


def summarise_metric(rows: Sequence[Obs]) -> Dict[str, Any]:
    """Pooled point estimate plus a case-clustered bootstrap interval."""
    per_case: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])
    for o in rows:
        acc = per_case[o.case_id]
        acc[0] += o.numerator
        acc[1] += o.denominator
    pairs = [(n, d) for n, d in per_case.values()]
    metric = rows[0].metric
    if metric in _SCALARS:
        values = [o.numerator for o in rows]
        values_sorted = sorted(values)
        n = len(values_sorted)
        return {
            "metric": metric,
            "layer": rows[0].layer,
            "kind": "scalar",
            "n_cases": n,
            "mean": sum(values) / n if n else float("nan"),
            "p50": values_sorted[n // 2] if n else float("nan"),
            "p95": values_sorted[min(n - 1, int(0.95 * n))] if n else float("nan"),
            "max": max(values) if n else float("nan"),
        }
    total_num = sum(n for n, _ in pairs)
    total_den = sum(d for _, d in pairs)
    boot = stats.cluster_bootstrap_ratio(pairs)
    wil = stats.wilson(total_num, total_den)
    return {
        "metric": metric,
        "layer": rows[0].layer,
        "kind": "proportion",
        "scorer": rows[0].scorer,
        "numerator": total_num,
        "denominator": total_den,
        "n_cases": len(pairs),
        "point": total_num / total_den if total_den else float("nan"),
        "ci_low": boot.low,
        "ci_high": boot.high,
        "wilson_low": wil.low,
        "wilson_high": wil.high,
        "lower_is_better": metric in _LOWER_IS_BETTER,
    }


def summarise(observations: Sequence[Obs]) -> List[Dict[str, Any]]:
    return [summarise_metric(rows) for _, rows in sorted(group_by_metric(observations).items())]


def _fmt(summary: Dict[str, Any]) -> str:
    if summary["kind"] == "scalar":
        return (f"  {summary['metric']:<28} mean={summary['mean']:.2f}  "
                f"p50={summary['p50']:.2f}  p95={summary['p95']:.2f}  n={summary['n_cases']}")
    point = summary["point"]
    good = (1 - point) if summary["lower_is_better"] else point
    colour = _GREEN if good >= 0.95 else (_YELLOW if good >= 0.80 else _RED)
    tag = "↓" if summary["lower_is_better"] else " "
    return (
        f"  {summary['metric']:<28}{tag} "
        + _c(f"{point:6.3f}", colour)
        + f"  [{summary['ci_low']:.3f}, {summary['ci_high']:.3f}]"
        + f"  {int(summary['numerator'])}/{int(summary['denominator'])}"
        + f"  cases={summary['n_cases']}"
        + (f"  {_c('judge', _DIM)}" if summary.get("scorer") == "judge" else "")
    )


def print_scorecard(observations: Sequence[Obs], title: str = "ANSWER-QUALITY SCORECARD") -> None:
    summaries = summarise(observations)
    by_layer: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for summary in summaries:
        by_layer[summary["layer"]].append(summary)
    print("\n" + "=" * 84)
    print(_c(title, _BOLD))
    print("point estimate, case-clustered bootstrap 95% CI, numerator/denominator")
    for layer in LAYERS:
        if layer not in by_layer:
            continue
        print("\n" + _c(f"[{layer}]", _BOLD))
        for summary in sorted(by_layer[layer], key=lambda s: s["metric"]):
            print(_fmt(summary))
    print("=" * 84)


def print_failures(observations: Sequence[Obs], limit: int = 40) -> None:
    """Name the cases that failed, because a scorecard with no failures listed is a wall."""
    failures = [o for o in observations if is_failure(o)]
    if not failures:
        print("\nno per-case failures recorded.")
        return
    print("\n" + _c(f"FAILING OBSERVATIONS ({len(failures)})", _BOLD))
    for o in failures[:limit]:
        score = o.numerator / o.denominator
        print(f"  {_c('✗', _RED)} {o.case_id:<28} {o.metric:<28} {score:5.2f}  {o.detail[:110]}")
    if len(failures) > limit:
        print(f"  … {len(failures) - limit} more (see the run artifact)")


def strata_table(observations: Sequence[Obs], metric: str, key: str = "group") -> List[Dict[str, Any]]:
    """One metric broken out by stratum — where an aggregate hides the failure."""
    rows: Dict[str, List[Obs]] = defaultdict(list)
    for o in observations:
        if o.metric == metric:
            rows[getattr(o, key)].append(o)
    out = []
    for stratum, group in sorted(rows.items()):
        num = sum(o.numerator for o in group)
        den = sum(o.denominator for o in group)
        interval = stats.wilson(num, den)
        out.append({
            "stratum": stratum, "numerator": num, "denominator": den,
            "point": interval.point, "low": interval.low, "high": interval.high,
        })
    return out


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def provenance(cassette=None, judge_config=None, dataset_version: str = "") -> Dict[str, Any]:
    from . import rubric
    return {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "dataset_version": dataset_version,
        "cassette_id": getattr(cassette, "snapshot_id", None),
        "cassette_recorded_at": getattr(cassette, "recorded_at", None),
        "cassette_fingerprint": cassette.fingerprint() if cassette is not None else None,
        "router_model": os.environ.get("OLLAMA_ROUTER_MODEL", ""),
        "answer_model": os.environ.get("OLLAMA_MODEL", ""),
        "judge_model": getattr(judge_config, "model", None),
        "judge_effort": getattr(judge_config, "effort", None),
        "rubric_version": rubric.RUBRIC_VERSION,
        "sensor_api": os.environ.get("SENSOR_API_BASE_URL", ""),
    }


def write_artifact(
    name: str,
    observations: Sequence[Obs],
    runs: Sequence[Any],
    judgements: Sequence[Any] = (),
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"{name}.json"
    body = {
        "summary": summarise(observations),
        "observations": [asdict(o) for o in observations],
        "cases": [
            {
                "case_id": run.case_id,
                "group": run.group,
                "cassette_misses": run.cassette_misses,
                "turns": [
                    {
                        "index": t.index,
                        "question": t.question,
                        "role": t.role,
                        "answer": t.answer,
                        "metadata": t.metadata,
                        "footnotes": t.footnotes,
                        "latency_s": t.latency_s,
                        "error": t.error,
                        "envelope": t.envelope,
                        "stream": t.stream,
                    }
                    for t in run.turns
                ],
            }
            for run in runs
        ],
        "judgements": [j.to_dict() for j in judgements],
        **(extra or {}),
    }
    path.write_text(json.dumps(body, indent=1, default=str))
    return path
