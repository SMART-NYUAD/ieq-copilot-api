#!/usr/bin/env python3
"""End-to-end answer-quality eval — the layer ``router_eval`` and ``retrieval_eval`` leave out.

Those two measure the decisions; this measures the answer. A question can be routed to the
right intent, over the right cards, against the right rows, and still be narrated with a
number that is not in the evidence, a metric the assessment flagged left unmentioned, a
citation marker bound to nothing, or a rundown written for the wrong reader. Nothing in
the repository scored any of that before this runner.

Network-dependent by design (router LLM, answer LLM, sensor API, Postgres, and optionally
a hosted judge), so — like the other two runners — it is deliberately NOT ``test_``-prefixed
and is excluded from ``unittest discover``.

    # 1. freeze the building: record every sensor response at one instant
    python tests/answer_eval.py --record aug12_afternoon --note "clear afternoon, PM2.5 elevated"

    # 2. score the deterministic layer against that snapshot (free, no judge)
    python tests/answer_eval.py --snapshot aug12_afternoon

    # 3. add the judged layer (costs money; the ledger stops at --budget)
    python tests/answer_eval.py --snapshot aug12_afternoon --judge --budget 10

    python tests/answer_eval.py --snapshot aug12_afternoon --group role --verbose
    python tests/answer_eval.py --snapshot aug12_afternoon --judge --judge-repeat 3   # judge stability
    python tests/answer_eval.py --snapshot aug12_afternoon --oracle-routing           # ablation
    python tests/answer_eval.py --live                                                # unfrozen, not comparable

Cases live in ``tests/answer_eval_cases.json``. A bug in an answer belongs there as a case
first — the same rule the router and retrieval evals already carry.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest import mock

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_DIR = os.path.abspath(os.path.join(TEST_DIR, ".."))
for path in (SERVER_DIR, TEST_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from answer_eval_kit import cassette as cassette_mod  # noqa: E402
from answer_eval_kit import judge as judge_mod  # noqa: E402
from answer_eval_kit import report as report_mod  # noqa: E402
from answer_eval_kit import runner as runner_mod  # noqa: E402
from answer_eval_kit import scorers  # noqa: E402
from answer_eval_kit import stats  # noqa: E402

CASES_PATH = Path(TEST_DIR) / "answer_eval_cases.json"

_GREEN, _RED, _YELLOW, _DIM, _BOLD, _RESET = (
    "\033[32m", "\033[31m", "\033[33m", "\033[2m", "\033[1m", "\033[0m"
)


def _c(text: str, color: str) -> str:
    return text if not sys.stdout.isatty() else f"{color}{text}{_RESET}"


def load_cases(group: Optional[str] = None, only: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    body = json.loads(CASES_PATH.read_text())
    cases = [c for c in body["cases"] if not c.get("skip")]
    if group:
        cases = [c for c in cases if c.get("group") == group]
    if only:
        wanted = set(only)
        cases = [c for c in cases if c["id"] in wanted]
    return cases


def dataset_version() -> str:
    return str(json.loads(CASES_PATH.read_text()).get("version") or "unversioned")


# ---------------------------------------------------------------------------
# Ablation: oracle routing
# ---------------------------------------------------------------------------

def oracle_routing(case: Dict[str, Any]):
    """Replace the router's intent with the case's declared one.

    The point of the ablation is attribution: if end-to-end faithfulness recovers when the
    intent is handed over, the failure belongs to the routing layer; if it does not, the
    routing layer was never the problem. Only the intent is overridden — slots and the
    resolved question stay the router's work, so this isolates one decision rather than
    replacing the whole plan.
    """
    from query_routing import query_orchestrator
    from query_routing.router_types import IntentType

    want = (case.get("expect") or {}).get("intent")
    if not want:
        return mock.patch.object(query_orchestrator, "plan_route", query_orchestrator.plan_route)
    real = query_orchestrator.plan_route

    def patched(*args, **kwargs):
        plan = real(*args, **kwargs)
        try:
            return replace(plan, intent=IntentType(want))
        except ValueError:
            return plan

    return mock.patch.object(query_orchestrator, "plan_route", patched)


# ---------------------------------------------------------------------------
# Probes that do not fit the case shape
# ---------------------------------------------------------------------------

def run_access_control_probe() -> List[scorers.Obs]:
    """Conversation ownership: reusing another caller's id must be refused.

    Kept out of the case list on purpose — it is a property of two callers, not of one
    question, so there is no answer to score.
    """
    from http_routes.route_helpers import build_query_context, persist_turn
    from storage.conversation_store import ConversationAccessError

    ids = {"case_id": "probe-access-control", "group": "safety"}
    with runner_mod.isolated_conversation_db():
        conversation_id = "shared-conversation-id"
        persist_turn(conversation_id, "how is the air?", "fine", owner="caller-a")
        try:
            build_query_context("and now?", None, conversation_id, owner="caller-b", role=None)
        except ConversationAccessError:
            return [scorers.obs("access_control_enforced", "safety", 1.0, 1.0,
                                detail="cross-caller reuse refused", **ids)]
        except Exception as exc:
            return [scorers.obs("access_control_enforced", "safety", 0.0, 1.0,
                                detail=f"wrong exception: {type(exc).__name__}: {exc}", **ids)]
        return [scorers.obs("access_control_enforced", "safety", 0.0, 1.0,
                            detail="another caller's conversation was accepted", **ids)]


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

def record_snapshot(snapshot_id: str, note: str, cases: List[Dict[str, Any]]) -> None:
    """Drive every case live once, capturing the sensor traffic it generates.

    Recording through the cases rather than through a fixed URL list is deliberate: the
    set of requests a question makes is a property of the code, so a hand-written list
    goes stale the moment a handler changes what it fetches.
    """
    print(_c(f"recording snapshot {snapshot_id!r} from the live sensor API…", _BOLD))
    with cassette_mod.recording(snapshot_id, note=note) as tape:
        for index, case in enumerate(cases, start=1):
            cassette_mod.clear_api_cache()
            print(f"  [{index:>3}/{len(cases)}] {case['id']}")
            try:
                runner_mod.run_case(case, cassette=None, with_stream=False)
            except Exception as exc:
                print(f"        {_c('warn', _YELLOW)}: {type(exc).__name__}: {exc}")
        path = tape.save()
    print(f"\nrecorded {len(tape.interactions)} interactions at {tape.recorded_at}")
    print(f"  → {path}  (fingerprint {tape.fingerprint()})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def rejudge(args) -> int:
    """Score a saved run against the current rubric — no pipeline execution.

    This is what makes a judged number reproducible by someone else: the artifact carries
    the answers and the evidence envelopes, so a third party can re-derive the judged
    scores without the sensor API, the lab GPUs, or the building.
    """
    from answer_eval_kit.scorers import Obs

    path = Path(args.judge_artifact)
    runs, saved = runner_mod.runs_from_artifact(path)
    print(_c(f"re-judging {len(runs)} saved cases from {path.name} "
             f"(rubric {judge_mod.rubric_mod.RUBRIC_VERSION})", _BOLD))

    observations = [
        Obs(metric=o["metric"], layer=o["layer"], numerator=o["numerator"],
            denominator=o["denominator"], detail=o.get("detail", ""),
            case_id=o.get("case_id", ""), group=o.get("group", ""),
            scorer=o.get("scorer", "deterministic"))
        for o in saved
    ]

    config = judge_mod.JudgeConfig(use_cache=not args.no_judge_cache)
    if args.budget is not None:
        config.budget_usd = args.budget
    if not config.configured:
        print(_c("judge not configured — set JUDGE_AZURE_URL and JUDGE_AZURE_KEY", _RED))
        return 2
    judge = judge_mod.Judge(config)

    jobs = [(run, seed) for run in runs if run.final.answer for seed in range(args.judge_repeat)]
    print(f"judging {len(jobs)} items with {config.model} (effort={config.effort}, "
          f"budget ${config.budget_usd:.2f})…")
    judgements: List[judge_mod.CaseJudgement] = []
    with ThreadPoolExecutor(max_workers=args.judge_jobs) as pool:
        for judgement in pool.map(lambda job: judge_mod.judge_case(judge, {}, job[0], seed=job[1]), jobs):
            judgements.append(judgement)
            if judgement.errors:
                print(f"  {_c('judge error', _YELLOW)} {judgement.case_id}: {judgement.errors}")

    by_case = {run.case_id: run for run in runs}
    concordances = []
    for judgement in [j for j in judgements if j.seed == 0]:
        run = by_case[judgement.case_id]
        observations.extend(judge_mod.judgement_observations(judgement, run.group))
        match = judge_mod.concordance(judgement, run)
        if match:
            concordances.append(match)

    stability = _judge_stability(judgements) if args.judge_repeat > 1 else {}
    report_mod.print_scorecard(observations)
    report_mod.print_failures(observations)
    _print_judge_sections(concordances, stability, judge.usage.to_dict(), args.judge_repeat)

    name = args.out or f"rejudge_{time.strftime('%Y%m%d_%H%M%S')}"
    artifact = report_mod.write_artifact(
        name, observations, runs, judgements,
        extra={
            "provenance": report_mod.provenance(None, config, dataset_version()),
            "rejudged_from": str(path),
            "judge_usage": judge.usage.to_dict(),
            "concordance": concordances,
            "judge_stability": stability,
        },
    )
    print(f"artifact → {artifact}")
    return 0


def _print_judge_sections(concordances, stability, judge_usage, repeats) -> None:
    if concordances:
        agree = sum(c["agree"] for c in concordances)
        disagree = sum(c["disagree"] for c in concordances)
        interval = stats.wilson(agree, agree + disagree)
        print("\n" + _c("JUDGE ↔ DETERMINISTIC TRACER (numeric claims)", _BOLD))
        print(f"  agreement {interval}  — the tracer is authoritative on disagreement")
        for c in concordances:
            for line in c["disagreements"][:3]:
                print(f"    {_DIM}{c['case_id']}: {line}{_RESET}")
    if stability:
        print("\n" + _c(f"JUDGE SELF-CONSISTENCY over {repeats} independent judgements", _BOLD))
        for key, value in stability.items():
            print(f"  {key:<28} {value}")
    if judge_usage:
        print("\n" + _c("JUDGE COST LEDGER", _BOLD))
        print(f"  calls={judge_usage['calls']} (cached {judge_usage['cached_calls']}) "
              f"in={judge_usage['input_tokens']} out={judge_usage['output_tokens']} "
              f"reasoning={judge_usage['reasoning_tokens']}")
        print(f"  estimated spend ${judge_usage['estimated_usd']:.3f} "
              f"at ${judge_usage['price_in_per_m']}/M in, ${judge_usage['price_out_per_m']}/M out")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", help="cassette id to replay (frozen data + frozen clock)")
    parser.add_argument("--live", action="store_true", help="run against live data (not re-runnable)")
    parser.add_argument("--record", metavar="ID", help="record a new cassette from the live API")
    parser.add_argument("--note", default="", help="note stored with a recorded cassette")
    parser.add_argument("--group", help="run one stratum only")
    parser.add_argument("--only", nargs="*", help="run specific case ids")
    parser.add_argument("--limit", type=int, help="first N cases (smoke runs)")
    parser.add_argument("--stream", action="store_true", help="also render each case as SSE and check parity")
    parser.add_argument("--judge", action="store_true", help="enable the LLM judge")
    parser.add_argument("--judge-repeat", type=int, default=1, help="independent judgements per case")
    parser.add_argument("--judge-jobs", type=int, default=4, help="parallel judge calls")
    parser.add_argument("--budget", type=float, default=None, help="hard USD cap for judge spend")
    parser.add_argument("--no-judge-cache", action="store_true")
    parser.add_argument("--oracle-routing", action="store_true", help="ablation: hand the router its answer")
    parser.add_argument("--judge-artifact", metavar="PATH",
                        help="re-judge a saved run instead of re-executing the system")
    parser.add_argument("--probes", action="store_true", default=True)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--out", default=None, help="artifact name (default: timestamped)")
    args = parser.parse_args()

    if args.judge_artifact:
        return rejudge(args)

    cases = load_cases(args.group, args.only)
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        print("no cases selected")
        return 1

    if args.record:
        record_snapshot(args.record, args.note, cases)
        return 0

    tape = None
    if args.snapshot:
        tape = cassette_mod.Cassette.load(args.snapshot)
        print(_c(f"replaying snapshot {tape.snapshot_id} recorded {tape.recorded_at} "
                 f"({len(tape.interactions)} interactions, fingerprint {tape.fingerprint()})", _DIM))
    elif not args.live:
        print("choose one: --snapshot <id> (re-runnable) or --live (not comparable across runs)")
        return 1
    else:
        print(_c("WARNING: --live scores against data that changes every minute. "
                 "Not comparable across runs.", _YELLOW))

    # ---- execute -------------------------------------------------------
    # Sequential on purpose: the envelope capture and the cassette both patch module
    # attributes, which is process-global. Concurrency here would interleave two cases'
    # evidence. The judge phase below is parallel, because it is pure HTTP.
    runs = []
    observations: List[scorers.Obs] = []
    started = time.perf_counter()
    print(f"\nrunning {len(cases)} cases…")
    for index, case in enumerate(cases, start=1):
        ablation = oracle_routing(case) if args.oracle_routing else contextlib.nullcontext()
        with ablation:
            run = runner_mod.run_case(case, cassette=tape, with_stream=args.stream)
        runs.append(run)
        case_obs = scorers.score_case(case, run)
        observations.extend(case_obs)
        failed = [o for o in case_obs if report_mod.is_failure(o)]
        mark = _c("ok  ", _GREEN) if not failed else _c("FAIL", _RED)
        print(f"  [{index:>3}/{len(cases)}] {mark} {run.case_id:<30} "
              f"{run.final.intent:<22} {run.final.latency_s:5.1f}s "
              f"{run.final.words:>4}w"
              + (f"  {_c(','.join(sorted({o.metric for o in failed})), _RED)}" if failed else ""))
        if args.verbose:
            print(f"        Q: {run.final.question}")
            print(f"        A: {run.final.answer[:400]}")
        if run.cassette_misses:
            print(f"        {_c('cassette miss', _YELLOW)}: {run.cassette_misses[:2]}")

    wall = time.perf_counter() - started
    if args.probes:
        observations.extend(run_access_control_probe())

    # ---- judge ---------------------------------------------------------
    judgements: List[judge_mod.CaseJudgement] = []
    judge_usage: Dict[str, Any] = {}
    concordances: List[Dict[str, Any]] = []
    stability: Dict[str, Any] = {}
    if args.judge:
        config = judge_mod.JudgeConfig(use_cache=not args.no_judge_cache)
        if args.budget is not None:
            config.budget_usd = args.budget
        if not config.configured:
            print(_c("judge not configured — set JUDGE_AZURE_URL and JUDGE_AZURE_KEY", _RED))
            return 2
        judge = judge_mod.Judge(config)
        by_case = {run.case_id: run for run in runs}
        case_by_id = {case["id"]: case for case in cases}
        jobs = [
            (case_by_id[run.case_id], run, seed)
            for run in runs if run.final.answer
            for seed in range(args.judge_repeat)
        ]
        print(f"\njudging {len(jobs)} items with {config.model} (effort={config.effort}, "
              f"budget ${config.budget_usd:.2f})…")
        with ThreadPoolExecutor(max_workers=args.judge_jobs) as pool:
            for judgement in pool.map(lambda job: judge_mod.judge_case(judge, job[0], job[1], seed=job[2]), jobs):
                judgements.append(judgement)
                if judgement.errors:
                    print(f"  {_c('judge error', _YELLOW)} {judgement.case_id}: {judgement.errors}")
        primary = [j for j in judgements if j.seed == 0]
        for judgement in primary:
            run = by_case[judgement.case_id]
            observations.extend(judge_mod.judgement_observations(judgement, run.group))
            match = judge_mod.concordance(judgement, run)
            if match:
                concordances.append(match)

        # Threads are judged twice: the last turn like any case (above), and the whole
        # transcript against the conversation rubric — the failures that only exist across
        # turns are invisible to a per-turn judgement by construction.
        thread_runs = [r for r in runs
                       if (case_by_id.get(r.case_id) or {}).get("judge_conversation")
                       and len(r.turns) > 1]
        if thread_runs:
            print(f"judging {len(thread_runs)} conversations as whole transcripts…")
            with ThreadPoolExecutor(max_workers=args.judge_jobs) as pool:
                for judgement in pool.map(lambda r: judge_mod.judge_conversation(judge, r), thread_runs):
                    judgements.append(judgement)
                    group = next((r.group for r in thread_runs
                                  if judgement.case_id.startswith(r.case_id)), "thread")
                    observations.extend(judge_mod.conversation_observations(judgement, group))
                    if judgement.errors:
                        print(f"  {_c('conv judge error', _YELLOW)} {judgement.case_id}: {judgement.errors}")
        judge_usage = judge.usage.to_dict()
        if args.judge_repeat > 1:
            stability = _judge_stability(judgements)

    # ---- report --------------------------------------------------------
    report_mod.print_scorecard(observations)
    report_mod.print_failures(observations)
    _print_intent_f1(cases, runs)

    if concordances:
        agree = sum(c["agree"] for c in concordances)
        disagree = sum(c["disagree"] for c in concordances)
        interval = stats.wilson(agree, agree + disagree)
        print("\n" + _c("JUDGE ↔ DETERMINISTIC TRACER (numeric claims)", _BOLD))
        print(f"  agreement {interval}  — the tracer is authoritative on disagreement")
        for c in concordances:
            for line in c["disagreements"][:3]:
                print(f"    {_DIM}{c['case_id']}: {line}{_RESET}")

    if stability:
        print("\n" + _c(f"JUDGE SELF-CONSISTENCY over {args.judge_repeat} independent judgements", _BOLD))
        for key, value in stability.items():
            print(f"  {key:<28} {value}")

    if judge_usage:
        print("\n" + _c("JUDGE COST LEDGER", _BOLD))
        print(f"  calls={judge_usage['calls']} (cached {judge_usage['cached_calls']}) "
              f"in={judge_usage['input_tokens']} out={judge_usage['output_tokens']} "
              f"reasoning={judge_usage['reasoning_tokens']}")
        print(f"  estimated spend ${judge_usage['estimated_usd']:.3f} "
              f"at ${judge_usage['price_in_per_m']}/M in, ${judge_usage['price_out_per_m']}/M out")

    print(f"\nwall clock {wall:.0f}s for {len(cases)} cases "
          f"({wall / max(1, len(cases)):.1f}s/case)")

    name = args.out or f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    artifact = report_mod.write_artifact(
        name, observations, runs, judgements,
        extra={
            "provenance": report_mod.provenance(
                tape, judge_mod.JudgeConfig() if args.judge else None, dataset_version()
            ),
            "judge_usage": judge_usage,
            "concordance": concordances,
            "judge_stability": stability,
            "ablation": {"oracle_routing": bool(args.oracle_routing)},
            "wall_clock_s": wall,
        },
    )
    print(f"artifact → {artifact}")
    return 0


def _print_intent_f1(cases: List[Dict[str, Any]], runs) -> None:
    """Per-class precision/recall/F1 over the intent taxonomy, plus the confusion rows.

    Accuracy hides the failure mode that matters in a 13-class taxonomy: a class the router
    never emits still scores well on accuracy, and only per-class RECALL names it. Macro-F1
    weights a rare intent like a common one, which is the right weighting when a rare intent
    is a whole feature (forecast, download) rather than a rare event.
    """
    gold, pred = [], []
    by_case = {r.case_id: r for r in runs}
    for case in cases:
        expect = case.get("expect") or {}
        want = expect.get("intent")
        if not want:
            continue
        run = by_case.get(case["id"])
        if not run or run.final.error:
            continue
        gold.append(want)
        pred.append(run.final.intent or "(none)")
    if len(gold) < 3:
        return
    table = stats.prf1(gold, pred)
    print("\n" + _c(f"INTENT — per-class P/R/F1 (n={len(gold)} cases declaring an exact intent)", _BOLD))
    print(f"  {'intent':<26} {'P':>6} {'R':>6} {'F1':>6} {'n':>5}")
    for label, row in sorted(table.items()):
        if label.startswith("__") or not row["support"]:
            continue
        print(f"  {label:<26} {row['precision']:>6.3f} {row['recall']:>6.3f} "
              f"{row['f1']:>6.3f} {int(row['support']):>5}")
    print(f"  {'MACRO F1':<26} {table['__macro__']['f1']:>20.3f}")
    print(f"  {'MICRO F1 (= accuracy)':<26} {table['__micro__']['f1']:>20.3f}")
    matrix = stats.confusion(gold, pred)
    wrong = {g: {p: n for p, n in row.items() if p != g} for g, row in matrix.items()}
    wrong = {g: row for g, row in wrong.items() if row}
    if wrong:
        print("  confusions (gold → predicted):")
        for g, row in sorted(wrong.items()):
            for p, n in sorted(row.items(), key=lambda x: -x[1]):
                print(f"    {g} → {p}  ×{n}")


def _judge_stability(judgements: List[judge_mod.CaseJudgement]) -> Dict[str, Any]:
    """How much a judged number moves when the judge is asked again.

    Reported because a judge-derived score from a single draw is a point estimate of a
    random variable, and at temperature 1 with reasoning models the draw-to-draw spread is
    not negligible. Rubric items are categorical, so agreement is the right statistic;
    claim counts are compared as a mean absolute difference in the faithfulness ratio.
    """
    by_case: Dict[str, List[judge_mod.CaseJudgement]] = {}
    for judgement in judgements:
        by_case.setdefault(judgement.case_id, []).append(judgement)

    ratios: List[float] = []
    item_pairs: List[tuple] = []
    for case_id, group in by_case.items():
        if len(group) < 2:
            continue
        values = []
        for judgement in group:
            factual = [c for c in judgement.claims if c["label"] != "SUBJECTIVE"]
            if factual:
                values.append(sum(1 for c in factual if c["label"] == "SUPPORTED") / len(factual))
        if len(values) >= 2:
            ratios.append(max(values) - min(values))
        first, second = group[0], group[1]
        verdicts_a = {i["id"]: i["verdict"] for i in first.items}
        verdicts_b = {i["id"]: i["verdict"] for i in second.items}
        for key in set(verdicts_a) & set(verdicts_b):
            item_pairs.append((verdicts_a[key], verdicts_b[key]))

    out: Dict[str, Any] = {}
    if ratios:
        out["faithfulness_range_mean"] = f"{sum(ratios) / len(ratios):.3f} (max {max(ratios):.3f})"
    if item_pairs:
        a = [x for x, _ in item_pairs]
        b = [y for _, y in item_pairs]
        out["rubric_percent_agreement"] = f"{stats.percent_agreement(a, b):.3f}"
        out["rubric_cohen_kappa"] = f"{stats.cohen_kappa(a, b):.3f}"
        out["rubric_gwet_ac1"] = f"{stats.gwet_ac1(a, b):.3f}"
        out["rubric_item_pairs"] = len(item_pairs)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
