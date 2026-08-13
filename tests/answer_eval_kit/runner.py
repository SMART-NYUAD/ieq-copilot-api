"""Drive one benchmark case through the real request pipeline.

The same ``build_query_context`` → ``execute_query`` → ``persist_turn`` path the HTTP
endpoints use, which is what ``conversation_harness`` established: an eval that calls
executors directly stops measuring the thing that is deployed. What this adds on top is
the three layers a *scored* run needs and a smoke test does not — a frozen data snapshot
(``cassette``), the evidence the answer was written from (``envelope``), and per-turn
timings.

Multi-turn cases run over one conversation id in a throwaway store, so cross-turn state
(carry-over, topic switch, clarify) is exercised without touching ``data/conv.db``.

Sync/stream parity is checked by running the *same branch object* through both renderers
— which is the only way to test the invariant that actually matters ("one intent ladder,
two renderers"), since re-routing for the stream would compare two different plans.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import cassette as cassette_mod
from . import envelope as envelope_mod


@contextlib.contextmanager
def isolated_conversation_db():
    """Throwaway conversation store — same trick as ``conversation_harness``."""
    import storage.conversation_store as store

    tmp = Path(tempfile.mkdtemp(prefix="answer_eval_")) / "conv.db"
    original = store._DB_PATH

    def _reset() -> None:
        conn = getattr(store._local, "conn", None)
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()
            store._local.conn = None

    _reset()
    store._DB_PATH = tmp
    try:
        yield tmp
    finally:
        _reset()
        store._DB_PATH = original


@dataclass
class TurnRun:
    """One executed turn: what was asked, what came back, what it was grounded in."""

    index: int
    question: str
    role: str
    answer: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    footnotes: List[Dict[str, Any]] = field(default_factory=list)
    citation_sources: List[Dict[str, Any]] = field(default_factory=list)
    data: Any = None
    envelope: Dict[str, Any] = field(default_factory=dict)
    latency_s: float = 0.0
    error: str = ""
    stream: Optional[Dict[str, Any]] = None

    @property
    def intent(self) -> str:
        return str(self.metadata.get("intent") or "")

    @property
    def executor(self) -> str:
        return str(self.metadata.get("executor") or "")

    @property
    def words(self) -> int:
        return len(self.answer.split())


@dataclass
class CaseRun:
    case_id: str
    group: str
    turns: List[TurnRun] = field(default_factory=list)
    cassette_misses: List[str] = field(default_factory=list)

    @property
    def final(self) -> TurnRun:
        return self.turns[-1]


def runs_from_artifact(path: Path) -> Tuple[List[CaseRun], List[Dict[str, Any]]]:
    """Rebuild executed runs from a saved artifact, without touching the system.

    Re-judging must not require re-running the pipeline. A rubric revision changes what the
    judge was asked, not what the system said, and re-executing would silently change the
    answers underneath the comparison — so a "did the new rubric move the number?" question
    would be answering two changes at once. The artifact stores every turn's answer,
    metadata and evidence envelope precisely so this is possible.
    """
    body = json.loads(Path(path).read_text())
    runs: List[CaseRun] = []
    for case in body.get("cases") or []:
        run = CaseRun(case_id=case["case_id"], group=case.get("group", "ungrouped"))
        for turn in case.get("turns") or []:
            run.turns.append(TurnRun(
                index=int(turn.get("index") or 1),
                question=str(turn.get("question") or ""),
                role=str(turn.get("role") or "occupant"),
                answer=str(turn.get("answer") or ""),
                metadata=dict(turn.get("metadata") or {}),
                footnotes=list(turn.get("footnotes") or []),
                citation_sources=list(turn.get("citation_sources") or []),
                envelope=dict(turn.get("envelope") or {}),
                latency_s=float(turn.get("latency_s") or 0.0),
                error=str(turn.get("error") or ""),
                stream=turn.get("stream"),
            ))
        if run.turns:
            runs.append(run)
    return runs, list(body.get("observations") or [])


def _turn_specs(case: Dict[str, Any]) -> List[Dict[str, Any]]:
    """A case is either one question or a thread; normalise to a list of turns.

    Only the last turn is scored — the earlier ones exist to build the state the scored
    turn depends on. A thread that wants two turns scored is two cases.
    """
    if case.get("turns"):
        return list(case["turns"])
    return [{"question": case["question"], "role": case.get("role")}]


def _collect_stream(branch) -> Dict[str, Any]:
    """Run a branch through the SSE renderer and reduce the frames to a comparable shape."""
    from query_routing.query_orchestrator import render_stream

    async def _drain() -> List[Dict[str, Any]]:
        frames: List[Dict[str, Any]] = []
        async for chunk in render_stream(branch):
            for line in chunk.splitlines():
                if line.startswith("data: "):
                    with contextlib.suppress(json.JSONDecodeError):
                        frames.append(json.loads(line[6:]))
        return frames

    loop = asyncio.new_event_loop()
    try:
        frames = loop.run_until_complete(_drain())
    finally:
        loop.close()

    # The token frame carries its text under "text" (executors/sse.py::token_event), not
    # "token" — reading the wrong key scored every stream as empty.
    tokens = "".join(str(f.get("text") or "") for f in frames if f.get("event") == "token")
    meta = next((f for f in frames if f.get("event") == "meta"), {})
    sources = next((f for f in frames if f.get("event") == "sources"), {})
    return {
        "answer": tokens,
        "events": [str(f.get("event")) for f in frames],
        "meta": meta,
        "citation_sources": list(sources.get("citation_sources") or []),
        "footnotes": list(sources.get("footnotes") or []),
        "terminated": bool(frames) and frames[-1].get("event") in {"done", "error"},
    }


def run_case(
    case: Dict[str, Any],
    *,
    cassette: Optional[cassette_mod.Cassette] = None,
    k: int = 5,
    with_stream: bool = False,
) -> CaseRun:
    """Execute a case (single- or multi-turn) and return everything a scorer needs."""
    from http_routes.route_helpers import build_query_context, persist_turn
    # plan_route is taken off query_orchestrator rather than imported from the planner
    # module, so the --oracle-routing ablation (which patches it there) reaches this path
    # too — otherwise the stream branch would silently run un-ablated.
    from query_routing import query_orchestrator
    from query_routing.query_orchestrator import execute_query, plan_branch, render_sync

    run = CaseRun(case_id=case["id"], group=case.get("group", "ungrouped"))
    specs = _turn_specs(case)
    default_role = case.get("role")
    owner = case.get("owner") or "answer_eval"

    replay_ctx = (
        cassette_mod.replaying(cassette)
        if cassette is not None
        else contextlib.nullcontext(None)
    )

    with isolated_conversation_db(), replay_ctx as client:
        conversation_id = uuid.uuid4().hex
        for index, spec in enumerate(specs, start=1):
            cassette_mod.clear_api_cache()
            role = spec.get("role") or default_role
            question = spec["question"]
            turn = TurnRun(index=index, question=question, role=str(role or "occupant"))
            started = time.perf_counter()
            try:
                with envelope_mod.capture() as env:
                    ctx = build_query_context(
                        question,
                        spec.get("lab") or case.get("lab"),
                        conversation_id,
                        owner=owner,
                        role=role,
                    )
                    if with_stream and index == len(specs):
                        # One route, one branch, both renderers — the parity invariant.
                        route = query_orchestrator.plan_route(
                            ctx.effective_question, ctx.effective_lab, ctx.routing_snippet
                        )
                        branch = plan_branch(ctx, route, k=k, allow_clarify=case.get("allow_clarify", True))
                        result = render_sync(branch)
                        turn.stream = _collect_stream(branch)
                    else:
                        result = execute_query(
                            ctx, k=k, allow_clarify=case.get("allow_clarify", True)
                        )
                turn.answer = str(result.get("answer") or "")
                turn.metadata = dict(result.get("metadata") or {})
                turn.footnotes = list(result.get("footnotes") or [])
                turn.citation_sources = list(result.get("citation_sources") or [])
                turn.data = result.get("data")
                turn.envelope = env.to_dict()
            except cassette_mod.CassetteMiss as exc:
                turn.error = f"cassette_miss: {exc.key}"
                run.cassette_misses.append(exc.key)
            except Exception as exc:  # a crashed case is a result, not a stopped run
                turn.error = f"{type(exc).__name__}: {exc}"
            turn.latency_s = time.perf_counter() - started
            run.turns.append(turn)
            if turn.answer:
                persist_turn(conversation_id, question, turn.answer, owner=owner)

        if client is not None and getattr(client, "misses", None):
            run.cassette_misses.extend(client.misses)

    return run
