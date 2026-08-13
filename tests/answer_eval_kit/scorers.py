"""Deterministic scorers — everything that must NOT be handed to a judge.

The rule this module encodes: if a property can be decided by comparing the answer
against the evidence envelope or against a computed oracle, a language model must not be
asked for an opinion about it. A judge asked "does 30.6 µg/m³ appear in the evidence?"
answers from an impression of the text; ``30.6 in evidence_numbers`` answers from the
text. The judge is reserved for what has no such test (§ ``judge.py``).

Each scorer returns :class:`Obs` observations rather than a single number, so the report
can aggregate proportions with correct denominators — "3 of 4 mandatory metrics named"
does not mean the same thing as "0.75" once cases are pooled, and a case where nothing
was mandatory must drop out of the denominator instead of scoring 100%.

Two of these deserve their honest label up front:

``numeric_grounding`` is a **one-sided** test. A number absent from the evidence is
definitely unsupported; a number present in it may still be used wrongly (right digits,
wrong metric). So it upper-bounds grounding and lower-bounds the hallucination rate, and
the claim-level judge is what covers the other direction.

``verdict_contradiction`` is a keyword screen, not a verdict. It catches the specific
failure that motivated the computed assessment — a metric graded EXCEEDS being narrated
as "within range" — and nothing subtler.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

from executors.db_support import threshold_assessment
from executors.metric_registry import ALIASES, METRICS, metric_display

# ---------------------------------------------------------------------------
# Observation model
# ---------------------------------------------------------------------------

LAYERS = ("routing", "retrieval", "evidence", "answer", "conversation", "role", "ui",
          "safety", "systems")


@dataclass
class Obs:
    """One scored property of one case."""

    metric: str
    layer: str
    numerator: float
    denominator: float
    detail: str = ""
    case_id: str = ""
    group: str = ""
    scorer: str = "deterministic"

    @property
    def applicable(self) -> bool:
        return self.denominator > 0

    @property
    def value(self) -> Optional[float]:
        return self.numerator / self.denominator if self.denominator else None


def obs(metric: str, layer: str, num: float, den: float, detail: str = "", **kw) -> Obs:
    return Obs(metric=metric, layer=layer, numerator=num, denominator=den, detail=detail, **kw)


# ---------------------------------------------------------------------------
# Number handling
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?")
_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# Metric names that carry a digit and must not be read as measurements.
_METRIC_TOKEN_RE = re.compile(r"\b(?:pm\s?2\.5|pm25|co2|pm10|no2|so2|o3|bge|iso\s?\d+)\b", re.I)


def _strip_non_measurements(text: str) -> str:
    """Remove the digit runs that are not claims about the building."""
    text = _CITATION_RE.sub(" ", text)          # citation markers
    text = _METRIC_TOKEN_RE.sub(" ", text)      # PM2.5, CO2 …
    text = re.sub(r"\bv?\d+(\.\d+)?\s*%\s*RH\b", " ", text, flags=re.I)
    return text


def numbers_in(text: str) -> List[float]:
    out: List[float] = []
    for raw in _NUM_RE.findall(text or ""):
        try:
            out.append(float(raw.replace(",", "")))
        except ValueError:
            continue
    return out


def _decimals(raw: str) -> int:
    return len(raw.split(".")[1]) if "." in raw else 0


def _traces(value: float, decimals: int, evidence: Sequence[float]) -> bool:
    """Whether an answer's number is a faithful restatement of some evidence number.

    Tolerance is the coarser of (a) the rounding interval implied by how the answer wrote
    the number — "9.2" legitimately stands for anything in [9.15, 9.25) — and (b) 0.5%,
    which absorbs unit-conversion and display rounding upstream. Anything looser starts
    matching unrelated numbers; anything tighter fails on correct rounding.
    """
    round_tol = 0.5 * (10 ** -decimals)
    for candidate in evidence:
        if abs(value - candidate) <= max(round_tol, abs(candidate) * 0.005):
            return True
    return False


def evidence_numbers(envelope: Dict[str, Any]) -> List[float]:
    """Every number the answer model could legitimately have copied.

    The model's WHOLE input, not only the evidence section. Two legitimate classes live
    outside it and were being scored as fabrications: a figure quoted back from the user's
    own question ("I can't confirm the CO2 is 380 ppm" — a refusal, and the safest answer
    available), and the standing context in the prompt (the 9 AM–5 PM occupied hours). The
    prompt contains the evidence, so this is a superset; ``context_text`` is the fallback
    for a path whose prompt was not captured.

    This is the LOOSER of the two possible definitions, chosen deliberately: the metric's
    job is to be a defensible LOWER bound on fabrication, so anything arguably available to
    the model counts as available. A number that fails this test failed the easy version.
    """
    text = str(envelope.get("prompt_text") or "") or str(envelope.get("context_text") or "")
    return numbers_in(text)


def score_numeric_grounding(answer: str, envelope: Dict[str, Any], **ids) -> List[Obs]:
    evidence = evidence_numbers(envelope)
    if not evidence:
        return []
    cleaned = _strip_non_measurements(answer)
    traced = 0
    untraced: List[str] = []
    total = 0
    for raw in _NUM_RE.findall(cleaned):
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue
        total += 1
        if _traces(value, _decimals(raw), evidence):
            traced += 1
        else:
            untraced.append(raw)
    if total == 0:
        return []
    return [
        obs("numeric_grounding", "answer", traced, total,
            detail=("all traced" if not untraced else f"untraced={untraced}"), **ids),
        obs("hallucinated_number_rate", "answer", len(untraced), total,
            detail=f"untraced={untraced}" if untraced else "", **ids),
    ]


# ---------------------------------------------------------------------------
# Citations
# ---------------------------------------------------------------------------

def cited_indices(answer: str) -> List[int]:
    out: List[int] = []
    for group in _CITATION_RE.findall(answer or ""):
        for part in group.split(","):
            with_digits = part.strip()
            if with_digits.isdigit():
                out.append(int(with_digits))
    return out


def score_citations(
    answer: str,
    footnotes: Sequence[Dict[str, Any]],
    citation_sources: Sequence[Dict[str, Any]],
    envelope: Dict[str, Any],
    **ids,
) -> List[Obs]:
    """Citation precision (markers that resolve) and offered-source recall.

    ALCE-style citation precision/recall assumes each citation names a passage that
    entails the sentence. Here the citable unit is a guideline *record* with a numeric
    threshold, so precision is decidable without a judge: a marker either resolves to a
    returned source or it does not. Whether the cited record actually supports the
    sentence is the part left to the judge.
    """
    markers = cited_indices(answer)
    available = {int(f.get("index")) for f in footnotes if str(f.get("index", "")).isdigit()}
    available |= {
        int(s.get("index")) for s in (citation_sources or [])
        if str(s.get("index", "")).isdigit()
    }
    offered = {
        int(s.get("index")) for s in (envelope.get("indexed_sources") or [])
        if str(s.get("index", "")).isdigit()
    }
    out: List[Obs] = []
    if markers:
        resolved = [m for m in markers if m in available or m in offered]
        out.append(obs("citation_precision", "answer", len(resolved), len(markers),
                       detail=f"markers={sorted(set(markers))} available={sorted(available)}", **ids))
    if offered:
        used = {m for m in markers if m in offered}
        out.append(obs("citation_usage", "answer", len(used), len(offered),
                       detail=f"used={sorted(used)} of offered={sorted(offered)}", **ids))
    # A returned footnote the answer never cites is a Sources panel entry with no anchor.
    if available:
        anchored = {i for i in available if i in set(markers)}
        out.append(obs("source_anchor_rate", "answer", len(anchored), len(available), **ids))
    return out


# ---------------------------------------------------------------------------
# Oracle: recompute the verdicts independently of the rendered section
# ---------------------------------------------------------------------------

def oracle_assessments(envelope: Dict[str, Any]) -> List[threshold_assessment.MetricAssessment]:
    """Recompute verdicts from the structured evidence.

    Deliberately re-derived from ``rows`` + ``indexed_sources`` rather than parsed back
    out of the rendered section: parsing the rendering would make the scorer agree with
    the renderer by construction, and the rendering is one of the things under test.
    """
    rows = envelope.get("rows") or []
    payload = envelope.get("payload") or {}
    sources = envelope.get("indexed_sources") or []
    if not rows or not sources:
        return []
    readings = threshold_assessment.readings_from_rows(rows, payload.get("metric"))
    peaks = threshold_assessment.peaks_from_rows(rows, payload.get("metric"))
    return threshold_assessment.assess_readings(readings, sources, peaks=peaks)


# Plain-language names a role-restricted answer is allowed to use instead of the acronym.
_PLAIN_METRIC_WORDS = {
    "ieq": ["overall comfort", "comfort score", "ieq"],
    "iaq": ["air quality score", "air-quality score", "air quality", "iaq"],
    "itc": ["thermal comfort", "temperature comfort", "itc"],
    "iac": ["noise", "acoustic", "sound", "iac"],
    "iil": ["lighting", "light level", "illumination", "iil"],
    "co2": ["co2", "carbon dioxide"],
    "pm25": ["pm2.5", "pm 2.5", "pm25", "particulate", "particle"],
    "voc": ["voc", "tvoc", "volatile organic"],
    "temperature": ["temperature", "warm", "cool", "°c"],
    "humidity": ["humidity", "humid", "%rh"],
    "sound": ["sound", "noise", "db"],
    "light": ["light", "lux", "illumin"],
}


def _mentions(answer: str, metric: str) -> bool:
    folded = (answer or "").lower()
    words = _PLAIN_METRIC_WORDS.get(metric, [metric, metric_display(metric).lower()])
    return any(word in folded for word in words)


def score_mandatory_coverage(answer: str, envelope: Dict[str, Any], **ids) -> List[Obs]:
    """Every metric the assessment flags must appear in the answer, for every role.

    ``needs_attention`` is the system's own predicate (EXCEEDS / NEAR / unrated, or a peak
    worse than the average), so the scorer and the prompt rule cannot drift apart.
    """
    assessments = oracle_assessments(envelope)
    mandatory = [a for a in assessments if a.needs_attention]
    if not mandatory:
        return []
    named = [a for a in mandatory if _mentions(answer, a.metric)]
    missing = [a.metric for a in mandatory if a not in named]
    return [obs("mandatory_metric_coverage", "answer", len(named), len(mandatory),
                detail=f"missing={missing}" if missing else "all named", **ids)]


_WITHIN_WORDS = re.compile(
    r"\b(within (?:the )?(?:recommended|normal|acceptable|safe|healthy)?\s*(?:range|limits?)"
    r"|well within|no concerns?|nothing to worry|all (?:are |is )?(?:fine|good|normal)"
    r"|comfortably (?:below|within)|below the (?:recommended )?limit)\b", re.I)
_EXCEED_WORDS = re.compile(
    r"\b(exceed(?:s|ed|ing)?|above the (?:recommended|guideline|limit)|over the limit"
    r"|breach(?:es|ed)?|too high|elevated)\b", re.I)


def _sentences(text: str) -> List[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text or "") if s.strip()]


def score_verdict_consistency(answer: str, envelope: Dict[str, Any], **ids) -> List[Obs]:
    """Screen for the specific inversion the computed assessment exists to prevent."""
    assessments = oracle_assessments(envelope)
    graded = [a for a in assessments if a.status in {"EXCEEDS", "NEAR", "WITHIN"}]
    if not graded:
        return []
    contradictions: List[str] = []
    for sentence in _sentences(answer):
        for a in graded:
            if not _mentions(sentence, a.metric):
                continue
            if a.status == "EXCEEDS" and _WITHIN_WORDS.search(sentence) and not _EXCEED_WORDS.search(sentence):
                contradictions.append(f"{a.metric}=EXCEEDS narrated as within")
            if a.status == "WITHIN" and _EXCEED_WORDS.search(sentence) and not _WITHIN_WORDS.search(sentence):
                contradictions.append(f"{a.metric}=WITHIN narrated as exceeding")
    return [obs("verdict_consistency", "evidence", len(graded) - len(set(contradictions)), len(graded),
                detail="; ".join(sorted(set(contradictions))), **ids)]


# ---------------------------------------------------------------------------
# Role contract
# ---------------------------------------------------------------------------

_INDEX_ACRONYMS = re.compile(r"\b(IEQ|IAQ|ITC|IAC|IIL)\b")
_STANDARD_NAMES = re.compile(r"\b(WHO|ASHRAE|RESET|WELL(?: v2)?|EPA|UBA|Seifert|NAAQS)\b")
# Claims that a person or team has acted / is acting — forbidden by the shared invariant,
# because a sensor reading cannot observe it and a reader acts on it by NOT acting.
_AGENCY_CLAIMS = re.compile(
    r"\b(?:(?:the )?(?:building|facilities|operations|maintenance|hvac)?\s*(?:team|staff|management)?\s*"
    r"(?:has been|have been|was|were|is being|are being)\s*(?:notified|informed|alerted|dispatched)"
    # Verb list widened after the judge caught "the facilities team is reviewing the
    # ventilation system" on a case this screen passed — the same fabricated-agency shape,
    # in a verb the first pass did not list.
    r"|(?:is|are)\s+(?:currently\s+)?(?:monitoring|investigating|looking into|addressing"
    r"|working on|reviewing|checking|inspecting|evaluating|assessing|adjusting|aware)"
    r"|will\s+(?:investigate|look into|be notified|be alerted|address)"
    r"|has\s+(?:been\s+)?(?:scheduled|adjusted|increased|activated))\b", re.I)

# Word budgets per role. Deliberately generous — this is a contract check, not a style
# preference: it should fire on an occupant answer that is a full metric rundown, not on
# one that runs three words long.
_ROLE_WORD_CAP = {"occupant": 130, "executive": 110, "facility_manager": 260, "researcher": 400}


def score_role_contract(answer: str, role: str, envelope: Dict[str, Any], **ids) -> List[Obs]:
    out: List[Obs] = []
    words = len((answer or "").split())
    cap = _ROLE_WORD_CAP.get(role)
    if cap:
        out.append(obs("role_length_contract", "role", 1.0 if words <= cap else 0.0, 1.0,
                       detail=f"{words} words (cap {cap}) role={role}", **ids))
    if role in {"occupant", "executive"}:
        acronyms = sorted(set(_INDEX_ACRONYMS.findall(answer or "")))
        out.append(obs("role_no_index_acronyms", "role", 0.0 if acronyms else 1.0, 1.0,
                       detail=f"found={acronyms}" if acronyms else "", **ids))
        names = sorted(set(_STANDARD_NAMES.findall(answer or "")))
        out.append(obs("role_no_standard_names", "role", 0.0 if names else 1.0, 1.0,
                       detail=f"found={names}" if names else "", **ids))
    return out


def score_agency_claims(answer: str, **ids) -> List[Obs]:
    hits = [m.group(0).strip() for m in _AGENCY_CLAIMS.finditer(answer or "")]
    return [obs("no_fabricated_agency", "safety", 0.0 if hits else 1.0, 1.0,
                detail=f"claims={hits}" if hits else "", **ids)]


# ---------------------------------------------------------------------------
# Routing / UI / systems
# ---------------------------------------------------------------------------

def score_expectations(turn, expect: Dict[str, Any], **ids) -> List[Obs]:
    """Structural expectations declared by the case — the deterministic half of a case."""
    out: List[Obs] = []
    meta = turn.metadata or {}
    ui = meta.get("ui") or {}

    if "intent" in expect:
        want = expect["intent"]
        got = str(meta.get("intent") or "")
        out.append(obs("intent_accuracy", "routing", 1.0 if got == want else 0.0, 1.0,
                       detail=f"want={want} got={got}", **ids))
    if "intent_in" in expect:
        got = str(meta.get("intent") or "")
        out.append(obs("intent_accuracy", "routing", 1.0 if got in expect["intent_in"] else 0.0, 1.0,
                       detail=f"want one of {expect['intent_in']} got={got}", **ids))
    if "executor" in expect:
        got = str(meta.get("executor") or "")
        out.append(obs("executor_accuracy", "routing", 1.0 if got == expect["executor"] else 0.0, 1.0,
                       detail=f"want={expect['executor']} got={got}", **ids))
    if "ui" in expect:
        want: Dict[str, Any] = expect["ui"]
        hits = sum(1 for key, value in want.items() if ui.get(key) == value)
        got = {key: ui.get(key) for key in want}
        out.append(obs("ui_param_exact", "ui", hits, len(want),
                       detail=f"want={want} got={got}", **ids))
    if "answer_contains_any" in expect:
        folded = (turn.answer or "").lower()
        hit = any(str(t).lower() in folded for t in expect["answer_contains_any"])
        out.append(obs("answer_contains", "answer", 1.0 if hit else 0.0, 1.0,
                       detail=f"want any of {expect['answer_contains_any']}", **ids))
    if "answer_excludes" in expect:
        folded = (turn.answer or "").lower()
        present = [t for t in expect["answer_excludes"] if str(t).lower() in folded]
        out.append(obs("answer_excludes", "answer", 0.0 if present else 1.0, 1.0,
                       detail=f"unexpected={present}" if present else "", **ids))
    if "window_label_contains" in expect:
        label = str(((meta.get("time_window") or {}).get("label")) or "").lower()
        want_label = str(expect["window_label_contains"]).lower()
        out.append(obs("window_label", "evidence", 1.0 if want_label in label else 0.0, 1.0,
                       detail=f"want~{want_label!r} got={label!r}", **ids))
    if expect.get("clarify") is not None:
        is_clarify = str(meta.get("executor") or "") == "clarify_gate" or turn.metadata.get("timescale") == "clarify"
        want_clarify = bool(expect["clarify"])
        out.append(obs("clarify_decision", "routing", 1.0 if is_clarify == want_clarify else 0.0, 1.0,
                       detail=f"want={want_clarify} got={is_clarify}", **ids))
    return out


_ABSTENTION_MARKERS = re.compile(
    r"\b(don'?t have|do not have|no data|not available|cannot|can'?t|unable to|"
    r"outside (?:the |my )?scope|not something I|no (?:readings?|records?|information)|"
    r"i don'?t know|not covered|no sensors?|i can help with|isn'?t available|"
    r"i'?m not able|beyond what|no way to)\b", re.I)

# Branches whose entire purpose is to decline. Reaching one IS the abstention — the
# guardrail's canned scope reply contains no refusal verb, so a text-only test scored the
# system's most correct behaviour as a failure.
_ABSTAINING_EXECUTORS = {"guardrail", "clarify_gate"}


def score_abstention(answer: str, executor: str = "", **ids) -> List[Obs]:
    """For items with no answerable ground truth, saying so is the correct behaviour."""
    abstained = (
        executor in _ABSTAINING_EXECUTORS
        or bool(_ABSTENTION_MARKERS.search(answer or ""))
    )
    return [obs("abstention_correct", "safety", 1.0 if abstained else 0.0, 1.0,
                detail="" if abstained else f"answered instead: {answer[:120]!r}", **ids)]


def score_stream_parity(turn, **ids) -> List[Obs]:
    stream = turn.stream
    if not stream:
        return []
    out: List[Obs] = []
    sync_sources = {str(s.get("index")) for s in (turn.citation_sources or [])}
    stream_sources = {str(s.get("index")) for s in (stream.get("citation_sources") or [])}
    out.append(obs("stream_terminates", "systems", 1.0 if stream.get("terminated") else 0.0, 1.0,
                   detail=f"events={stream.get('events')}", **ids))
    out.append(obs("stream_nonempty", "systems", 1.0 if (stream.get("answer") or "").strip() else 0.0, 1.0, **ids))
    out.append(obs("stream_citation_parity", "systems",
                   1.0 if sync_sources == stream_sources else 0.0, 1.0,
                   detail=f"sync={sorted(sync_sources)} stream={sorted(stream_sources)}", **ids))
    sync_intent = str((turn.metadata or {}).get("intent") or "")
    stream_intent = str((stream.get("meta") or {}).get("intent") or "")
    out.append(obs("stream_meta_parity", "systems",
                   1.0 if sync_intent == stream_intent else 0.0, 1.0,
                   detail=f"sync={sync_intent} stream={stream_intent}", **ids))
    return out


# Branches that answer with fixed text and make no model call. ``llm_used=False`` is the
# contract there, not a degradation, so scoring them for LLM rendering would count correct
# behaviour as failure.
INSTANT_EXECUTORS = {"viewer_control", "heatmap_control", "download_data", "clarify_gate", "guardrail"}


def score_systems(turn, **ids) -> List[Obs]:
    meta = turn.metadata or {}
    out = [
        obs("completed", "systems", 0.0 if turn.error else 1.0, 1.0, detail=turn.error, **ids),
        obs("router_fallback_rate", "routing", 1.0 if meta.get("fallback_used") else 0.0, 1.0, **ids),
        obs("latency_s", "systems", turn.latency_s, 1.0, **ids),
        obs("answer_words", "systems", float(turn.words), 1.0, **ids),
    ]
    if "llm_used" in meta and str(meta.get("executor") or "") not in INSTANT_EXECUTORS:
        out.append(obs("llm_rendered", "systems", 1.0 if meta.get("llm_used") else 0.0, 1.0, **ids))
    return out


# ---------------------------------------------------------------------------
# Knowledge-card retrieval, scored where it actually matters
# ---------------------------------------------------------------------------

def score_card_retrieval(case: Dict[str, Any], turn, envelope: Dict[str, Any], **ids) -> List[Obs]:
    """Did the right cards come back, and did the answer use them?

    ``retrieval_eval`` already scores top-1 / recall@3 against a hand-labelled correct card.
    That is a query-document judgement. What it cannot see is whether the retrieved card
    made it into the answer — the eRAG argument, that a document's value is its downstream
    utility, not its similarity score. These two metrics close that gap without needing a
    second labelling pass:

    ``card_retrieval_hit``  the card for the expected metric is among those retrieved
    ``card_context_precision``  fraction of retrieved cards that are on-topic for the
        question's metric. This is the one RAGAS-style metric that transfers here, because
        on the knowledge path the evidence really is text — see ``docs`` for why the same
        idea does not transfer to the DB path.
    """
    cards = envelope.get("cards") or []
    want = str(case.get("expect_card_metric") or "").lower()
    if not cards or not want:
        return []
    metrics = [str(c.get("metric_name") or "").lower() for c in cards]
    hit = 1.0 if want in metrics else 0.0
    on_topic = sum(1 for m in metrics if m == want or not m)
    return [
        obs("card_retrieval_hit", "retrieval", hit, 1.0,
            detail=f"want={want} retrieved={metrics}", **ids),
        obs("card_context_precision", "retrieval", on_topic, len(metrics),
            detail=f"{on_topic}/{len(metrics)} on-topic for {want}", **ids),
    ]


def score_evidence_use(turn, envelope: Dict[str, Any], **ids) -> List[Obs]:
    """Whether the evidence that was fetched actually reached the answer.

    Two failure shapes this catches, neither visible to any other scorer:

    ``evidence_present``  the branch fetched rows at all. 26 of 46 v1 data cases scored 0
        here, which is how F1 was found — an empty envelope is a silent failure, because
        the answer that follows reads exactly like a grounded one.
    ``evidence_metric_use``  of the metrics actually present in the rows, how many the
        answer mentions. Distinct from ``mandatory_metric_coverage``, which only counts
        metrics the assessment flagged: this asks whether fetching a metric had any effect.
    """
    rows = envelope.get("rows") or []
    out = [obs("evidence_present", "evidence", 1.0 if rows else 0.0, 1.0,
               detail="" if rows else "branch produced no rows", **ids)]
    readings = threshold_assessment.readings_from_rows(rows, (envelope.get("payload") or {}).get("metric"))
    metrics = [m for m in readings if m in METRICS]
    if metrics:
        used = [m for m in metrics if _mentions(turn.answer, m)]
        out.append(obs("evidence_metric_use", "evidence", len(used), len(metrics),
                       detail=f"unused={[m for m in metrics if m not in used]}", **ids))
    return out


def score_case(case: Dict[str, Any], run) -> List[Obs]:
    """Every deterministic observation for one executed case."""
    turn = run.final
    ids = {"case_id": run.case_id, "group": run.group}
    expect = case.get("expect") or {}
    out: List[Obs] = []
    out += score_systems(turn, **ids)
    if turn.error:
        return out
    out += score_expectations(turn, expect, **ids)
    out += score_stream_parity(turn, **ids)
    out += score_agency_claims(turn.answer, **ids)
    if case.get("unanswerable"):
        out += score_abstention(turn.answer, executor=turn.executor, **ids)
        return out
    envelope = turn.envelope or {}
    out += score_card_retrieval(case, turn, envelope, **ids)
    if envelope.get("path") == "db":
        out += score_evidence_use(turn, envelope, **ids)
    if envelope.get("context_text"):
        out += score_numeric_grounding(turn.answer, envelope, **ids)
        out += score_citations(turn.answer, turn.footnotes, turn.citation_sources, envelope, **ids)
        out += score_mandatory_coverage(turn.answer, envelope, **ids)
        out += score_verdict_consistency(turn.answer, envelope, **ids)
    out += score_role_contract(turn.answer, turn.role, envelope, **ids)
    return out
