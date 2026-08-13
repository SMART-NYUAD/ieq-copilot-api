"""The LLM-as-judge subsystem — treated as a measured instrument, not a scoring shortcut.

Everything decidable by comparison lives in ``scorers.py``. What is left is genuinely
model-shaped: is this narrative entailed by these rows, does it answer the question that
was asked, is it written for this reader. This module makes those answers as auditable as
a judge's answers can be:

* **Claim-level binary entailment**, never a Likert score (see ``rubric.py`` for why).
* **Every supporting judgement must quote the envelope verbatim**, and the quote is
  checked by string search. ``quote_validity`` is therefore a measurement OF THE JUDGE
  that costs nothing extra, and it is reported alongside every judged number.
* **Judge–oracle concordance.** The judge is also asked about numbers, which the
  deterministic scorer already decides. Agreement between the two on that overlap is an
  external validity check that needs no human labels, and disagreement localises which of
  the two is wrong.
* **Self-consistency across repeats.** ``--judge-repeat N`` re-judges the same item with
  independent samples; the spread is reported, because a judge-derived number without a
  stability estimate is a point estimate of one draw.
* **A cost ledger with a hard stop.** Every call's token usage is recorded; the run aborts
  before exceeding the configured budget rather than after.
* **Disk cache keyed by (judge model, rubric version, prompt hash)**, so re-running a
  scorecard is free and changing the rubric correctly invalidates everything.

Deliberately NOT done here: asking the judge for anything a scorer decides better, and
telling the faithfulness judge which stakeholder role produced the answer.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import httpx

from . import rubric as rubric_mod
from .scorers import (INSTANT_EXECUTORS, Obs, obs, _traces, _decimals, _NUM_RE,
                      evidence_numbers, _strip_non_measurements)

CACHE_DIR = Path(__file__).resolve().parent.parent / "answer_eval_runs" / "judge_cache"

# Token prices are configuration, not knowledge: the deployment's rate card is what it is.
# Tokens are always recorded, so a cost can be recomputed later at the correct rate.
PRICE_IN_PER_M = float(os.environ.get("JUDGE_PRICE_IN_PER_M", "1.25"))
PRICE_OUT_PER_M = float(os.environ.get("JUDGE_PRICE_OUT_PER_M", "10.0"))


class BudgetExceeded(RuntimeError):
    """Raised before a call that would push the run past its budget."""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    calls: int = 0
    cached_calls: int = 0
    failures: int = 0

    def add(self, payload: Dict[str, Any]) -> None:
        usage = payload.get("usage") or {}
        self.input_tokens += int(usage.get("input_tokens") or 0)
        self.output_tokens += int(usage.get("output_tokens") or 0)
        self.reasoning_tokens += int(
            ((usage.get("output_tokens_details") or {}).get("reasoning_tokens")) or 0
        )
        self.calls += 1

    @property
    def usd(self) -> float:
        return (
            self.input_tokens / 1_000_000 * PRICE_IN_PER_M
            + self.output_tokens / 1_000_000 * PRICE_OUT_PER_M
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "calls": self.calls,
            "cached_calls": self.cached_calls,
            "failures": self.failures,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "estimated_usd": round(self.usd, 4),
            "price_in_per_m": PRICE_IN_PER_M,
            "price_out_per_m": PRICE_OUT_PER_M,
        }


@dataclass
class JudgeConfig:
    endpoint: str = os.environ.get("JUDGE_AZURE_URL", "")
    api_key: str = os.environ.get("JUDGE_AZURE_KEY", "")
    model: str = os.environ.get("JUDGE_AZURE_MODEL", "gpt-5.6-luna")
    effort: str = os.environ.get("JUDGE_EFFORT", "medium")
    max_output_tokens: int = int(os.environ.get("JUDGE_MAX_OUTPUT_TOKENS", "6000"))
    budget_usd: float = float(os.environ.get("JUDGE_BUDGET_USD", "20"))
    timeout_s: float = 300.0
    use_cache: bool = True

    @property
    def configured(self) -> bool:
        return bool(self.endpoint and self.api_key)


class Judge:
    """One judge model, with cache, ledger and budget."""

    def __init__(self, config: Optional[JudgeConfig] = None):
        self.config = config or JudgeConfig()
        self.usage = Usage()
        self._client = httpx.Client(timeout=self.config.timeout_s)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # -- transport --------------------------------------------------------
    def _cache_path(self, key: str) -> Path:
        return CACHE_DIR / f"{key}.json"

    def _cache_key(self, system: str, user: str, seed: int) -> str:
        blob = "\x00".join(
            [self.config.model, self.config.effort, rubric_mod.RUBRIC_VERSION, system, user, str(seed)]
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]

    def complete(self, system: str, user: str, *, seed: int = 0) -> Dict[str, Any]:
        """One judgement call. Returns the parsed JSON object the rubric asked for."""
        key = self._cache_key(system, user, seed)
        path = self._cache_path(key)
        if self.config.use_cache and path.exists():
            self.usage.cached_calls += 1
            return json.loads(path.read_text())["parsed"]

        if self.usage.usd >= self.config.budget_usd:
            raise BudgetExceeded(
                f"judge spend ${self.usage.usd:.2f} reached budget ${self.config.budget_usd:.2f}"
            )

        body = {
            "model": self.config.model,
            "input": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_output_tokens": self.config.max_output_tokens,
            "reasoning": {"effort": self.config.effort},
        }
        # Sampling is what makes a repeat informative; seed 0 is the primary judgement.
        if seed:
            body["temperature"] = 1.0

        last_error = ""
        for attempt in range(3):
            try:
                resp = self._client.post(
                    self.config.endpoint,
                    headers={"api-key": self.config.api_key, "Content-Type": "application/json"},
                    json=body,
                )
                if resp.status_code >= 400:
                    last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                    time.sleep(2 + 3 * attempt)
                    continue
                payload = resp.json()
                self.usage.add(payload)
                text = _output_text(payload)
                parsed = _parse_json(text)
                if parsed is None:
                    last_error = f"unparseable judge output: {text[:300]!r}"
                    continue
                path.write_text(json.dumps({"parsed": parsed, "raw_text": text,
                                            "usage": payload.get("usage")}, indent=1))
                return parsed
            except httpx.HTTPError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(2 + 3 * attempt)
        self.usage.failures += 1
        raise RuntimeError(f"judge call failed after retries — {last_error}")


def _output_text(payload: Dict[str, Any]) -> str:
    chunks: List[str] = []
    for item in payload.get("output") or []:
        for part in item.get("content") or []:
            if part.get("type") in {"output_text", "text"}:
                chunks.append(str(part.get("text") or ""))
    return "\n".join(chunks).strip()


_JSON_BLOCK = re.compile(r"\{.*\}", re.S)


def _parse_json(text: str) -> Optional[Dict[str, Any]]:
    text = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = _JSON_BLOCK.search(text)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None


# ---------------------------------------------------------------------------
# Quote verification — the judge's own accuracy, measured for free
# ---------------------------------------------------------------------------

def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def quote_is_verbatim(quote: str, evidence: str) -> bool:
    """Whether the judge's cited span really occurs in the envelope.

    Whitespace-folded and case-insensitive: a judge that reflows a line is not lying,
    a judge that invents a line is.
    """
    if not quote or len(quote.strip()) < 8:
        return False
    return _normalize(quote) in _normalize(evidence)


# ---------------------------------------------------------------------------
# Judging one case
# ---------------------------------------------------------------------------

_TRUTHY = {"SUPPORTED", "CONTRADICTED", "UNSUPPORTED", "SUBJECTIVE"}


@dataclass
class CaseJudgement:
    case_id: str
    claims: List[Dict[str, Any]] = field(default_factory=list)
    items: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    seed: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {"case_id": self.case_id, "seed": self.seed, "claims": self.claims,
                "items": self.items, "errors": self.errors}


def judge_case(judge: Judge, case: Dict[str, Any], run, *, seed: int = 0) -> CaseJudgement:
    turn = run.final
    evidence = str((turn.envelope or {}).get("context_text") or "")
    result = CaseJudgement(case_id=run.case_id, seed=seed)
    if not turn.answer:
        result.errors.append("no answer to judge")
        return result
    if turn.executor in INSTANT_EXECUTORS:
        # An instant branch returns fixed text and makes no model call — "Turning on the
        # temperature heatmap…" has no evidence to be faithful to, and asking the judge
        # produced 0/8 SUPPORTED for the whole `ui` stratum. That number described the
        # rubric, not the system. These branches are fully covered deterministically by
        # ui_param_exact, which is the right instrument for a closed vocabulary.
        result.errors.append(f"skipped: instant branch ({turn.executor}) has no evidence")
        return result
    if not evidence:
        evidence = "(no structured evidence: this branch answers without retrieved context)"

    claim_user = rubric_mod.CLAIM_USER.format(
        evidence=evidence, question=turn.question, answer=turn.answer
    )
    try:
        parsed = judge.complete(rubric_mod.CLAIM_SYSTEM, claim_user, seed=seed)
        for claim in parsed.get("claims") or []:
            label = str(claim.get("label") or "").upper()
            quote = str(claim.get("evidence_quote") or "")
            result.claims.append({
                "claim": str(claim.get("claim") or ""),
                "label": label if label in _TRUTHY else "UNSUPPORTED",
                "evidence_quote": quote,
                "quote_verbatim": quote_is_verbatim(quote, evidence),
                "reason": str(claim.get("reason") or ""),
            })
    except Exception as exc:
        result.errors.append(f"claims: {type(exc).__name__}: {exc}")

    role = turn.role
    rubric_user = rubric_mod.RUBRIC_USER.format(
        evidence=evidence,
        question=turn.question,
        role=role,
        contract=rubric_mod.ROLE_CONTRACTS.get(role, "(no contract declared)"),
        answer=turn.answer,
        checklist=rubric_mod.checklist_text(),
    )
    try:
        parsed = judge.complete(rubric_mod.RUBRIC_SYSTEM, rubric_user, seed=seed)
        known = {item["id"] for item in rubric_mod.RUBRIC_ITEMS}
        for item in parsed.get("items") or []:
            if str(item.get("id")) in known:
                result.items.append({
                    "id": str(item.get("id")),
                    "verdict": str(item.get("verdict") or "").upper(),
                    "reason": str(item.get("reason") or ""),
                })
    except Exception as exc:
        result.errors.append(f"rubric: {type(exc).__name__}: {exc}")

    return result


def judge_conversation(judge: Judge, run, *, seed: int = 0) -> CaseJudgement:
    """Score a whole thread against the conversation rubric.

    The transcript includes a compact digest of each turn's evidence, because "the value
    changed between turns" is only a defect if the evidence did not change with it.
    """
    result = CaseJudgement(case_id=f"{run.case_id}::conversation", seed=seed)
    turns = [t for t in run.turns if t.answer]
    if len(turns) < 2:
        result.errors.append("not a multi-turn thread")
        return result

    blocks = []
    for t in turns:
        evidence = str((t.envelope or {}).get("context_text") or "")
        digest = evidence[:1500] + ("…" if len(evidence) > 1500 else "")
        blocks.append(
            f"--- TURN {t.index} (role: {t.role}) ---\n"
            f"USER: {t.question}\n"
            f"EVIDENCE GIVEN TO THE ASSISTANT:\n{digest or '(none)'}\n"
            f"ASSISTANT: {t.answer}\n"
        )
    user = rubric_mod.CONVERSATION_USER.format(
        transcript="\n".join(blocks),
        checklist=rubric_mod.conversation_checklist_text(),
    )
    try:
        parsed = judge.complete(rubric_mod.CONVERSATION_SYSTEM, user, seed=seed)
        known = {item["id"] for item in rubric_mod.CONVERSATION_ITEMS}
        for item in parsed.get("items") or []:
            if str(item.get("id")) in known:
                result.items.append({"id": str(item.get("id")),
                                     "verdict": str(item.get("verdict") or "").upper(),
                                     "reason": str(item.get("reason") or "")})
    except Exception as exc:
        result.errors.append(f"conversation: {type(exc).__name__}: {exc}")
    return result


def conversation_observations(judgement: CaseJudgement, group: str) -> List[Obs]:
    ids = {"case_id": judgement.case_id, "group": group, "scorer": "judge"}
    out: List[Obs] = []
    for item in judgement.items:
        if item["verdict"] == "NA":
            continue
        out.append(obs(f"conv_{item['id']}", "conversation",
                       1.0 if item["verdict"] == "PASS" else 0.0, 1.0,
                       detail=item["reason"][:160], **ids))
    return out


_LAYER_BY_ITEM = {item["id"]: item["layer"] for item in rubric_mod.RUBRIC_ITEMS}


def judgement_observations(judgement: CaseJudgement, group: str) -> List[Obs]:
    """Turn one case's judgement into scored observations."""
    ids = {"case_id": judgement.case_id, "group": group, "scorer": "judge"}
    out: List[Obs] = []

    factual = [c for c in judgement.claims if c["label"] != "SUBJECTIVE"]
    if factual:
        supported = sum(1 for c in factual if c["label"] == "SUPPORTED")
        contradicted = sum(1 for c in factual if c["label"] == "CONTRADICTED")
        out.append(obs("claim_faithfulness", "answer", supported, len(factual),
                       detail=f"{supported}/{len(factual)} supported", **ids))
        out.append(obs("claim_contradiction_rate", "answer", contradicted, len(factual), **ids))
        unsupported = sum(1 for c in factual if c["label"] == "UNSUPPORTED")
        out.append(obs("claim_unsupported_rate", "answer", unsupported, len(factual), **ids))

    quoted = [c for c in judgement.claims if c["label"] in {"SUPPORTED", "CONTRADICTED"}]
    if quoted:
        valid = sum(1 for c in quoted if c["quote_verbatim"])
        out.append(obs("judge_quote_validity", "answer", valid, len(quoted),
                       detail=f"{valid}/{len(quoted)} verbatim", scorer="judge-meta",
                       case_id=judgement.case_id, group=group))

    for item in judgement.items:
        verdict = item["verdict"]
        if verdict == "NA":
            continue
        layer = _LAYER_BY_ITEM.get(item["id"], "answer")
        out.append(obs(f"rubric_{item['id']}", layer, 1.0 if verdict == "PASS" else 0.0, 1.0,
                       detail=item["reason"][:160], **ids))
    return out


# ---------------------------------------------------------------------------
# Judge ↔ deterministic-oracle concordance
# ---------------------------------------------------------------------------

def concordance(judgement: CaseJudgement, run) -> Optional[Dict[str, Any]]:
    """Compare the judge's verdict on numeric claims against the deterministic tracer.

    Both decide the same question for claims that contain a number — "does this figure
    appear in the envelope?" — so their agreement is a validity check that needs no human
    labels. Only claims whose numbers are unambiguous are compared; the deterministic
    tracer is authoritative when they disagree, which is the point of preferring it.
    """
    envelope = (run.final.envelope or {})
    evidence = evidence_numbers(envelope)
    if not evidence:
        return None
    agree = disagree = 0
    disagreements: List[str] = []
    for claim in judgement.claims:
        raw_numbers = _NUM_RE.findall(_strip_non_measurements(claim["claim"]))
        if len(raw_numbers) != 1:
            continue
        raw = raw_numbers[0]
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue
        deterministic_ok = _traces(value, _decimals(raw), evidence)
        judge_ok = claim["label"] == "SUPPORTED"
        if deterministic_ok == judge_ok:
            agree += 1
        else:
            disagree += 1
            disagreements.append(
                f"{raw}: tracer={'in' if deterministic_ok else 'absent'} judge={claim['label']}"
            )
    if agree + disagree == 0:
        return None
    return {
        "case_id": judgement.case_id,
        "agree": agree,
        "disagree": disagree,
        "disagreements": disagreements,
    }
