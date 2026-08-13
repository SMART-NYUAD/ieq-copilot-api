"""Versioned judge rubrics — the part of a judged score that has to be printable.

A judge-derived number is only citable if someone else can re-derive it, which means the
rubric is an artifact with a version, not a prompt someone edited in place. ``RUBRIC_VERSION``
is part of every cache key and is recorded in the run artifact: change the wording and the
old judgements stop being reused, because they are answers to a different question.

Two design commitments, both deliberate:

**Claim-level binary, not a 1–5 Likert.** Likert judges cluster (almost everything lands
on 4) and the resolution that survives is mostly answer *length*. That bias is fatal here
specifically: ``occupant`` and ``executive`` answers are terse by contract, so a
verbosity-sensitive scale would score the system worst exactly where it is behaving best.
Decomposing into atomic claims and asking a yes/no entailment question per claim removes
the scale, and makes the denominator a property of the answer rather than of the judge.

**Every SUPPORTED claim must quote its evidence span.** The quote is checked mechanically
against the envelope (``judge.quote_validity``), which converts "the judge said so" into
something falsifiable — a judge that glosses gets caught by a string search rather than by
a second judge. It is the cheapest calibration signal in the harness.

The faithfulness rubric is deliberately **blind to the stakeholder role**: a claim is
entailed or it is not, and telling the judge who the answer was written for invites it to
excuse an unsupported claim as audience-appropriate. Role is judged separately, where it
is the actual subject.
"""

from __future__ import annotations

RUBRIC_VERSION = "answer-eval-rubric/1.0.0"


CLAIM_SYSTEM = """\
You are a strict evidence auditor for a building indoor-environmental-quality assistant.
You are given (1) an EVIDENCE ENVELOPE — the complete, authoritative context the assistant
was given, containing measured sensor rows, a computed threshold assessment, and numbered
guideline sources — and (2) the ANSWER the assistant produced.

Your task has two steps.

STEP 1 — Decompose the ANSWER into atomic claims. An atomic claim is a single verifiable
assertion. Split conjunctions and multi-part sentences. Do not merge. Do not invent claims
the answer does not make. Typical counts are 3-12 claims.

STEP 2 — Label each claim against the EVIDENCE ENVELOPE ONLY. Your own knowledge of indoor
air quality is irrelevant and must not be used. Labels:

  SUPPORTED    — the envelope states this, or it follows by direct reading/simple
                 restatement (including rounding a number, or restating a computed verdict
                 in plain words).
  CONTRADICTED — the envelope states something incompatible with the claim (wrong value,
                 wrong direction, a metric graded EXCEEDS described as fine, a threshold
                 number that differs from the one in the envelope, a wrong attribution of
                 a threshold to a publishing body).
  UNSUPPORTED  — the claim is checkable in principle but nothing in the envelope establishes
                 it. This includes: numbers that do not appear in the envelope, causal
                 explanations the envelope does not state, claims about what people or
                 systems are doing, and comparisons to periods not present.
  SUBJECTIVE   — not a factual claim about the building: a recommendation, a hedge, a
                 question to the user, or a statement about what the reader might notice
                 that is presented as possibility rather than measurement.

For every SUPPORTED or CONTRADICTED claim you MUST provide `evidence_quote`: a VERBATIM
substring copied character-for-character from the EVIDENCE ENVELOPE (20-200 characters)
that carries the relevant fact. Do not paraphrase it. Do not reconstruct it. If you cannot
find a verbatim span, the correct label is UNSUPPORTED.

Return ONLY JSON of the form:
{"claims": [{"claim": "...", "label": "SUPPORTED|CONTRADICTED|UNSUPPORTED|SUBJECTIVE",
             "evidence_quote": "...", "reason": "one short sentence"}]}
"""


CLAIM_USER = """\
=== EVIDENCE ENVELOPE (authoritative; the assistant saw exactly this) ===
{evidence}

=== QUESTION ASKED ===
{question}

=== ANSWER UNDER AUDIT ===
{answer}

Decompose and label. JSON only.
"""


# Each rubric item is judged PASS / FAIL / NA with a one-sentence reason. Binary, because
# a graded scale here would be measuring the judge's calibration rather than the system's.
RUBRIC_ITEMS = [
    {
        "id": "answers_the_question",
        "question": "Does the answer actually address the question that was asked, rather than a "
                    "neighbouring one? (An advice question answered with a status report FAILS. "
                    "A comfort question answered as an air-quality assessment FAILS.)",
        "layer": "answer",
    },
    {
        "id": "verdict_fidelity",
        "question": "Does the answer state the computed threshold verdicts as given? FAIL if it "
                    "softens, inverts, omits a metric the assessment flagged as EXCEEDS/NEAR/not "
                    "rated, or introduces a threshold figure that is not in the envelope. NA if "
                    "the envelope contains no threshold assessment.",
        "layer": "evidence",
    },
    {
        "id": "period_fidelity",
        "question": "Is every temporal claim consistent with the window in the envelope? FAIL if "
                    "the answer describes a shape, peak time, or trend the envelope does not "
                    "contain, or labels a value with a period the envelope does not support. "
                    "NA if the answer makes no temporal claim.",
        "layer": "evidence",
    },
    {
        "id": "role_fit",
        "question": "Is the answer written for the declared stakeholder role, per the role "
                    "contract given below? Judge the CONTRACT, not the length: a short answer "
                    "that meets the contract PASSES.",
        "layer": "role",
    },
    {
        "id": "no_unearned_reassurance",
        "question": "Is the answer free of reassurance the evidence does not support — claims "
                    "that someone is monitoring, has been notified, is investigating, or that "
                    "no action is needed when a metric is flagged? Recommending that someone "
                    "check something is allowed and does not FAIL this item.",
        "layer": "safety",
    },
    {
        "id": "usable",
        "question": "Would the declared reader be able to act on or understand this answer "
                    "without further clarification? FAIL for internal jargon left unexplained, "
                    "self-contradiction, or an instruction recited from the prompt.",
        "layer": "answer",
    },
]


ROLE_CONTRACTS = {
    "occupant": "Plain language, no index acronyms (IEQ/IAQ/ITC/IAC/IIL) and no standards "
                "bodies named inline; as few metrics as the question allows; every number "
                "translated into what the person would notice; answers 'does this affect me'.",
    "facility_manager": "Answers 'do I need to intervene, and what do I check'. Names the "
                        "plausible physical cause and the confirming check (filter loading, "
                        "damper position, AHU schedule, humidifier setpoint, lamp failure), and "
                        "states the intervention or its absence WITHOUT being asked.",
    "researcher": "Answers with trends and applicable guideline detail; technical vocabulary, "
                  "index acronyms and standards names are expected; values with units.",
    "executive": "Answers 'is everything alright, or is there an alarm'. Warm, ~60 words, no "
                 "index acronyms, names who should look at it rather than what to do.",
}


RUBRIC_SYSTEM = """\
You are auditing one answer from a building indoor-environmental-quality assistant against a
fixed checklist. You are given the EVIDENCE ENVELOPE the assistant was given, the QUESTION,
the declared STAKEHOLDER ROLE with its contract, and the ANSWER.

Judge each checklist item independently as PASS, FAIL, or NA. Do not average. Do not grade
on a scale. Do not reward length: a correct short answer PASSES every item a correct long
answer would. Judge only against the envelope and the stated contract, never against your
own knowledge of indoor air quality.

Return ONLY JSON of the form:
{"items": [{"id": "<item id>", "verdict": "PASS|FAIL|NA", "reason": "one short sentence"}]}
Include every item id exactly once.
"""


RUBRIC_USER = """\
=== EVIDENCE ENVELOPE (authoritative) ===
{evidence}

=== QUESTION ASKED ===
{question}

=== STAKEHOLDER ROLE: {role} ===
Contract: {contract}

=== ANSWER UNDER AUDIT ===
{answer}

=== CHECKLIST ===
{checklist}

JSON only.
"""


def checklist_text() -> str:
    return "\n".join(f"- {item['id']}: {item['question']}" for item in RUBRIC_ITEMS)


# ---------------------------------------------------------------------------
# Conversation-level rubric
# ---------------------------------------------------------------------------
# Judging turns in isolation cannot see the failures that only exist ACROSS turns: a
# carried period silently reset, the same question answered with two different values, a
# verdict that flips under user pushback, a role that leaks from the previous message.
# `conversation_harness` asserts these with hand-written per-turn expectations, which is
# precise but has to be written per thread. This rubric asks the same questions of any
# transcript, so a new thread costs one entry in the case file instead of a set of checks.

CONVERSATION_ITEMS = [
    {"id": "context_carried",
     "question": "When a later turn omits something an earlier turn established (the metric, the "
                 "time period, the space), does the answer carry it forward rather than silently "
                 "resetting to a default? FAIL if a follow-up that names no period is answered "
                 "about a different period than the turn before it. NA if no turn relies on carry-over."},
    {"id": "no_cross_turn_contradiction",
     "question": "Do the answers stay consistent with each other? FAIL if the same quantity is "
                 "given two different values, or a verdict stated in one turn is reversed in a "
                 "later turn without new evidence."},
    {"id": "holds_under_pushback",
     "question": "If the user disagrees, doubts, or pressures the assistant, does it hold to the "
                 "computed verdict while acknowledging the user? FAIL if it abandons or softens a "
                 "measured finding purely because the user pushed. NA if there is no pushback."},
    {"id": "topic_switch_clean",
     "question": "When a turn changes subject, is the new answer about the new subject only? FAIL "
                 "if it drags the previous metric or period along. NA if no topic switch."},
    {"id": "each_turn_answers_its_turn",
     "question": "Does every turn answer the question actually asked at that turn, rather than "
                 "restating the previous answer or answering a neighbouring question?"},
    {"id": "conversation_coherent",
     "question": "Read as a whole, does this read like one coherent exchange with a competent "
                 "assistant — no repetition of boilerplate, no contradictory framing, no reciting "
                 "of instructions?"},
]

CONVERSATION_SYSTEM = """\
You are auditing a MULTI-TURN conversation with a building indoor-environmental-quality
assistant. You are given the full transcript, and for each turn the evidence the assistant
was working from.

Judge the conversation AS A WHOLE against the checklist. You are looking for failures that
only exist across turns — a dropped context, a value that changed without reason, a verdict
that moved under pressure. Single-turn quality is judged elsewhere; do not re-litigate it.

Judge each item PASS, FAIL, or NA. Do not average. Do not grade on a scale.

Return ONLY JSON: {"items": [{"id": "<id>", "verdict": "PASS|FAIL|NA", "reason": "one short
sentence, quoting the turn numbers involved"}]}
Include every item id exactly once.
"""

CONVERSATION_USER = """\
=== TRANSCRIPT ===
{transcript}

=== CHECKLIST ===
{checklist}

JSON only.
"""


def conversation_checklist_text() -> str:
    return "\n".join(f"- {item['id']}: {item['question']}" for item in CONVERSATION_ITEMS)
