"""Capture the evidence envelope — the exact text the answer model was grounded in.

Scoring faithfulness needs the *evidence*, and the HTTP response does not carry it: it
returns the narrative, the citation sources and the metadata, but not the ``## Measured
Room Facts`` / ``## Threshold Assessment`` block the answer was written from. Without
that block, "is this number in the evidence?" is unanswerable and every faithfulness
metric collapses into asking a model whether the answer sounds right.

So the harness runs the pipeline in-process and wraps the one function on each executor
path that assembles that block:

    db_query_executor._build_db_context_data      → DB path
    knowledge_executor.build_knowledge_grounding  → knowledge path
    sensor_inspection_executor._build_prompt      → per-device path
    ifc_executor._build_prompt                    → building-model path

Wrapping rather than reimplementing is the point: the envelope is by construction the
same string the model received, so a scorer cannot disagree with the system about what
the evidence was. The wrappers are pure observers — they call through and return the
real result unchanged.

The DB wrapper also keeps the *structured* inputs (``payload``, ``rows``,
``indexed_sources``), which is what lets the deterministic oracle in ``oracle.py``
recompute the verdicts independently instead of parsing them back out of prose.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from unittest import mock

from executors import db_query_executor, ifc_executor, knowledge_executor, sensor_inspection_executor


@dataclass
class Envelope:
    """Everything the answer model was given, plus the structured form of it."""

    path: str = ""                                    # db | knowledge | sensor | ifc
    context_text: str = ""                            # verbatim evidence block
    # The complete string sent to the answer model: system prompt + directive + role block
    # + the evidence + the user's question. Captured because "did the model make this
    # number up?" is a question about its whole input, not only about the evidence section.
    # Two classes of number are legitimately in an answer and absent from the evidence: a
    # figure quoted back from the user's own question ("I can't confirm the CO2 is 380 ppm"),
    # and one stated in the prompt's standing context (the 9 AM–5 PM occupied hours). Both
    # were scored as fabrications until this was captured.
    prompt_text: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)
    rows: List[Dict[str, Any]] = field(default_factory=list)
    indexed_sources: List[Dict[str, Any]] = field(default_factory=list)
    cards: List[Dict[str, Any]] = field(default_factory=list)
    captured: int = 0                                 # how many times the seam fired

    @property
    def empty(self) -> bool:
        return not self.context_text

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "context_text": self.context_text,
            "prompt_text": self.prompt_text,
            "payload": self.payload,
            "rows": self.rows,
            "indexed_sources": self.indexed_sources,
            # Retrieved knowledge cards, needed by score_card_retrieval — omitting them
            # from the dict silently disabled every retrieval metric while the capture
            # itself worked fine, which is the sort of gap only a smoke run reveals.
            "cards": self.cards,
            "captured": self.captured,
        }


@contextmanager
def capture():
    """Record the evidence envelope of whatever runs inside the block."""
    env = Envelope()

    real_db = db_query_executor._build_db_context_data
    real_knowledge = knowledge_executor.build_knowledge_grounding
    real_sensor = sensor_inspection_executor._build_prompt
    real_ifc = ifc_executor._build_prompt

    def db_spy(**kwargs):
        result = real_db(**kwargs)
        env.path = "db"
        env.context_text = result
        env.payload = kwargs.get("payload") or {}
        env.rows = list(kwargs.get("rows") or [])
        env.indexed_sources = list(kwargs.get("indexed_sources") or [])
        env.cards = list(kwargs.get("knowledge_cards") or [])
        env.captured += 1
        return result

    def knowledge_spy(**kwargs):
        context_text, indexed_sources, effective = real_knowledge(**kwargs)
        env.path = "knowledge"
        env.context_text = context_text
        env.indexed_sources = list(indexed_sources or [])
        env.cards = list(kwargs.get("knowledge_cards") or [])
        live = kwargs.get("live_sensor_data")
        env.payload = live if isinstance(live, dict) else {"live_sensor_data": live}
        env.captured += 1
        return context_text, indexed_sources, effective

    def sensor_spy(question, context_text, role=None, *args, **kwargs):
        prompt = (
            real_sensor(question, context_text, role, *args, **kwargs)
            if role is not None
            else real_sensor(question, context_text, *args, **kwargs)
        )
        env.path = "sensor"
        env.context_text = context_text
        env.prompt_text = prompt        # this path assembles its own prompt, no helper to wrap
        env.captured += 1
        return prompt

    def ifc_spy(user_question, context_text, role=None, *args, **kwargs):
        prompt = (
            real_ifc(user_question, context_text, role, *args, **kwargs)
            if role is not None
            else real_ifc(user_question, context_text, *args, **kwargs)
        )
        env.path = "ifc"
        env.context_text = context_text
        env.prompt_text = prompt
        env.captured += 1
        return prompt

    def make_llm_spy(module):
        """Capture the prompt at the one call that sends it, per module.

        The DB and knowledge paths route through ``generate_ollama_text``, imported into
        each module's namespace — so the patch goes on the module attribute, not on
        ``ollama_helpers``, or the already-bound reference would slip past it.
        """
        real_generate = module.generate_ollama_text

        def spy(prompt_text, **kwargs):
            env.prompt_text = prompt_text
            return real_generate(prompt_text, **kwargs)

        return mock.patch.object(module, "generate_ollama_text", spy)

    with make_llm_spy(db_query_executor), make_llm_spy(knowledge_executor), \
         mock.patch.object(db_query_executor, "_build_db_context_data", db_spy), \
         mock.patch.object(knowledge_executor, "build_knowledge_grounding", knowledge_spy), \
         mock.patch.object(sensor_inspection_executor, "_build_prompt", sensor_spy), \
         mock.patch.object(ifc_executor, "_build_prompt", ifc_spy):
        yield env
