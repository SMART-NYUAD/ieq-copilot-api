"""The spatial branch on the one ladder, and its stream contract.

``CLAUDE.md`` states the invariant these defend: there is exactly one intent ladder, and
adding an executor means writing one branch factory. A second ladder is what previously
lost the stream its citations. These tests hold ``spatial_query`` to the same contract
every other branch meets — routed once, rendered twice, identical metadata, and a stream
that always terminates.

Hermetic: the executor's fetch/compute is stubbed, so no sensor API and no LLM are touched.
"""

import asyncio
import json
import os
import sys
import unittest
from unittest.mock import patch

TEST_DIR = os.path.dirname(__file__)
SERVER_DIR = os.path.abspath(os.path.join(TEST_DIR, ".."))
if SERVER_DIR not in sys.path:
    sys.path.insert(0, SERVER_DIR)

from query_routing import query_orchestrator as qo
from query_routing.intent_classifier import IntentType
from query_routing.llm_router_planner import _fallback_plan
from query_routing.router_types import RoutePlan
from storage.conversation_context import ConversationContext


def _ctx(question="where is it hottest in the lab?"):
    return ConversationContext(
        conversation_id="c1",
        original_question=question,
        raw_block="",
        effective_question=question,
        effective_lab="smart_lab",
        routing_snippet="",
        llm_history="",
    )


def _route(intent=IntentType.SPATIAL_QUERY, **kwargs):
    params = dict(
        intent=intent, confidence=0.9, lab_name="smart_lab", time_phrase=None,
        model="test-model", fallback_used=False, metrics=["temperature"],
    )
    params.update(kwargs)
    return RoutePlan(**params)


_ANALYSIS = {
    "metric": "temperature",
    "metric_display": "temperature",
    "query_type": "extremum",
    "registration_status": "synthetic",
    "registration_synthetic": True,
    "coverage_fraction": 0.83,
    "n_sensors": 5,
    "method": "gp",
    "unit": "C",
    "room_mean": 25.6,
    "spread": 2.39,
    "wants": "max",
    "frame": {"name": "test", "source": "test", "size_m": [10.0, 15.0, 3.0], "floor_area_m2": 150.0},
    "sensors": [],
    "excluded": [],
    "capture": {},
    "grid": {"coverage_radius_m": 4.0},
    "extremum_max": {
        "value": 27.2, "std": 0.4, "position_m": [8.4, 5.9, -6.0],
        "contributors": [{"alias": "Sensor 11", "distance_m": 1.2}], "unit": "C",
    },
    "extremum_min": None,
    "extremum_of_interest": {
        "value": 27.2, "std": 0.4, "position_m": [8.4, 5.9, -6.0],
        "contributors": [{"alias": "Sensor 11", "distance_m": 1.2}], "unit": "C",
    },
    "extremum_max_region": "the south-west corner",
}

_PREPARED = {"slug": "smart_lab", "analysis": _ANALYSIS}


def _events(chunks):
    out = []
    for chunk in chunks:
        raw = str(chunk).removeprefix("data: ").strip()
        if raw:
            out.append(json.loads(raw))
    return out


def _collect(agen):
    async def _run():
        return [c async for c in agen]

    return asyncio.new_event_loop().run_until_complete(_run())


class LadderTests(unittest.TestCase):
    def test_spatial_intent_selects_the_spatial_branch(self):
        branch = qo.plan_branch(_ctx(), _route())
        self.assertEqual(branch.name, "spatial_query")
        self.assertIsNotNone(branch.prepare)
        self.assertIsNotNone(branch.run_sync)
        self.assertIsNotNone(branch.open_stream)

    def test_branch_advertises_the_splat_overlay(self):
        """The viewer contract is how the heatmap reaches the screen."""
        ui = qo.plan_branch(_ctx(), _route()).ui
        self.assertEqual(ui["viewer_type"], "splat")
        self.assertEqual(ui["overlay"], "sensor_heatmap")
        self.assertEqual(ui["mode"], "spatial")

    def test_sensor_inspection_still_routes_to_its_own_branch(self):
        """The two are neighbours; adding one must not capture the other."""
        branch = qo.plan_branch(
            _ctx("which sensor has the highest temperature?"),
            _route(intent=IntentType.SENSOR_INSPECTION),
        )
        self.assertEqual(branch.name, "sensor_inspection")

    def test_role_is_stamped_on_the_spatial_branch_like_every_other(self):
        branch = qo.plan_branch(_ctx(), _route())
        self.assertEqual(branch.role, "occupant")
        self.assertEqual(branch.role_source, "default")


class RendererParityTests(unittest.TestCase):
    def test_sync_render_carries_answer_and_render_payload(self):
        with patch(
            "query_routing.query_orchestrator.prepare_spatial_query", return_value=_PREPARED
        ), patch("executors.spatial_executor.httpx.Client", side_effect=RuntimeError("no llm")):
            result = qo.render_sync(qo.plan_branch(_ctx(), _route()))
        self.assertIn("south-west corner", result["answer"])
        self.assertEqual(result["metadata"]["executor"], "spatial_query")
        self.assertEqual(result["data"]["overlay"], "sensor_heatmap")
        self.assertEqual(result["data"]["registration_status"], "synthetic")
        self.assertFalse(result["metadata"]["llm_used"])

    def test_stream_emits_meta_update_and_always_terminates(self):
        with patch(
            "query_routing.query_orchestrator.prepare_spatial_query", return_value=_PREPARED
        ), patch("executors.spatial_executor.httpx.AsyncClient", side_effect=RuntimeError("no llm")):
            events = _events(_collect(qo.render_stream(qo.plan_branch(_ctx(), _route()))))

        kinds = [e["event"] for e in events]
        self.assertEqual(kinds[0], "meta")
        self.assertIn("meta_update", kinds)
        self.assertEqual(kinds[-1], "done")
        update = next(e for e in events if e["event"] == "meta_update")
        self.assertEqual(update["registration_status"], "synthetic")
        self.assertEqual(update["sensors_used"], 5)

    def test_stream_falls_back_to_the_deterministic_answer_when_the_llm_is_down(self):
        """A streaming executor that loses its LLM must still say something grounded."""
        with patch(
            "query_routing.query_orchestrator.prepare_spatial_query", return_value=_PREPARED
        ), patch("executors.spatial_executor.httpx.AsyncClient", side_effect=RuntimeError("no llm")):
            events = _events(_collect(qo.render_stream(qo.plan_branch(_ctx(), _route()))))
        text = "".join(e.get("text", "") for e in events if e["event"] == "token")
        self.assertIn("27.2", text)
        self.assertIn("placeholder", text.lower())

    def test_both_renderers_report_the_same_executor_and_intent(self):
        with patch(
            "query_routing.query_orchestrator.prepare_spatial_query", return_value=_PREPARED
        ), patch(
            "executors.spatial_executor.httpx.Client", side_effect=RuntimeError("no llm")
        ), patch("executors.spatial_executor.httpx.AsyncClient", side_effect=RuntimeError("no llm")):
            sync_meta = qo.render_sync(qo.plan_branch(_ctx(), _route()))["metadata"]
            events = _events(_collect(qo.render_stream(qo.plan_branch(_ctx(), _route()))))
        stream_meta = events[0]
        for key in ("executor", "intent", "lab_name", "role"):
            self.assertEqual(sync_meta[key], stream_meta[key], key)


class EmergencyFallbackTests(unittest.TestCase):
    """Regex routing is emergency-only, but it must not send a where-question elsewhere."""

    def test_where_questions_reach_the_spatial_intent(self):
        for q in (
            "where is it hottest?",
            "where is the co2 highest in the lab?",
            "which part of the room is stuffiest?",
            "which corner is coldest?",
        ):
            with self.subTest(q=q):
                self.assertEqual(_fallback_plan(q, "smart_lab").intent, IntentType.SPATIAL_QUERY)

    def test_a_device_question_still_wins_over_the_spatial_pattern(self):
        plan = _fallback_plan("which sensor has the highest temperature?", "smart_lab")
        self.assertEqual(plan.intent, IntentType.SENSOR_INSPECTION)

    def test_a_plain_status_question_is_untouched(self):
        plan = _fallback_plan("what is the temperature?", "smart_lab")
        self.assertEqual(plan.intent, IntentType.CURRENT_STATUS_DB)


if __name__ == "__main__":
    unittest.main()
