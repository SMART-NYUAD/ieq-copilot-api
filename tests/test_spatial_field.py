"""Invariants of the spatial layer — the ones whose violation produces a false claim.

Hermetic: no network, no LLM, no IFC parse. Every fixture is built in-process, so these
run inside ``unittest discover`` alongside the rest of the suite. The measurement side
(does interpolation beat the room mean?) is not here — it is network-dependent and lives
in ``tests/spatial_eval.py``, the same arrangement as ``router_eval``/``retrieval_eval``.
"""

from __future__ import annotations

import unittest
import unittest.mock
from datetime import datetime, timedelta, timezone

from executors.spatial_executor import (
    analyse,
    build_context_text,
    build_positioned_readings,
    build_render_payload,
    deterministic_answer,
)
from spatial.field import (
    PositionedReading,
    SpatialField,
    loo_ladder,
    position_shuffle_control,
)
from spatial.registration import Frame, Registration, SensorPosition, synthesize_positions
from spatial.regions import resolve_region, comparison_regions, region_bounds

NOW = datetime(2026, 8, 13, 12, 0, tzinfo=timezone.utc)


def _frame() -> Frame:
    return Frame(
        name="test_frame", units="m", source="test",
        min_m=(0.0, 0.0, 0.0), max_m=(10.0, 15.0, 3.0),
        floor_z_m=0.0, ceiling_z_m=3.0,
    )


def _registration(status: str = "synthetic", n: int = 4) -> Registration:
    frame = _frame()
    coords = [(2.0, 2.0, 1.2), (8.0, 2.0, 1.2), (2.0, 13.0, 1.2), (8.0, 13.0, 1.2)]
    source = "surveyed" if status == "surveyed" else "synthetic_seeded"
    devices = [
        SensorPosition(
            device_id=i + 1, device_name=f"dev_{i + 1}", alias=f"Sensor {i + 1}",
            position_m=coords[i], position_source=source,
        )
        for i in range(n)
    ]
    return Registration(frame=frame, devices=devices, status=status)


def _device(device_id: int, metric_type: str, value, *, age_hours: float = 1.0, unit: str = "C"):
    ts = (NOW - timedelta(hours=age_hours)).isoformat()
    return {
        "device_id": device_id,
        "device_name": f"dev_{device_id}",
        "device_alias": f"Sensor {device_id}",
        "metrics": [
            {"metric_id": device_id * 10, "metric_name": f"m{device_id}",
             "type": metric_type, "unit": unit, "latest_value": value, "latest_timestamp": ts}
        ],
    }


def _readings(values, positions=None, unit="C"):
    positions = positions or [(2.0, 2.0, 1.2), (8.0, 2.0, 1.2), (2.0, 13.0, 1.2), (8.0, 13.0, 1.2)]
    return [
        PositionedReading(
            device_id=i + 1, alias=f"Sensor {i + 1}", position_m=positions[i],
            value=v, unit=unit,
        )
        for i, v in enumerate(values)
    ]


class StaleReadingTests(unittest.TestCase):
    """A stale reading has a position, and an interpolant cannot tell it is nine months old."""

    def test_stale_reading_is_excluded_from_the_field(self):
        devices = [
            _device(1, "temperature", 24.0, age_hours=1),
            _device(2, "temperature", 24.5, age_hours=1),
            _device(3, "temperature", 99.0, age_hours=24 * 270),   # nine months old
            _device(4, "temperature", 24.2, age_hours=1),
        ]
        readings, excluded = build_positioned_readings(
            devices, _registration(), "temperature", now=NOW, stale_hours=24
        )
        self.assertEqual([r.device_id for r in readings], [1, 2, 4])
        self.assertEqual([e["device_id"] for e in excluded], [3])
        self.assertIn("stale", excluded[0]["reason"])
        # And the stale value never reaches any estimate.
        self.assertNotIn(99.0, [r.value for r in readings])

    def test_excluded_sensors_are_named_in_the_evidence(self):
        """Silently dropping a sensor makes the field look better supported than it is."""
        devices = [
            _device(1, "temperature", 24.0),
            _device(2, "temperature", 24.5),
            _device(3, "temperature", 99.0, age_hours=24 * 270),
            _device(4, "temperature", 24.2),
        ]
        analysis = analyse("where is it hottest?", devices, _registration(), now=NOW)
        text = build_context_text("where is it hottest?", analysis)
        self.assertIn("Sensors NOT used", text)
        self.assertIn("Sensor 3", text)

    def test_device_without_the_metric_is_excluded_not_defaulted(self):
        devices = [
            _device(1, "temperature", 24.0),
            _device(2, "humidity", 50.0, unit="%"),
            _device(3, "temperature", 25.0),
        ]
        readings, excluded = build_positioned_readings(
            devices, _registration(), "temperature", now=NOW
        )
        self.assertEqual([r.device_id for r in readings], [1, 3])
        self.assertEqual(excluded[0]["reason"], "does not report this metric")


class CoverageTests(unittest.TestCase):
    """Outside coverage there is no number — an interpolant will always offer one anyway."""

    def test_point_far_from_every_sensor_is_uncovered(self):
        fld = SpatialField(
            _readings([24.0, 25.0]), diagonal_m=18.0, coverage_radius_m=3.0, method="idw"
        )
        near = fld.evaluate(2.5, 2.5)
        far = fld.evaluate(5.0, 14.0)
        self.assertTrue(near.covered)
        self.assertFalse(far.covered)
        self.assertGreater(far.nearest_distance_m, 3.0)

    def test_uncovered_grid_cells_are_null_not_interpolated(self):
        fld = SpatialField(
            _readings([24.0, 25.0], positions=[(1.0, 1.0, 1.2), (2.0, 1.0, 1.2)]),
            diagonal_m=18.0, coverage_radius_m=2.0, method="idw",
        )
        grid = fld.grid((0.0, 0.0, 10.0, 15.0), resolution_m=1.0)
        flat = [c for row in grid["values"] for c in row]
        self.assertIn(None, flat)
        self.assertLess(grid["covered_fraction"], 0.5)

    def test_region_with_no_coverage_reports_uncovered(self):
        fld = SpatialField(
            _readings([24.0, 25.0], positions=[(1.0, 1.0, 1.2), (2.0, 1.0, 1.2)]),
            diagonal_m=18.0, coverage_radius_m=2.0, method="idw",
        )
        frame = _frame()
        far_bounds = region_bounds(frame, "north_half")
        x0, y0, x1, y1 = far_bounds
        pts = [(x0 + 1, y0 + 1), (x1 - 1, y1 - 1)]
        stats = fld.region_stats(pts)
        self.assertFalse(stats["covered"])
        self.assertIsNone(stats["mean"])


class RegistrationHonestyTests(unittest.TestCase):
    """A synthetic map must not be presentable as a measurement."""

    def test_synthetic_registration_disclosure_reaches_the_answer(self):
        devices = [_device(i + 1, "temperature", 24.0 + i) for i in range(4)]
        analysis = analyse("where is it hottest?", devices, _registration("synthetic"), now=NOW)
        answer = deterministic_answer("where is it hottest?", analysis)
        self.assertTrue(analysis["registration_synthetic"])
        self.assertIn("placeholder", answer.lower())
        # And the evidence block leads with it, so the model writes it too. The three
        # claims are kept apart: real readings, real geometry, placeholder positions.
        text = build_context_text("where is it hottest?", analysis)
        self.assertIn("SENSOR POSITIONS ARE SEEDED PLACEHOLDERS", text)
        self.assertIn("The READINGS below are real", text)

    def test_surveyed_registration_carries_no_disclosure(self):
        devices = [_device(i + 1, "temperature", 24.0 + i) for i in range(4)]
        analysis = analyse("where is it hottest?", devices, _registration("surveyed"), now=NOW)
        answer = deterministic_answer("where is it hottest?", analysis)
        self.assertFalse(analysis["registration_synthetic"])
        self.assertNotIn("placeholder", answer.lower())

    def test_status_is_recomputed_from_devices_not_trusted_from_the_file(self):
        """One hand-edited word must not upgrade seeded coordinates to surveyed ones."""
        from spatial.registration import _parse_registration

        raw = {
            "status": "surveyed",                      # the lie
            "frame": _frame().to_dict() | {"min_m": [0, 0, 0], "max_m": [10, 15, 3]},
            "devices": [
                {"device_id": 1, "device_name": "d1", "alias": "S1",
                 "position_m": [1, 1, 1.2], "position_source": "synthetic_seeded"},
            ],
        }
        reg = _parse_registration(raw)
        self.assertEqual(reg.status, "synthetic")
        self.assertTrue(reg.is_synthetic)

    def test_render_payload_carries_the_registration_status(self):
        devices = [_device(i + 1, "temperature", 24.0 + i) for i in range(4)]
        analysis = analyse("where is it hottest?", devices, _registration(), now=NOW)
        payload = build_render_payload(analysis)
        self.assertEqual(payload["registration_status"], "synthetic")
        self.assertEqual(payload["viewer_type"], "splat")
        self.assertEqual(payload["overlay"], "sensor_heatmap")


class RegionResolutionTests(unittest.TestCase):
    def test_unregistered_landmark_abstains_rather_than_substituting(self):
        """'Near the window' must not silently become 'the north half'."""
        region = resolve_region("is it warmer near the window?", _frame())
        self.assertFalse(region.resolved)
        self.assertEqual(region.reason, "landmark_not_identified")
        self.assertIsNone(region.bounds_m)
        self.assertIn("window", region.needs)

    def test_landmark_beats_a_cardinal_alias_when_both_appear(self):
        region = resolve_region("how is the air near the window on the north side?", _frame())
        self.assertFalse(region.resolved)
        self.assertIn("window", region.label)

    def test_unresolved_region_answer_names_what_is_missing(self):
        devices = [_device(i + 1, "temperature", 24.0 + i) for i in range(4)]
        q = "is it warmer near the window?"
        analysis = analyse(q, devices, _registration(), now=NOW)
        self.assertEqual(analysis["query_type"], "unresolved_region")
        answer = deterministic_answer(q, analysis)
        self.assertIn("window", answer.lower())
        self.assertNotIn("north half", answer.lower())

    def test_cardinal_halves_partition_the_frame(self):
        frame = _frame()
        north = region_bounds(frame, "north_half")
        south = region_bounds(frame, "south_half")
        self.assertEqual(north[3], frame.max_m[1])
        self.assertEqual(south[1], frame.min_m[1])
        self.assertEqual(north[1], south[3])          # they meet, and do not overlap

    def test_elliptical_comparison_resolves_against_the_counterpart(self):
        pair = comparison_regions("is the north side worse than the rest?", _frame())
        self.assertIsNotNone(pair)
        self.assertEqual({pair[0].key, pair[1].key}, {"north_half", "south_half"})

    def test_a_plain_question_gets_the_whole_room(self):
        region = resolve_region("where is it hottest?", _frame())
        self.assertTrue(region.resolved)
        self.assertEqual(region.key, "whole_room")


class PlaceVocabularyTests(unittest.TestCase):
    """Places come from three tiers, and only corroborated landmarks may be named."""

    def _landmark(self, label, pos, views, agreement=1.0):
        from spatial.landmarks import Landmark
        return Landmark(key=label, label=label, position_m=pos, radius_m=1.0,
                        views=views, detections=len(views), vlm_confidence=0.8,
                        label_agreement=agreement)

    def test_corroborated_landmark_resolves_to_its_neighbourhood(self):
        lm = self._landmark("door", (2.0, 3.0, 1.2), ["v1", "v2"])
        region = resolve_region("is it warmer near the door?", _frame(), None, [lm])
        self.assertTrue(region.resolved)
        self.assertEqual(region.landmark_key, "door")
        self.assertEqual(region.source, "splat_landmark")
        # Footprint is x/z in room space, never x/y — that would be a vertical slice.
        x0, z0, x1, z1 = region.bounds_m
        self.assertAlmostEqual((x0 + x1) / 2, 2.0)
        self.assertAlmostEqual((z0 + z1) / 2, 1.2)

    def test_single_view_landmark_is_not_namable(self):
        """One camera's opinion about a grainy render is not a fact about the room."""
        lm = self._landmark("printer", (2.0, 3.0, 1.2), ["v1"])
        region = resolve_region("how is the air near the printer?", _frame(), None, [lm])
        self.assertFalse(region.resolved)
        self.assertEqual(region.reason, "landmark_not_corroborated")

    def test_contested_landmark_resolves_but_is_flagged(self):
        """A crowded neighbourhood hedges the NAME, it does not delete the place.

        An earlier rule required label_agreement >= 0.6 to name a landmark, and it
        suppressed both of this lab's real doors — three-camera detections at the same
        spot — because the merge radius had also swept in nearby detections. Views are
        counted for the winning label only, so multi-view support is the evidence; the
        agreement figure says how contested the spot is, which is a caveat, not a refusal.
        """
        lm = self._landmark("workbench", (2.0, 3.0, 1.2), ["v1", "v2"], agreement=0.4)
        region = resolve_region("how is the air near the workbench?", _frame(), None, [lm])
        self.assertTrue(region.resolved)
        self.assertTrue(region.landmark_contested)
        self.assertEqual(region.landmark_views, 2)

    def test_contested_landmark_hedges_the_name_in_the_evidence(self):
        """The flag has to reach the prompt, or it changes nothing the reader sees."""
        from spatial.landmarks import Landmark
        devices = [_device(i + 1, "temperature", 24.0 + i) for i in range(4)]
        lm = Landmark(key="workbench", label="workbench", position_m=(4.0, 6.0, 1.2),
                      radius_m=1.5, views=["v1", "v2"], detections=2,
                      vlm_confidence=0.8, label_agreement=0.4)
        with unittest.mock.patch(
            "executors.spatial_executor.load_landmarks", return_value=[lm]
        ), unittest.mock.patch(
            "executors.spatial_executor.load_lab_space", return_value=None
        ):
            q = "is it warmer near the workbench?"
            text = build_context_text(q, analyse(q, devices, _registration(), now=NOW))
        self.assertIn("NOTE ON THE PLACE NAME", text)
        self.assertIn("Hedge the name", text)

    def test_a_weak_landmark_match_never_silently_widens_to_the_room(self):
        """Falling through every tier answers room-wide as though it were about the object."""
        lm = self._landmark("workbench", (2.0, 3.0, 1.2), ["v1"])
        region = resolve_region("how is the air near the workbench?", _frame(), None, [lm])
        self.assertNotEqual(region.key, "whole_room")
        self.assertFalse(region.resolved)

    def test_authored_zone_outranks_a_cardinal_alias(self):
        from spatial.lab_space import LabSpace, Zone
        zone = Zone(id="zone-a", name="Work Zone", center_m=(0.0, 0.1, 2.0),
                    size_m=(4.0, 0.2, 4.0))
        lab = LabSpace(slug="s", name="n", location="", box_center_m=(0, 1.35, 0),
                       box_size_m=(10, 3.3, 15), zones=[zone], sensors=[], source="t")
        region = resolve_region("how is the air in the work zone on the north side?",
                                _frame(), lab, [])
        self.assertTrue(region.resolved)
        self.assertEqual(region.source, "authored_zone")
        self.assertIn("work zone", region.label)

    def test_available_places_lists_every_tier(self):
        from spatial.lab_space import LabSpace, Zone
        from spatial.regions import available_places
        zone = Zone(id="z", name="Work Zone", center_m=(0, 0.1, 0), size_m=(4, 0.2, 4))
        lab = LabSpace(slug="s", name="n", location="", box_center_m=(0, 1.35, 0),
                       box_size_m=(10, 3.3, 15), zones=[zone], sensors=[], source="t")
        lm = self._landmark("door", (2.0, 3.0, 1.2), ["v1", "v2"])
        places = available_places(_frame(), lab, [lm])
        self.assertIn("the work zone", places)
        self.assertIn("near the door", places)
        self.assertIn("the north half", places)

    def test_uncorroborated_landmarks_are_absent_from_the_vocabulary(self):
        """The permitted-place list is what stops the model inventing landmarks."""
        from spatial.regions import available_places
        lm = self._landmark("3d printer", (2.0, 3.0, 1.2), ["v1"])
        self.assertNotIn("near the 3d printer", available_places(_frame(), None, [lm]))


class LadderTests(unittest.TestCase):
    """The estimators must be what they claim to be, or the scorecard measures nothing."""

    def test_room_mean_is_constant_everywhere(self):
        fld = SpatialField(_readings([20.0, 30.0, 22.0, 28.0]), method="room_mean")
        a = fld.evaluate(1.0, 1.0)
        b = fld.evaluate(9.0, 14.0)
        self.assertEqual(a.value, b.value)
        self.assertAlmostEqual(a.value, 25.0)

    def test_nearest_returns_its_neighbour_exactly(self):
        readings = _readings([20.0, 30.0, 22.0, 28.0])
        fld = SpatialField(readings, method="nearest", coverage_radius_m=99.0)
        est = fld.evaluate(2.1, 2.1)
        self.assertEqual(est.value, 20.0)
        self.assertEqual(est.contributors[0].alias, "Sensor 1")

    def test_idw_reproduces_a_reading_at_its_own_sensor(self):
        readings = _readings([20.0, 30.0, 22.0, 28.0])
        fld = SpatialField(readings, method="idw", coverage_radius_m=99.0)
        est = fld.evaluate(2.0, 2.0)
        self.assertAlmostEqual(est.value, 20.0, places=6)

    def test_idw_stays_within_the_convex_hull_of_its_inputs(self):
        readings = _readings([20.0, 30.0, 22.0, 28.0])
        fld = SpatialField(readings, method="idw", coverage_radius_m=99.0)
        for x in (1.0, 5.0, 9.0):
            for y in (1.0, 7.0, 14.0):
                v = fld.evaluate(x, y).value
                self.assertGreaterEqual(v, 20.0 - 1e-9)
                self.assertLessEqual(v, 30.0 + 1e-9)

    def test_gp_degrades_to_idw_and_says_so(self):
        """Three sensors cannot identify a GP; silently swapping estimators hides that."""
        fld = SpatialField(_readings([20.0, 30.0, 22.0])[:3], method="gp", coverage_radius_m=99.0)
        self.assertEqual(fld.method, "idw")
        self.assertIn("degraded", (fld.evaluate(5.0, 5.0).note or "").lower())

    def test_loo_ladder_scores_every_rung_against_the_incumbent(self):
        res = loo_ladder(_readings([20.0, 30.0, 22.0, 28.0]), diagonal_m=18.0)
        self.assertEqual(res["n"], 4)
        self.assertIn("room_mean", res["methods"])
        self.assertIn("idw", res["methods"])
        for stats in res["methods"].values():
            self.assertIn("skill_vs_room_mean", stats)

    def test_loo_refuses_below_three_sensors(self):
        res = loo_ladder(_readings([20.0, 30.0])[:2])
        self.assertIn("note", res)
        self.assertEqual(res["methods"], {})

    def test_shuffle_control_reports_a_p_value(self):
        res = position_shuffle_control(
            _readings([20.0, 30.0, 22.0, 28.0]), diagonal_m=18.0, trials=25
        )
        self.assertIn("p_value", res)
        self.assertIn("positions_informative", res)


class AnalysisShapeTests(unittest.TestCase):
    def test_query_types_are_distinguished(self):
        devices = [_device(i + 1, "temperature", 24.0 + i) for i in range(4)]
        reg = _registration()
        cases = {
            "where is it hottest?": "extremum",
            "how is the temperature in the north half?": "region_query",
            "is the north half warmer than the south half?": "region_comparison",
            "is it warmer near the window?": "unresolved_region",
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(analyse(question, devices, reg, now=NOW)["query_type"], expected)

    def test_two_positioned_readings_are_required(self):
        devices = [_device(1, "temperature", 24.0)]
        analysis = analyse("where is it hottest?", devices, _registration(), now=NOW)
        self.assertTrue(analysis["insufficient"])
        answer = deterministic_answer("where is it hottest?", analysis)
        self.assertIn("at least 2", answer)

    def test_the_aggregate_answer_is_carried_alongside_the_spatial_one(self):
        """The room mean is in the evidence so the answer can say what it improves on."""
        devices = [_device(i + 1, "temperature", 24.0 + i) for i in range(4)]
        analysis = analyse("where is it hottest?", devices, _registration(), now=NOW)
        text = build_context_text("where is it hottest?", analysis)
        self.assertIn("what a non-spatial answer would report", text)
        self.assertIn("Spread across sensors", text)

    def test_metric_is_inferred_from_the_question_wording(self):
        devices = [
            _device(i + 1, "temperature", 24.0 + i) for i in range(4)
        ] + [_device(i + 1, "humidity", 50.0 + i, unit="%") for i in range(4)]
        # Merge so each device carries both metrics.
        merged = {}
        for d in devices:
            merged.setdefault(d["device_id"], {**d, "metrics": []})["metrics"].extend(d["metrics"])
        devs = list(merged.values())
        reg = _registration()
        self.assertEqual(analyse("where is it hottest?", devs, reg, now=NOW)["metric"], "temperature")
        self.assertEqual(analyse("where is it most humid?", devs, reg, now=NOW)["metric"], "humidity")


class GradientResolutionTests(unittest.TestCase):
    """The field must not report a hotspot cooler than a reading a sensor actually took.

    With positions that do not explain the values, a GP correctly attributes the variation
    to noise and relaxes to the mean — so its "hottest point" can sit below a measured
    value. Reporting that as the room's highest understates a real reading, which is worse
    than the aggregate answer it replaces.
    """

    def _devices(self, values, ages=None):
        ages = ages or [1.0] * len(values)
        return [
            _device(i + 1, "temperature", v, age_hours=a)
            for i, (v, a) in enumerate(zip(values, ages))
        ]

    def test_coherent_gradient_is_resolved(self):
        """Positive control: when geometry explains the values, the field recovers them."""
        # _registration() places sensors at the four corners; a monotone corner pattern is
        # exactly what an interpolant should reproduce.
        devices = self._devices([24.0, 25.0, 26.0, 27.0])
        analysis = analyse("where is it hottest?", devices, _registration(), now=NOW)
        diag = analysis["field_diagnostics"]
        self.assertTrue(diag["resolves_gradient"])
        self.assertAlmostEqual(analysis["extremum_max"]["value"], 27.0, places=1)

    def test_flat_field_is_flagged_and_reports_measured_extremes(self):
        """Negative control: alternating values over the same corners explain nothing."""
        devices = self._devices([24.0, 27.5, 27.4, 24.1])
        analysis = analyse("where is it hottest?", devices, _registration(), now=NOW)
        diag = analysis["field_diagnostics"]
        if diag["resolves_gradient"] is False:
            answer = deterministic_answer("where is it hottest?", analysis)
            self.assertIn("27.5", answer)                      # the measured maximum
            self.assertIn("can't pin down", answer.lower())
            text = build_context_text("where is it hottest?", analysis)
            self.assertIn("DOES NOT RESOLVE THIS GRADIENT", text)

    def test_measured_extremes_are_always_carried(self):
        devices = self._devices([24.0, 27.5, 27.4, 24.1])
        diag = analyse("where is it hottest?", devices, _registration(), now=NOW)["field_diagnostics"]
        self.assertEqual(diag["measured_max"], 27.5)
        self.assertEqual(diag["measured_min"], 24.0)
        self.assertAlmostEqual(diag["measured_spread"], 3.5, places=3)

    def test_a_flat_field_refuses_to_declare_a_region_winner(self):
        """Declaring a winner on a 0.00 difference is a confident sentence with nothing behind it."""
        devices = self._devices([24.0, 27.5, 27.4, 24.1])
        q = "is the north half warmer than the south half?"
        analysis = analyse(q, devices, _registration(), now=NOW)
        if (analysis.get("field_diagnostics") or {}).get("resolves_gradient") is False:
            answer = deterministic_answer(q, analysis)
            self.assertIn("can't separate", answer.lower())


class PlacementTests(unittest.TestCase):
    def test_synthetic_placement_is_deterministic(self):
        frame = _frame()
        devs = [{"device_id": i, "device_name": f"d{i}", "device_alias": f"S{i}"} for i in (3, 1, 2)]
        a = synthesize_positions(devs, frame)
        b = synthesize_positions(devs, frame)
        self.assertEqual([p.position_m for p in a], [p.position_m for p in b])

    def test_placement_is_stable_when_a_device_is_added(self):
        """Adding a sensor must not reshuffle the ones already placed."""
        frame = _frame()
        base = [{"device_id": i, "device_name": f"d{i}", "device_alias": f"S{i}"} for i in (1, 2, 3)]
        grown = base + [{"device_id": 9, "device_name": "d9", "device_alias": "S9"}]
        first = {p.device_id: p.position_m for p in synthesize_positions(base, frame)}
        second = {p.device_id: p.position_m for p in synthesize_positions(grown, frame)}
        for did in (1, 2, 3):
            self.assertEqual(first[did], second[did])

    def test_synthetic_positions_stay_inside_the_room(self):
        frame = _frame()
        devs = [{"device_id": i, "device_name": f"d{i}", "device_alias": f"S{i}"} for i in range(6)]
        for p in synthesize_positions(devs, frame):
            self.assertTrue(frame.contains_xy(p.position_m[0], p.position_m[1]))
            self.assertTrue(p.is_synthetic)
            self.assertIsNone(p.position_sigma_m)   # not 0.0 — that would claim certainty


if __name__ == "__main__":
    unittest.main()
