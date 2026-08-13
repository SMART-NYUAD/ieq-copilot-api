"""Does the spatial layer earn its place? Measured, not asserted.

Network-dependent by design and deliberately not ``test_``-prefixed, the same arrangement
as ``router_eval.py`` and ``retrieval_eval.py``. The hermetic invariants live in
``tests/test_spatial_field.py``; this is the measurement.

    python tests/spatial_eval.py                 # every group
    python tests/spatial_eval.py --group e1      # intra-room heterogeneity
    python tests/spatial_eval.py --group e2      # field accuracy vs. the room mean
    python tests/spatial_eval.py --group e3      # routing: does the intent land?
    python tests/spatial_eval.py --group coverage

Four questions, and they are not equally answerable today:

**E1 - do spatial answers matter?** Position-independent, so it is fully answerable now.
It asks how far apart the sensors read, and - the number that decides whether any of this
is worth building - how often the room-mean threshold verdict disagrees with at least one
sensor's own verdict. Graded with the system's real ``threshold_assessment``, not a
reimplementation, so a disagreement here is a disagreement the deployed answer would have.

**E2 - is the field accurate?** Position-DEPENDENT, and the device positions are currently
seeded placeholders inside a real captured room. The leave-one-out numbers are therefore
not a result about this room; they are a result about the pipeline.
``position_shuffle_control`` is what keeps that honest: it re-runs the same leave-one-out
with positions permuted among the sensors, and if the real layout does no better than a
random one, the geometry told the estimator nothing. With placeholder coordinates that is
the expected outcome **by construction**, and reporting it as such is the difference
between a benchmark and a demo. Re-run E2 first when real coordinates arrive; it is the
number that changes.

**E3 - does the router send where-questions to the new intent?** Independent of positions.
Its nearest neighbour is ``sensor_inspection`` ("which *sensor* is hottest" vs. "*where* is
it hottest"), so the confusion matrix against it is the real result.

**Coverage** - what fraction of the captured floor an answer may legitimately speak about.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

TEST_DIR = os.path.dirname(__file__)
SERVER_DIR = os.path.abspath(os.path.join(TEST_DIR, ".."))
if SERVER_DIR not in sys.path:
    sys.path.insert(0, SERVER_DIR)

from executors.db_support import api_client
from executors.spatial_executor import analyse, build_positioned_readings
from spatial.field import METHODS, SpatialField, loo_ladder, position_shuffle_control
from spatial.regions import region_bounds
from spatial.registration import get_registration

_METRICS = ("temperature", "humidity", "pm25", "co2", "voc")

# Golden routing cases, each paired with the neighbour it must not capture.
_ROUTING_CASES: List[Dict[str, str]] = [
    {"q": "where is it hottest in the lab?", "expect": "spatial_query", "group": "hotspot"},
    {"q": "where is the air worst?", "expect": "spatial_query", "group": "hotspot"},
    {"q": "which part of the room is stuffiest?", "expect": "spatial_query", "group": "hotspot"},
    {"q": "which corner is coldest?", "expect": "spatial_query", "group": "hotspot"},
    {"q": "where is the humidity highest?", "expect": "spatial_query", "group": "hotspot"},
    {"q": "how is the air quality in the north half?", "expect": "spatial_query", "group": "region"},
    {"q": "what is the temperature on the east side of the lab?", "expect": "spatial_query", "group": "region"},
    {"q": "how warm is it in the centre of the room?", "expect": "spatial_query", "group": "region"},
    {"q": "is the north side warmer than the south side?", "expect": "spatial_query", "group": "compare"},
    {"q": "is one side of the room colder than the other?", "expect": "spatial_query", "group": "compare"},
    {"q": "is my desk worse than the other side of the room?", "expect": "spatial_query", "group": "compare"},
    {"q": "is it warmer near the window?", "expect": "spatial_query", "group": "landmark"},
    {"q": "how is the air near the door?", "expect": "spatial_query", "group": "landmark"},
    {"q": "show me the temperature distribution across the room", "expect": "spatial_query", "group": "map"},
    {"q": "is the humidity even across the lab?", "expect": "spatial_query", "group": "map"},
    {"q": "where should I sit for the best air?", "expect": "spatial_query", "group": "advice"},
    {"q": "how is the air quality in the work zone?", "expect": "spatial_query", "group": "zone"},
    {"q": "what is the temperature in the meeting zone?", "expect": "spatial_query", "group": "zone"},
    {"q": "is the work zone stuffier than the meeting zone?", "expect": "spatial_query", "group": "zone"},
    {"q": "how is the air near the workbench?", "expect": "spatial_query", "group": "landmark"},
    {"q": "is it dusty by the shelving?", "expect": "spatial_query", "group": "landmark"},
    # The device-question neighbour.
    {"q": "which sensor has the highest temperature?", "expect": "sensor_inspection", "group": "neighbour"},
    {"q": "which sensor is hottest?", "expect": "sensor_inspection", "group": "neighbour"},
    {"q": "are any sensors faulty?", "expect": "sensor_inspection", "group": "neighbour"},
    {"q": "which sensors are offline?", "expect": "sensor_inspection", "group": "neighbour"},
    # The aggregate-question neighbour.
    {"q": "what is the temperature?", "expect": "current_status_db", "group": "neighbour"},
    {"q": "how is the air quality today?", "expect": "current_status_db", "group": "neighbour"},
    {"q": "what was the average co2 last week?", "expect": "aggregation_db", "group": "neighbour"},
    # The UI-action neighbour.
    {"q": "turn on the temperature heatmap", "expect": "heatmap_control", "group": "neighbour"},
    {"q": "open the splat view", "expect": "viewer_control", "group": "neighbour"},
]


def _fetch():
    slug = "smart_lab"
    devices = api_client.fetch_heatmap_metrics(slug)
    return slug, devices, get_registration(devices)


def _hr(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def run_e1(devices, registration) -> Dict[str, Any]:
    _hr("E1 - intra-room heterogeneity, and whether it changes the verdict")
    print("Position-independent: this measures the readings, not the map.\n")

    try:
        from executors.db_support.threshold_assessment import assess_readings
        from storage.guideline_store import get_thresholds_for_metrics
        thresholds_available = True
    except Exception:
        thresholds_available = False

    out: Dict[str, Any] = {"metrics": {}, "verdict_disagreements": 0, "metrics_compared": 0}
    print(f"{'metric':<12} {'n':>3} {'min':>9} {'max':>9} {'mean':>9} {'spread':>8}   verdicts")
    print("-" * 78)

    for metric in _METRICS:
        readings, _ = build_positioned_readings(devices, registration, metric)
        if len(readings) < 2:
            continue
        vals = [r.value for r in readings]
        mean = sum(vals) / len(vals)
        spread = max(vals) - min(vals)
        row: Dict[str, Any] = {
            "n": len(readings), "min": round(min(vals), 3), "max": round(max(vals), 3),
            "mean": round(mean, 3), "spread": round(spread, 3), "unit": readings[0].unit,
        }

        note = "-"
        if thresholds_available:
            try:
                sources = get_thresholds_for_metrics([metric])
                indexed = [{**s, "index": i + 1} for i, s in enumerate(sources)]
                mean_a = assess_readings({metric: mean}, indexed)
                per_sensor = [assess_readings({metric: v}, indexed) for v in vals]
                mean_status = mean_a[0].status if mean_a else None
                statuses = [a[0].status for a in per_sensor if a]
                if mean_status and statuses:
                    disagree = [s for s in statuses if s != mean_status]
                    row.update({
                        "room_mean_verdict": mean_status,
                        "sensor_verdicts": statuses,
                        "disagrees": bool(disagree),
                    })
                    out["metrics_compared"] += 1
                    if disagree:
                        out["verdict_disagreements"] += 1
                    note = (
                        f"mean={mean_status} sensors={{{','.join(sorted(set(statuses)))}}}"
                        + ("  ** DISAGREES **" if disagree else "")
                    )
            except Exception as exc:
                note = f"(thresholds unavailable: {type(exc).__name__})"

        print(
            f"{metric:<12} {len(readings):>3} {min(vals):>9.2f} {max(vals):>9.2f} "
            f"{mean:>9.2f} {spread:>8.2f}   {note}"
        )
        out["metrics"][metric] = row

    if out["metrics_compared"]:
        frac = out["verdict_disagreements"] / out["metrics_compared"]
        print(
            f"\nHEADLINE: the room-mean verdict disagrees with at least one sensor's own "
            f"verdict for {out['verdict_disagreements']}/{out['metrics_compared']} metrics "
            f"({frac * 100:.0f}%)."
        )
        print(
            "That fraction is what a spatial answer would fix and an aggregate answer cannot:\n"
            "the room average can read 'within' while somebody is sitting in a spot that is not."
        )
    else:
        print("\nNo threshold verdicts available (Postgres unreachable?) - spread only.")
    return out


def run_e2(devices, registration) -> Dict[str, Any]:
    _hr("E2 - leave-one-out: does the field beat the room mean?")
    if registration.is_synthetic:
        print(
            "DEVICE POSITIONS ARE PLACEHOLDERS. These numbers describe the pipeline, not this\n"
            "room. The shuffle control below is what says so quantitatively.\n"
        )

    diag = registration.frame.diagonal_m
    out: Dict[str, Any] = {"metrics": {}, "registration_status": registration.status}

    for metric in _METRICS:
        readings, _ = build_positioned_readings(devices, registration, metric)
        if len(readings) < 3:
            continue
        res = loo_ladder(readings, diagonal_m=diag, methods=METHODS)
        if not res.get("methods"):
            continue
        print(f"\n{metric}  (n={res['n']}, unit={readings[0].unit})")
        print(f"  {'method':<12} {'MAE':>9} {'RMSE':>9} {'skill vs room_mean':>20}")
        for name in METHODS:
            st = res["methods"].get(name)
            if not st:
                continue
            skill = st.get("skill_vs_room_mean")
            skill_s = f"{skill:+.3f}" if skill is not None else "     -"
            flag = ""
            if name != "room_mean" and skill is not None:
                flag = "  better" if skill > 0 else "  WORSE"
            print(f"  {name:<12} {st['mae']:>9.4f} {st['rmse']:>9.4f} {skill_s:>20}{flag}")

        ctrl = position_shuffle_control(readings, diagonal_m=diag, method="idw", trials=300)
        res["shuffle_control"] = ctrl
        if "p_value" in ctrl:
            print(
                f"  shuffle control (idw): observed MAE {ctrl['observed_mae']:.4f} vs. "
                f"random-layout mean {ctrl['null_mae_mean']:.4f}, p={ctrl['p_value']:.3f} -> "
                f"positions {'ARE' if ctrl['positions_informative'] else 'are NOT'} informative"
            )
        else:
            print(f"  shuffle control: {ctrl.get('note')}")

        # Does the fitted field actually reproduce the spread the sensors measured?
        a = analyse(f"where is the {metric} highest?", devices, registration, metric_type=metric)
        fd = a.get("field_diagnostics") or {}
        if fd:
            res["field_diagnostics"] = fd
            frac = fd.get("field_range_fraction_of_spread")
            print(
                f"  gradient resolution: sensors span {fd['measured_spread']} but the field "
                f"spans {fd['field_range']}"
                + (f" ({frac * 100:.0f}% of it)" if frac is not None else "")
                + f" -> resolves={fd['resolves_gradient']}"
            )
        out["metrics"][metric] = res

    informative = [
        m for m, r in out["metrics"].items()
        if r.get("shuffle_control", {}).get("positions_informative")
    ]
    beats = [
        m for m, r in out["metrics"].items()
        if max((s.get("skill_vs_room_mean") or -9)
               for n, s in r["methods"].items() if n != "room_mean") > 0
    ]
    resolves = [
        m for m, r in out["metrics"].items()
        if (r.get("field_diagnostics") or {}).get("resolves_gradient")
    ]
    print(
        f"\nSUMMARY: an interpolant beats the room mean on {len(beats)}/{len(out['metrics'])} "
        f"metrics; positions carry information on {len(informative)}/{len(out['metrics'])}; "
        f"the field resolves the measured gradient on {len(resolves)}/{len(out['metrics'])}."
    )
    if registration.is_synthetic and not informative:
        print(
            "Expected for placeholder coordinates, and the correct negative control: any\n"
            "apparent skill above came from the VALUES, not from the geometry."
        )
    return out


def run_e3(limit: Optional[int] = None) -> Dict[str, Any]:
    _hr("E3 - routing: do where-questions reach spatial_query?")
    from query_routing.llm_router_planner import plan_route

    cases = _ROUTING_CASES[:limit] if limit else _ROUTING_CASES
    by_group: Dict[str, List[bool]] = {}
    confusion: Dict[str, Dict[str, int]] = {}
    fallbacks = 0

    for case in cases:
        plan = plan_route(case["q"], "smart_lab", "")
        got = plan.intent.value
        ok = got == case["expect"]
        by_group.setdefault(case["group"], []).append(ok)
        confusion.setdefault(case["expect"], {}).setdefault(got, 0)
        confusion[case["expect"]][got] += 1
        if plan.fallback_used:
            fallbacks += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] ({case['group']}) {case['q']}")
        if not ok:
            print(f"         expected {case['expect']}, got {got}"
                  + ("  [REGEX FALLBACK]" if plan.fallback_used else ""))
        elif plan.fallback_used:
            print("         [REGEX FALLBACK]")

    print(f"\n  {'group':<12} {'score':>10}")
    total_ok = 0
    for group, results in sorted(by_group.items()):
        total_ok += sum(results)
        print(f"  {group:<12} {sum(results):>4}/{len(results):<4}")
    print(f"  {'TOTAL':<12} {total_ok:>4}/{len(cases):<4}")
    if fallbacks:
        print(f"\n  WARNING: {fallbacks} case(s) fell through to the regex fallback.")

    print("\n  Confusion (expected -> got):")
    for expect, gots in sorted(confusion.items()):
        for got, count in sorted(gots.items(), key=lambda kv: -kv[1]):
            print(f"    {expect:<20} -> {got:<20} {count}"
                  + ("" if got == expect else "   <-- misroute"))

    return {
        "total": len(cases), "passed": total_ok,
        "by_group": {g: [sum(r), len(r)] for g, r in by_group.items()},
        "confusion": confusion, "fallbacks": fallbacks,
    }


def run_coverage(devices, registration) -> Dict[str, Any]:
    _hr("Coverage - how much of the captured floor may an answer speak about?")
    frame = registration.frame
    bounds = region_bounds(frame, "whole_room")
    out: Dict[str, Any] = {"frame_m2": round(frame.floor_area_m2, 1), "by_radius": {}}
    print(f"Frame: {frame.name} - {frame.source}")
    print(f"Extent: {frame.size_m[0]:.1f} x {frame.size_m[1]:.1f} m "
          f"({frame.floor_area_m2:.0f} m2 bounding box)")
    if frame.seen_mask is not None:
        s = frame.seen_mask
        out["seen_m2"] = s.seen_area_m2
        print(f"Captured floor: {s.seen_area_m2:.0f} m2 seen by {s.gaussian_count:,} gaussians")
        print(f"Scale evidence: {s.scale_evidence}")

    readings, excluded = build_positioned_readings(devices, registration, "temperature")
    print(f"\nPositioned + current temperature sensors: {len(readings)} "
          f"(excluded {len(excluded)})")
    for e in excluded:
        print(f"  excluded: {e['alias']} - {e['reason']}")
    if len(readings) < 2:
        print("Too few readings for a coverage estimate.")
        return out

    in_domain = frame.was_seen if frame.seen_mask is not None else None
    print(f"\n  {'radius (m)':>10} {'covered':>9}  {'m2 covered':>11}")
    for radius in (2.0, 3.0, 4.0, 5.0, 6.0, 8.0):
        fld = SpatialField(readings, diagonal_m=frame.diagonal_m,
                           coverage_radius_m=radius, method="idw", in_domain=in_domain)
        frac = fld.grid(bounds, resolution_m=0.5)["covered_fraction"]
        out["by_radius"][radius] = frac
        print(f"  {radius:>10.1f} {frac * 100:>8.0f}% {frac * frame.floor_area_m2:>11.0f}")
    print(
        "\n  Coverage radius is a policy choice, not a fact: it sets how far from a sensor a\n"
        "  claim is still allowed. Wider radius, more of the room answerable, weaker claims.\n"
        "  The capture's floor mask bounds it independently - no claim is offered about\n"
        "  space the capture never saw, however close a sensor happens to be."
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Spatial layer evaluation")
    ap.add_argument("--group", choices=("e1", "e2", "e3", "coverage", "all"), default="all")
    ap.add_argument("--json", metavar="PATH", help="write the full result as JSON")
    args = ap.parse_args()

    results: Dict[str, Any] = {}
    devices = registration = None
    if args.group in ("e1", "e2", "coverage", "all"):
        slug, devices, registration = _fetch()
        if not devices or registration is None:
            print("No device snapshot available - is the sensor API reachable?")
            return 1
        print(f"Space: {slug} | devices: {len(devices)} | device positions: {registration.status}")

    if args.group in ("e1", "all"):
        results["e1"] = run_e1(devices, registration)
    if args.group in ("e2", "all"):
        results["e2"] = run_e2(devices, registration)
    if args.group in ("coverage", "all"):
        results["coverage"] = run_coverage(devices, registration)
    if args.group in ("e3", "all"):
        results["e3"] = run_e3()

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, default=str)
        print(f"\nWrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
