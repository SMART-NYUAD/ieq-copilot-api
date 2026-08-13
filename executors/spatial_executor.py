"""Spatial-environmental executor: answers *where*, not just *what*.

Every other data path in this system answers from a per-space aggregate. That is the
right shape for "what is the temperature?" and the wrong shape for "where is it
hottest?", which the aggregate cannot answer at all and the sensor-inspection path
answers with a device name rather than a place.

The pipeline per query:

    heatmap/metrics snapshot  →  positioned readings  (spatial.registration)
                              →  field(metric, xyz)   (spatial.field)
                              →  region resolution    (spatial.regions)
                              →  grounded evidence + render payload
                              →  answer LLM, or a deterministic fallback

Three refusals are built in, because each corresponds to a sentence the system would
otherwise produce with nothing behind it:

1. **Stale readings never enter the field.** A device that last reported in November 2025
   still has a position, and an interpolant does not know that a value is nine months old.
   Its reading would be smeared across the room as though it were current. Stale devices
   are dropped before the field is built and named in the evidence as dropped.
2. **Outside coverage, no value.** With six sensors in 150 m² most of the room is far from
   all of them. ``FieldEstimate.covered`` gates every number that reaches the answer.
3. **A synthetic registration is disclosed in the answer, not just in the metadata.**
   Positions are seeded placeholders until devices are located in the capture, so every
   *map* this produces is currently fiction even though every *value* is real. The
   disclosure is computed into the evidence text and repeated in the deterministic
   fallback, rather than left to a prompt rule, for the reason the threshold work
   established: what the authoritative evidence block says is what the model writes.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from dataclasses import replace
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import httpx
from fastapi.concurrency import run_in_threadpool

from core_settings import (
    ollama_base_url,
    ollama_model,
    ollama_temperature,
    ollama_thinking,
    ollama_timeout_seconds,
    sensor_stale_hours,
    slugify_space,
)
from executors.db_support import api_client
from ollama_helpers import extract_generate_chunk, extract_generate_text
from prompting.role_prompts import role_addendum
from prompting.roles import ROLE_DEFAULT
from prompting.shared_prompts import PRESENTATION_STYLE_PROMPT
from spatial import regions as regions_mod
from spatial.field import PositionedReading, SpatialField
from spatial.lab_space import load_lab_space, room_to_splat, splat_to_room
from spatial.landmarks import load_landmarks
from spatial.registration import Registration, get_registration

# Grid step for hotspot search and the heatmap overlay. 0.5 m over a 10 x 15 m room is
# ~600 cells — fine enough to locate a hotspot to within a desk, cheap enough to compute
# per request.
_GRID_RESOLUTION_M = 0.5


SPATIAL_SYSTEM_PROMPT = (
    "You are an indoor-environment assistant answering a question about WHERE in a room a "
    "condition holds. You are given a computed spatial analysis: sensor readings with their "
    "positions, an interpolated field, and the regions the question referred to.\n\n"
    "Rules:\n"
    "- Answer ONLY from the Spatial Analysis block. It is the single source of truth and its "
    "numbers are authoritative — state them as given.\n"
    "- Answer the WHERE question. Name the location or region, then the value that makes it "
    "the answer, with its unit.\n"
    "- NEVER invent a location, a sensor, a distance, or a value. Never describe a part of the "
    "room the analysis marks as outside coverage — say that area is not covered by any sensor.\n"
    "- The ONLY place names you may use are the ones listed under 'Permitted place names' in "
    "the analysis. You have NO information about doors, windows, walls, desks, equipment, "
    "furniture or any other landmark, and must never refer to one — not even to say a spot is "
    "'near' or 'opposite' it. Naming a landmark that is not in the analysis is a fabrication "
    "even when the direction sounds plausible.\n"
    "- If the analysis says the registration is SYNTHETIC, you MUST say plainly that sensor "
    "positions are placeholders and the location claim is a demonstration, not a measurement. "
    "Report the values as real (they are) and the places as provisional.\n"
    "- If a region could not be resolved, say what is missing instead of answering about a "
    "different region.\n"
    "- Do not state or imply that anyone has acted, is acting, has been notified, or plans to "
    "act on this. Recommending that someone look into it is fine; asserting they are is not.\n"
    "\nPresentation rules:\n"
    f"{PRESENTATION_STYLE_PROMPT}\n"
    "- Do NOT wrap responses in triple backticks or output raw JSON."
)


# Question word → the ``type`` value the heatmap API uses.
_METRIC_WORDS = {
    "temperature": "temperature",
    "temp": "temperature",
    "hot": "temperature",
    "hottest": "temperature",
    "warm": "temperature",
    "warmest": "temperature",
    "cold": "temperature",
    "coldest": "temperature",
    "cool": "temperature",
    "coolest": "temperature",
    "stuffy": "co2",
    "stuffiest": "co2",
    "humidity": "humidity",
    "humid": "humidity",
    "damp": "humidity",
    "dampest": "humidity",
    "dry": "humidity",
    "driest": "humidity",
    "tvoc": "voc",
    "voc": "voc",
    "pm 2.5": "pm25",
    "pm2.5": "pm25",
    "pm25": "pm25",
    "particulate": "pm25",
    "dust": "pm25",
    "co2": "co2",
    "carbon dioxide": "co2",
    "air quality": "pm25",
    "air": "pm25",
}

_METRIC_DISPLAY = {
    "temperature": "temperature",
    "humidity": "humidity",
    "pm25": "PM2.5",
    "voc": "VOC",
    "co2": "CO₂",
}

_MAX_RE = re.compile(
    r"\b(hottest|warmest|highest|worst|most|stuffiest|dampest|max|maximum|peak|"
    r"where is it hot|greatest)\b"
)
_MIN_RE = re.compile(
    r"\b(coldest|coolest|lowest|best|least|driest|freshest|cleanest|min|minimum)\b"
)


def _target_metric(question: str) -> Optional[str]:
    q = question.lower()
    for word in sorted(_METRIC_WORDS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(word)}\b", q):
            return _METRIC_WORDS[word]
    return None


def _parse_ts(raw: Any) -> Optional[datetime]:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)


# ---------------------------------------------------------------------------
# Snapshot → positioned readings
# ---------------------------------------------------------------------------

def build_positioned_readings(
    devices: List[Dict[str, Any]],
    registration: Registration,
    metric_type: str,
    *,
    now: Optional[datetime] = None,
    stale_hours: Optional[int] = None,
) -> Tuple[List[PositionedReading], List[Dict[str, Any]]]:
    """Join the device snapshot to the registration for one metric.

    Returns ``(readings, excluded)``. Every device that is dropped appears in ``excluded``
    with the reason, so the evidence can account for the full sensor count rather than
    quietly reporting a field built from a subset.
    """
    now = now or datetime.now(tz=timezone.utc)
    threshold = stale_hours if stale_hours is not None else sensor_stale_hours()
    positions = registration.by_device_id()
    readings: List[PositionedReading] = []
    excluded: List[Dict[str, Any]] = []

    for dev in devices or []:
        did = int(dev.get("device_id") or 0)
        alias = str(dev.get("device_alias") or dev.get("device_name") or f"device {did}")
        metric = next(
            (m for m in dev.get("metrics") or [] if m.get("type") == metric_type), None
        )
        if metric is None:
            excluded.append({"alias": alias, "device_id": did, "reason": "does not report this metric"})
            continue
        pos = positions.get(did)
        if pos is None:
            excluded.append({"alias": alias, "device_id": did, "reason": "not registered to a position"})
            continue
        value = metric.get("latest_value")
        if not isinstance(value, (int, float)):
            excluded.append({"alias": alias, "device_id": did, "reason": "no numeric reading"})
            continue

        ts = _parse_ts(metric.get("latest_timestamp"))
        age_h = (now - ts).total_seconds() / 3600.0 if ts else None
        if age_h is None or age_h > threshold:
            excluded.append({
                "alias": alias,
                "device_id": did,
                "reason": (
                    f"reading is {age_h / 24:.0f} days old (stale)" if age_h
                    else "reading has no timestamp"
                ),
                "last_seen": metric.get("latest_timestamp"),
            })
            continue

        readings.append(
            PositionedReading(
                device_id=did,
                alias=alias,
                position_m=pos.position_m,
                value=float(value),
                unit=str(metric.get("unit") or ""),
                timestamp=metric.get("latest_timestamp"),
                stale=False,
            )
        )
    return readings, excluded


# ---------------------------------------------------------------------------
# The computed analysis
# ---------------------------------------------------------------------------

def analyse(
    question: str,
    devices: List[Dict[str, Any]],
    registration: Registration,
    *,
    metric_type: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Compute everything the answer needs. Pure given its inputs, so it is directly testable."""
    frame = registration.frame
    metric = metric_type or _target_metric(question) or "temperature"
    readings, excluded = build_positioned_readings(devices, registration, metric, now=now)

    # The places this room actually has: zones somebody authored, and objects the capture
    # was found to contain. Landmarks are stored in room space and used internally in the
    # capture's Z-up frame, so they convert once here.
    lab_space = load_lab_space()
    landmarks = [
        replace(lm, position_m=room_to_splat(lm.position_m)) for lm in load_landmarks()
    ]

    analysis: Dict[str, Any] = {
        "metric": metric,
        "metric_display": _METRIC_DISPLAY.get(metric, metric),
        "frame": frame.to_dict(),
        "registration_status": registration.status,
        "registration_synthetic": registration.is_synthetic,
        "capture": dict(registration.capture),
        "frame_source": frame.name,
        "frame_from_capture": frame.seen_mask is not None,
        "places": regions_mod.available_places(frame, lab_space, landmarks),
        "zones": [z.to_dict() for z in (getattr(lab_space, "zones", None) or [])],
        "landmarks": [
            {**lm.to_dict(), "position_m": [round(v, 2) for v in splat_to_room(lm.position_m)]}
            for lm in landmarks if lm.corroborated
        ],
        "north_axis_assumed": regions_mod.NORTH_AXIS_ASSUMED,
        "sensors": [
            {
                "alias": r.alias, "device_id": r.device_id,
                "position_m": [round(v, 2) for v in r.position_m],
                "value": r.value, "unit": r.unit, "timestamp": r.timestamp,
                # Named here so the answer never has to infer a place from coordinates.
                "region": _containing_region_label(frame, r.position_m),
            }
            for r in readings
        ],
        "excluded": excluded,
        "n_sensors": len(readings),
    }

    if len(readings) < 2:
        analysis["insufficient"] = True
        analysis["reason"] = (
            f"Only {len(readings)} positioned, current reading(s) for {metric} — a spatial "
            "answer needs at least 2."
        )
        return analysis

    fld = SpatialField(
        readings, unit=readings[0].unit, diagonal_m=frame.diagonal_m, method="gp",
        # The capture's floor mask, when there is a capture: an estimate is only offered
        # where the room demonstrably exists.
        in_domain=(frame.was_seen if frame.seen_mask is not None else None),
    )
    bounds = regions_mod.region_bounds(frame, "whole_room")
    analysis["method"] = fld.method
    analysis["room_mean"] = round(fld.room_mean(), 3)
    analysis["spread"] = round(fld.spread(), 3)
    analysis["unit"] = fld.unit

    # What kind of where-question is this?
    q = question.lower()
    pair = regions_mod.comparison_regions(question, frame)
    region = regions_mod.resolve_region(question, frame, lab_space, landmarks)
    wants_min = bool(_MIN_RE.search(q))
    wants_max = bool(_MAX_RE.search(q))

    if pair:
        analysis["query_type"] = "region_comparison"
        a, b = pair
        analysis["regions"] = [a.to_dict(), b.to_dict()]
        analysis["region_stats"] = [
            fld.region_stats(a.sample_points(_GRID_RESOLUTION_M)),
            fld.region_stats(b.sample_points(_GRID_RESOLUTION_M)),
        ]
    elif not region.resolved:
        analysis["query_type"] = "unresolved_region"
        analysis["regions"] = [region.to_dict()]
    elif region.key != "whole_room":
        analysis["query_type"] = "region_query"
        analysis["regions"] = [region.to_dict()]
        analysis["region_stats"] = [fld.region_stats(region.sample_points(_GRID_RESOLUTION_M))]
    else:
        analysis["query_type"] = "extremum"
        analysis["wants"] = "min" if (wants_min and not wants_max) else "max"

    # An extremum is computed for every query type: it is what makes a where-answer a
    # where-answer, and a region query still benefits from "and the worst spot is here".
    want_max = analysis.get("wants", "max") == "max"
    hi = fld.extremum(bounds, want_max=True, resolution_m=_GRID_RESOLUTION_M)
    lo = fld.extremum(bounds, want_max=False, resolution_m=_GRID_RESOLUTION_M)
    analysis["extremum_max"] = hi.to_dict() if hi else None
    analysis["extremum_min"] = lo.to_dict() if lo else None
    analysis["extremum_of_interest"] = (hi if want_max else lo).to_dict() if (hi and lo) else None

    grid = fld.grid(bounds, resolution_m=_GRID_RESOLUTION_M)
    analysis["coverage_fraction"] = grid["covered_fraction"]
    analysis["grid"] = grid
    analysis["assessment"] = _threshold_section(metric, readings, role_detail=True)

    # Does the field actually resolve the gradient the sensors measured?
    #
    # This is the diagnostic that stops the spatial answer being quietly worse than the
    # aggregate one. Sensors here span 2.70 C while the fitted field spans 0.22 C, so its
    # "hottest point" is 25.9 C standing 0.23 m from a sensor reading 27.3 C. Nothing is
    # broken: with placeholder positions there is no spatial structure for the GP to find,
    # so the marginal likelihood correctly attributes the variation to noise and the
    # posterior relaxes to the mean — note the +/- 1.19 C band, five times the field's own
    # range, which is the model saying it does not know. But an answer that reports 25.9
    # as the hottest reading is *understating a measured value*, which is worse than the
    # aggregate it replaces. When the field flattens like this the evidence says so and
    # carries the measured extremes, so the answer is built on the readings rather than on
    # an interpolation that has nothing behind it.
    values = fld.values
    measured_min, measured_max = min(values), max(values)
    field_range = None
    if grid["value_min"] is not None and grid["value_max"] is not None:
        field_range = grid["value_max"] - grid["value_min"]
    measured_spread = measured_max - measured_min
    resolves = None
    if field_range is not None and measured_spread > 0:
        resolves = (field_range / measured_spread) >= 0.5
    analysis["field_diagnostics"] = {
        "measured_min": round(measured_min, 3),
        "measured_max": round(measured_max, 3),
        "measured_spread": round(measured_spread, 3),
        "field_range": None if field_range is None else round(field_range, 3),
        "field_range_fraction_of_spread": (
            None if (field_range is None or measured_spread <= 0)
            else round(field_range / measured_spread, 3)
        ),
        "resolves_gradient": resolves,
        "hottest_sensor": max(fld.readings, key=lambda r: r.value).alias,
        "coldest_sensor": min(fld.readings, key=lambda r: r.value).alias,
    }

    # Which named region each extremum falls in, so the answer can say "the north-east
    # corner" rather than reciting a coordinate nobody can act on.
    if hi:
        analysis["extremum_max_region"] = _containing_region_label(frame, hi.position_m)
    if lo:
        analysis["extremum_min_region"] = _containing_region_label(frame, lo.position_m)
    return analysis


def _threshold_section(
    metric: str, readings: List[PositionedReading], role_detail: bool = True
) -> Optional[Dict[str, Any]]:
    """Grade the room's extremes against the published thresholds, in code.

    ``CLAUDE.md``: *every path that shows a reading gets the computed section*. This path
    shows readings, so it gets one — and skipping it reproduced the exact failure the rule
    exists to prevent. Asked about the air in the north half, the answer reported PM2.5 at
    15.5 ug/m3 as "slightly above typical indoor targets, but not a cause for concern",
    while the same figure grades **EXCEEDS** against RESET Air's 12 ug/m3 indoor limit —
    the model judging a number from memory because nothing in its evidence judged it.

    Both extremes are graded, not just the mean, for the reason the window-peak work
    established: an ungraded number in the answer is a number the model grades itself, and
    a spatial answer's whole point is that it reports the extremes.
    """
    if not readings:
        return None
    try:
        from executors.db_support.threshold_assessment import (
            build_assessment_section,
            governing_records,
        )
        from storage.guideline_store import get_thresholds_for_metrics
    except Exception:
        return None

    values = [r.value for r in readings]
    readings_map = {metric: sum(values) / len(values)}
    peaks = {metric: max(values)}
    try:
        records = get_thresholds_for_metrics([metric])
        if not records:
            return None
        indexed = [{**rec, "index": i} for i, rec in enumerate(records, start=1)]
        section = build_assessment_section(
            readings_map, indexed, compliance_detail=role_detail, peaks=peaks
        )
        return {
            "section": section,
            "governing": governing_records(readings_map, records),
            "graded_mean": round(readings_map[metric], 3),
            "graded_peak": round(peaks[metric], 3),
        }
    except Exception:
        return None


def _containing_region_label(frame, position_m: Tuple[float, float, float]) -> str:
    """Name the smallest partition region containing a point."""
    x, y = position_m[0], position_m[1]
    best_label = "the room"
    best_area = float("inf")
    for key, (label, _) in regions_mod._HALF_SPECS.items():
        if key == "whole_room":
            continue
        b = regions_mod.region_bounds(frame, key)
        if not b:
            continue
        x0, y0, x1, y1 = b
        if x0 <= x <= x1 and y0 <= y <= y1:
            area = (x1 - x0) * (y1 - y0)
            if area < best_area:
                best_area, best_label = area, label
    return best_label


# ---------------------------------------------------------------------------
# Evidence text
# ---------------------------------------------------------------------------

def _fmt(v: Any, digits: int = 2) -> str:
    return f"{v:.{digits}f}" if isinstance(v, (int, float)) else str(v)


def build_context_text(question: str, analysis: Dict[str, Any]) -> str:
    """The authoritative Spatial Analysis block handed to the answer model."""
    metric = analysis["metric_display"]
    unit = analysis.get("unit", "")
    lines: List[str] = ["## Spatial Analysis (computed — authoritative)", ""]

    # The disclosure leads, because it conditions every location claim below. Three things
    # are true at once here and the answer has to keep them apart: the readings are real,
    # the room geometry is real (measured from the capture), and the sensor positions
    # inside it are not. Collapsing that into one word — "synthetic" — would either
    # discard a real measurement or launder a guessed one.
    if analysis["registration_synthetic"]:
        lines += [
            "REGISTRATION STATUS: SENSOR POSITIONS ARE SEEDED PLACEHOLDERS.",
            "  - The READINGS below are real, current sensor measurements.",
            "  - The ROOM GEOMETRY below is real, measured from the 3D capture.",
            "  - The SENSOR POSITIONS within that room are placeholders, so every hotspot",
            "    location, region claim and map derived from them demonstrates the pipeline",
            "    and does not measure where conditions actually sit in this room.",
            "The answer MUST say that the locations are provisional while reporting the",
            "values as real.",
            "",
        ]
    else:
        lines += [f"REGISTRATION STATUS: {analysis['registration_status'].upper()} — positions are surveyed.", ""]

    f = analysis["frame"]
    lines += [
        f"Frame: {f['name']} ({f['source']}), {_fmt(f['size_m'][0])} x {_fmt(f['size_m'][1])} m "
        f"extent, {f['floor_area_m2']} m² bounding area.",
    ]
    if f.get("seen_area_m2") is not None:
        ev = f.get("capture_scale_evidence") or {}
        lines.append(
            f"The capture saw {f['seen_area_m2']} m² of floor; estimates are offered only there."
        )
        if ev.get("metric_scale_confirmed"):
            lines.append(
                f"Capture is metrically scaled: decoded height {ev.get('decoded_height_m')} m "
                f"against the building model's {ev.get('ifc_floor_to_floor_m')} m floor-to-floor "
                f"({ev.get('height_agreement_pct')}% agreement)."
            )
    if analysis.get("north_axis_assumed"):
        lines.append(
            "Note: 'north' is taken to be the frame's +Y axis; the model's true-north angle was "
            "not read, so cardinal labels are conventional."
        )
    lines.append("")

    if analysis.get("insufficient"):
        lines += [f"RESULT: {analysis['reason']}", ""]
        if analysis["excluded"]:
            lines.append("Sensors not used:")
            lines += [f"  - {e['alias']}: {e['reason']}" for e in analysis["excluded"]]
        return "\n".join(lines)

    # The closed vocabulary of places. Without this the model fills the gap from imagination:
    # asked where the hotspot was, it answered "the south-west corner, near the wall opposite
    # the main door" — and there is no door, wall or any other landmark anywhere in this
    # evidence. Listing what may be said is more effective than forbidding what may not,
    # which is the same move the audience-scoped assessment section makes.
    places = analysis.get("places") or [
        label for _, (label, _) in regions_mod._HALF_SPECS.items()
    ]
    lines += [
        "Permitted place names — use ONLY these to describe a location. Any object, "
        "landmark or feature NOT in this list is absent from the model and must never be "
        "mentioned:",
        "  " + "; ".join(places),
        "",
    ]
    lms = analysis.get("landmarks") or []
    if lms:
        lines.append(
            "Objects identified in the 3D capture (vision model + multi-view geometry; "
            "only corroborated ones listed):"
        )
        for lm in lms:
            x, _, z = lm["position_m"]
            lines.append(
                f"  - {lm['label']} at (x={_fmt(x)}, z={_fmt(z)}) m, seen from "
                f"{len(lm['views'])} views, label agreement {lm['label_agreement']:.2f}"
            )
        lines.append("")
    zones = analysis.get("zones") or []
    if zones:
        lines.append("Named zones (authored by the building team):")
        for z in zones:
            x0, z0, x1, z1 = z["bounds_xz"]
            lines.append(
                f"  - {z['name']}: x {_fmt(x0)}..{_fmt(x1)} m, z {_fmt(z0)}..{_fmt(z1)} m"
            )
        lines.append("")

    lines += [f"Metric: {metric} ({unit}). Interpolation method: {analysis['method']}.", ""]
    lines.append(f"Positioned readings used ({analysis['n_sensors']}):")
    for s in analysis["sensors"]:
        lines.append(
            f"  - {s['alias']} at (x={_fmt(s['position_m'][0])}, y={_fmt(s['position_m'][1])}) m "
            f"[{s.get('region', 'the room')}]: {_fmt(s['value'])} {s['unit']}"
        )
    if analysis["excluded"]:
        lines.append("")
        lines.append("Sensors NOT used (excluded before interpolation):")
        for e in analysis["excluded"]:
            lines.append(f"  - {e['alias']}: {e['reason']}")

    lines += [
        "",
        f"Room-wide aggregate (what a non-spatial answer would report): {_fmt(analysis['room_mean'])} {unit}.",
        f"Spread across sensors: {_fmt(analysis['spread'])} {unit}.",
        f"Field coverage: {analysis['coverage_fraction'] * 100:.0f}% of the floor is within "
        f"{analysis['grid']['coverage_radius_m']} m of a sensor. Areas outside coverage have no "
        "estimate and must not be described.",
        "",
    ]

    qt = analysis["query_type"]
    diag = analysis.get("field_diagnostics") or {}
    flat = diag.get("resolves_gradient") is False

    if qt == "unresolved_region":
        r = analysis["regions"][0]
        lines += [
            f"REGION '{r['label']}' COULD NOT BE RESOLVED.",
            f"Reason: {r['reason']}. What would be needed: {r['needs']}.",
            "Do not substitute a different region. Say what is missing.",
            "",
        ]
    elif qt == "region_comparison":
        # A flat field makes two regions come out equal. That is not a finding of
        # uniformity and must not be printed as one: asked whether the north side was
        # warmer, the answer read "difference 0.00" and concluded "the temperature is
        # consistent across both halves, with no meaningful variation" — in a room whose
        # sensors span 2.6 C. The evidence now states the inability instead of the two
        # numbers that produce it.
        if flat:
            lines += [
                "REGION COMPARISON UNAVAILABLE — the field does not resolve the gradient.",
                f"  Both regions evaluate to about {_fmt(analysis['region_stats'][0]['mean'])} "
                f"{unit} because the field has relaxed to the room average, NOT because the "
                "room is uniform.",
                f"  The room is NOT uniform: sensors span {_fmt(diag['measured_spread'])} {unit}. "
                "State that the difference cannot be attributed to either region, and do NOT "
                "describe the room as consistent, balanced or even.",
                "",
            ]
        else:
            lines.append("Region comparison:")
            for r, st in zip(analysis["regions"], analysis["region_stats"]):
                if not st["covered"]:
                    lines.append(f"  - {r['label']}: no sensor coverage — no estimate available.")
                    continue
                lines.append(
                    f"  - {r['label']}: mean {_fmt(st['mean'])} {unit} "
                    f"(range {_fmt(st['min'])}–{_fmt(st['max'])}), "
                    f"{st['coverage_fraction'] * 100:.0f}% covered, "
                    f"nearest sensors: {', '.join(c['alias'] for c in st['contributors'][:2])}"
                )
            both = [st for st in analysis["region_stats"] if st["covered"]]
            if len(both) == 2:
                diff = both[0]["mean"] - both[1]["mean"]
                lines.append(
                    f"  Difference: {_fmt(abs(diff))} {unit} "
                    f"({'first' if diff > 0 else 'second'} region is higher)."
                )
            lines.append("")
    elif qt == "region_query":
        r, st = analysis["regions"][0], analysis["region_stats"][0]
        if r.get("landmark_contested"):
            alts = ", ".join(r.get("landmark_alternatives") or []) or "other objects"
            lines += [
                f"NOTE ON THE PLACE NAME: '{r['label']}' was identified from "
                f"{r.get('landmark_views', 0)} camera views, but other objects ({alts}) were "
                "also detected at that spot. The LOCATION is sound; what it is CALLED is "
                "less certain. Hedge the name (e.g. \"around what looks like the "
                f"{r['label'].replace('near the ', '')}\"), never the measured values.",
                "",
            ]
        if not st["covered"]:
            lines += [f"Region '{r['label']}': no sensor coverage — no estimate available.", ""]
        elif flat:
            lines += [
                f"Region '{r['label']}' CANNOT BE DISTINGUISHED from the room as a whole.",
                f"  It evaluates to {_fmt(st['mean'])} {unit} against a room-wide "
                f"{_fmt(analysis['room_mean'])} {unit} — because the field has relaxed to the "
                "average, not because the region is representative.",
                f"  Report the room-wide figure and say the region cannot be separated from it.",
                "",
            ]
        else:
            lines += [
                f"Region '{r['label']}': mean {_fmt(st['mean'])} {unit}, "
                f"range {_fmt(st['min'])}–{_fmt(st['max'])} {unit}, "
                f"{st['coverage_fraction'] * 100:.0f}% of it covered.",
                f"  Nearest contributing sensors: "
                + ", ".join(f"{c['alias']} at {_fmt(c['distance_m'])} m" for c in st["contributors"][:3]),
                "",
            ]

    if flat:
        lines += [
            "INTERPOLATION DOES NOT RESOLVE THIS GRADIENT.",
            f"  Sensors span {_fmt(diag['measured_spread'])} {unit} "
            f"({_fmt(diag['measured_min'])} to {_fmt(diag['measured_max'])}), but the fitted "
            f"field spans only {_fmt(diag['field_range'])} {unit} "
            f"({diag['field_range_fraction_of_spread'] * 100:.0f}% of it) — it has relaxed "
            "towards the room average because the sensor positions do not explain the",
            "  variation between the readings.",
            f"  Therefore: report the MEASURED extremes, not the interpolated ones. The "
            f"highest reading is {_fmt(diag['measured_max'])} {unit} at "
            f"{diag['hottest_sensor']}; the lowest is {_fmt(diag['measured_min'])} {unit} at "
            f"{diag['coldest_sensor']}.",
            "  Do NOT present the interpolated extremum below as the highest value in the "
            "room — it is lower than a value a sensor actually measured.",
            "",
        ]

    # The computed verdicts. Rendered here rather than left on the analysis dict, which is
    # where they sat while the answer said 17.8 ug/m3 PM2.5 did "not exceed safe
    # thresholds" — it grades EXCEEDS. Computing an assessment nobody prints is the same
    # failure as not computing one.
    assessment = analysis.get("assessment") or {}
    if assessment.get("section"):
        lines += [assessment["section"], ""]

    for tag, key, region_key in (
        ("Highest", "extremum_max", "extremum_max_region"),
        ("Lowest", "extremum_min", "extremum_min_region"),
    ):
        ext = analysis.get(key)
        if not ext:
            continue
        contribs = ", ".join(
            f"{c['alias']} ({_fmt(c['distance_m'])} m)" for c in ext["contributors"][:3]
        )
        band = f" ± {_fmt(ext['std'])}" if ext.get("std") is not None else ""
        lines.append(
            f"{tag} {metric} in the room: {_fmt(ext['value'])}{band} {unit} at "
            f"(x={_fmt(ext['position_m'][0])}, y={_fmt(ext['position_m'][1])}) m — "
            f"{analysis.get(region_key, 'the room')}. Driven by: {contribs}."
        )
    return "\n".join(lines)


def build_render_payload(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """What the viewer needs to draw the result on the splat.

    The grid is the heatmap overlay; ``focus`` is where to point the camera; ``regions``
    are the volumes to outline. ``registration_status`` rides along so the frontend can
    badge a synthetic map rather than presenting it as surveyed.
    """
    payload: Dict[str, Any] = {
        "viewer_type": "splat",
        "overlay": "sensor_heatmap",
        "metric": analysis["metric"],
        "metric_display": analysis["metric_display"],
        "registration_status": analysis["registration_status"],
        "frame": analysis["frame"],
        "capture": analysis.get("capture", {}),
        "sensors": analysis.get("sensors", []),
    }
    if analysis.get("insufficient"):
        payload["available"] = False
        payload["reason"] = analysis.get("reason")
        return payload

    payload["available"] = True
    # The grid is deliberately NOT here. It is ~200 cells per metric and belongs to the map,
    # which a viewer fetches once from /spatial/scene; a chat reply only needs to say what
    # to highlight. Shipping it per answer would put a few hundred numbers into every
    # conversation turn, including the ones the frontend persists.
    grid = analysis.get("grid") or {}
    payload["grid_summary"] = {
        "coverage_fraction": grid.get("covered_fraction"),
        "value_min": grid.get("value_min"),
        "value_max": grid.get("value_max"),
        "resolution_m": grid.get("resolution_m"),
    }
    payload["regions"] = analysis.get("regions", [])
    focus = analysis.get("extremum_of_interest") or analysis.get("extremum_max")
    if focus:
        payload["focus"] = {
            "position_m": focus["position_m"],
            "value": focus["value"],
            "unit": analysis.get("unit"),
            "label": analysis.get("extremum_max_region"),
        }
    return payload


def _citation_sources(analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The guideline records the assessment actually graded against — the citable set.

    Narrower than everything fetched, for the reason ``governing_records`` documents: the
    permissive twin and the losers of the strictest-wins comparison are records the
    directives forbid quoting, so offering them only invites the model to reach for one.
    """
    return list(((analysis.get("assessment") or {}).get("governing")) or [])


def _evidence_sources(slug: str, analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        {
            "source_kind": "api",
            "table": "heatmap/metrics",
            "operation": "positioned_device_snapshot",
            "metric": analysis.get("metric"),
            "source_label": f"/spaces/{slug}/heatmap/metrics",
            "topic": "spatial_field",
            "title": "Per-sensor latest readings, registered to world coordinates",
            "details": {
                "sensors_used": analysis.get("n_sensors", 0),
                "sensors_excluded": len(analysis.get("excluded") or []),
                "method": analysis.get("method"),
                "registration_status": analysis.get("registration_status"),
                "coverage_fraction": analysis.get("coverage_fraction"),
            },
        },
        {
            "source_kind": "model",
            "table": "registration",
            "operation": "sensor_registration",
            "metric": None,
            "source_label": "spatial/sensor_registration.json",
            "topic": "spatial_field",
            "title": f"Sensor registration ({analysis.get('registration_status')})",
            "details": analysis.get("capture") or {},
        },
    ]


# ---------------------------------------------------------------------------
# Deterministic fallback
# ---------------------------------------------------------------------------

def deterministic_answer(question: str, analysis: Dict[str, Any]) -> str:
    """The answer when the LLM is unreachable — computed from the same facts, never invented."""
    metric = analysis["metric_display"]
    unit = analysis.get("unit", "")

    if analysis.get("insufficient"):
        base = analysis.get("reason", "Not enough positioned readings for a spatial answer.")
        excl = analysis.get("excluded") or []
        if excl:
            base += " Excluded: " + "; ".join(f"{e['alias']} ({e['reason']})" for e in excl) + "."
        return base

    disclosure = (
        " Note: the readings are real and the room geometry comes from the 3D capture, but the "
        "sensor positions within it are placeholders — so treat the location as provisional."
        if analysis["registration_synthetic"] else ""
    )
    qt = analysis["query_type"]
    diag = analysis.get("field_diagnostics") or {}

    if qt == "unresolved_region":
        r = analysis["regions"][0]
        return (
            f"I can't answer about {r['label']} — that landmark isn't registered in the spatial "
            f"model. It would need {r['needs']}. I can answer about the north/south/east/west "
            f"halves, the corners, or the centre of the room."
        )

    # A region claim built on a field that has flattened is a claim that the region is
    # indistinguishable from the room — declaring a winner on a 0.00 difference is the
    # spatial version of a confident sentence with nothing behind it.
    flat = diag.get("resolves_gradient") is False

    if qt == "region_comparison":
        rs, sts = analysis["regions"], analysis["region_stats"]
        if all(s["covered"] for s in sts):
            gap = abs(sts[0]["mean"] - sts[1]["mean"])
            if flat or gap < 0.05 * max(diag.get("measured_spread") or 0.0, 1e-9):
                return (
                    f"I can't separate {rs[0]['label']} from {rs[1]['label']} for {metric}. "
                    f"Both come out at about {_fmt(sts[0]['mean'])} {unit} — the individual "
                    f"sensors do differ (by {_fmt(diag.get('measured_spread', 0))} {unit}), but "
                    f"their positions don't line up with those differences, so I can't attribute "
                    f"them to one side of the room.{disclosure}"
                )
            hi, lo = (0, 1) if sts[0]["mean"] >= sts[1]["mean"] else (1, 0)
            return (
                f"{rs[hi]['label'].capitalize()} reads higher for {metric}: "
                f"{_fmt(sts[hi]['mean'])} {unit} against {_fmt(sts[lo]['mean'])} {unit} in "
                f"{rs[lo]['label']}, a difference of {_fmt(gap)} {unit}.{disclosure}"
            )
        uncovered = [r["label"] for r, s in zip(rs, sts) if not s["covered"]]
        return (
            f"I can't compare those areas for {metric}: {', '.join(uncovered)} has no sensor "
            f"coverage.{disclosure}"
        )

    if qt == "region_query":
        r, st = analysis["regions"][0], analysis["region_stats"][0]
        if not st["covered"]:
            return f"{r['label'].capitalize()} has no sensor coverage, so I have no {metric} estimate for it."
        if flat:
            return (
                f"I can't give {r['label']} a {metric} figure distinct from the room as a whole "
                f"— it comes out at {_fmt(st['mean'])} {unit} against a room-wide "
                f"{_fmt(analysis['room_mean'])} {unit}. The sensors themselves range from "
                f"{_fmt(diag['measured_min'])} to {_fmt(diag['measured_max'])} {unit}, but their "
                f"positions don't explain that range, so it can't be localised to one area."
                f"{disclosure}"
            )
        return (
            f"In {r['label']}, {metric} averages {_fmt(st['mean'])} {unit} "
            f"(range {_fmt(st['min'])}–{_fmt(st['max'])} {unit}), against a room-wide "
            f"{_fmt(analysis['room_mean'])} {unit}.{disclosure}"
        )

    ext = analysis.get("extremum_of_interest") or analysis.get("extremum_max")
    if not ext:
        return f"I couldn't locate a {metric} extremum inside the covered area."
    want = analysis.get("wants", "max")
    where = analysis.get("extremum_max_region" if want == "max" else "extremum_min_region", "the room")

    # When the field has flattened, the interpolated extremum is below a value a sensor
    # actually measured. Reporting it as "the highest" would understate a real reading, so
    # the measured extreme leads and the failure to resolve is stated rather than hidden.
    if diag.get("resolves_gradient") is False:
        measured = diag["measured_max"] if want == "max" else diag["measured_min"]
        sensor = diag["hottest_sensor"] if want == "max" else diag["coldest_sensor"]
        return (
            f"The {'highest' if want == 'max' else 'lowest'} {metric} measured right now is "
            f"{_fmt(measured)} {unit} at {sensor}, against a room-wide average of "
            f"{_fmt(analysis['room_mean'])} {unit}. I can't pin down where in the room that "
            f"sits: the readings vary by {_fmt(diag['measured_spread'])} {unit} but the "
            f"interpolated field only varies by {_fmt(diag['field_range'])} {unit}, meaning "
            f"the sensor positions don't explain the differences between them.{disclosure}"
        )

    contribs = ", ".join(c["alias"] for c in ext["contributors"][:2])
    return (
        f"The {'highest' if want == 'max' else 'lowest'} {metric} is around {_fmt(ext['value'])} "
        f"{unit} in {where}, against a room-wide average of {_fmt(analysis['room_mean'])} {unit} "
        f"(spread {_fmt(analysis['spread'])} {unit} across {analysis['n_sensors']} sensors). "
        f"Nearest sensors: {contribs}.{disclosure}"
    )


def _build_prompt(question: str, context_text: str, role: str = ROLE_DEFAULT) -> str:
    return (
        f"{SPATIAL_SYSTEM_PROMPT}\n{role_addendum(role)}\n"
        f"=== Spatial Analysis ===\n{context_text}\n=== End Spatial Analysis ===\n\n"
        f"Question: {question}\n\n"
        "Answer the question using only the spatial analysis above."
    )


def _no_data_answer() -> str:
    return (
        "I couldn't retrieve positioned sensor readings for this space, so I can't answer a "
        "question about where in the room a condition holds."
    )


def prepare_spatial_query(
    question: str, space: Optional[str], metric_type: Optional[str] = None
) -> Dict[str, Any]:
    """Fetch + compute. Shared by the sync and streaming paths so they cannot disagree.

    Public because it is the branch's ``prepare``: the stream renderer moves it to a
    threadpool (it makes a blocking HTTP call and may parse the IFC model), and both
    renderers then render the same computed analysis.
    """
    slug = slugify_space(space)
    devices = api_client.fetch_heatmap_metrics(slug)
    registration = get_registration(devices)
    if not devices or registration is None:
        return {"slug": slug, "analysis": None}
    return {
        "slug": slug,
        "analysis": analyse(question, devices, registration, metric_type=metric_type),
    }


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def answer_spatial_question_with_metadata(
    user_question: str,
    space: Optional[str] = None,
    role: str = ROLE_DEFAULT,
    prepared: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Synchronously answer a where-question with its provenance envelope."""
    ctx = prepared or prepare_spatial_query(user_question, space)
    analysis = ctx.get("analysis")
    if not analysis:
        return {
            "answer": _no_data_answer(),
            "footnotes": [],
            "indexed_sources": [],
            "llm_used": False,
            "data": None,
        }

    context_text = build_context_text(user_question, analysis)
    prompt = _build_prompt(user_question, context_text, role)
    answer, llm_used = "", False
    try:
        with httpx.Client(timeout=ollama_timeout_seconds()) as client:
            resp = client.post(
                f"{ollama_base_url()}/api/generate",
                json={
                    "model": ollama_model(), "prompt": prompt, "stream": False,
                    "think": ollama_thinking(), "temperature": ollama_temperature(),
                },
            )
            resp.raise_for_status()
            answer = extract_generate_text(resp.json()).strip()
            llm_used = bool(answer)
    except Exception:
        answer = ""

    if not answer:
        answer, llm_used = deterministic_answer(user_question, analysis), False

    return {
        "answer": answer.strip(),
        "footnotes": [],
        "indexed_sources": _evidence_sources(ctx["slug"], analysis),
        "citation_sources": _citation_sources(analysis),
        "llm_used": llm_used,
        "data": build_render_payload(analysis),
    }


async def stream_spatial_tokens(
    user_question: str,
    space: Optional[str] = None,
    role: str = ROLE_DEFAULT,
    prepared: Optional[Dict[str, Any]] = None,
) -> AsyncIterator[str]:
    """Stream a where-answer as SSE token events, terminating with ``done`` on every path."""
    ctx = prepared or await run_in_threadpool(prepare_spatial_query, user_question, space)
    analysis = ctx.get("analysis")
    if not analysis:
        yield f"data: {json.dumps({'event': 'token', 'text': _no_data_answer()})}\n\n"
        yield f"data: {json.dumps({'event': 'done'})}\n\n"
        return

    prompt = _build_prompt(user_question, build_context_text(user_question, analysis), role)
    produced = False
    try:
        async with httpx.AsyncClient(timeout=ollama_timeout_seconds()) as client:
            async with client.stream(
                "POST", f"{ollama_base_url()}/api/generate",
                json={
                    "model": ollama_model(), "prompt": prompt, "stream": True,
                    "think": ollama_thinking(), "temperature": ollama_temperature(),
                },
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    text = extract_generate_chunk(event)
                    if text:
                        produced = True
                        yield f"data: {json.dumps({'event': 'token', 'text': text})}\n\n"
    except Exception:
        pass

    if not produced:
        fallback = deterministic_answer(user_question, analysis)
        yield f"data: {json.dumps({'event': 'token', 'text': fallback})}\n\n"
    yield f"data: {json.dumps({'event': 'done'})}\n\n"
