"""Sensor → world-coordinate registration, and the frame those coordinates live in.

Two things have to be true before any spatial claim is meaningful: a sensor needs a
position, and that position needs to be in the same frame as the thing the user is
pointing at. This module owns both.

**The frame comes from the capture when there is one, and from the IFC model otherwise.**
A splat's coordinates are arbitrary up to a similarity transform *in general*, which is why
the IFC frame was the default; this particular capture is not, and the check that settles it
is in ``splat_asset``: decoded height agrees with the independently parsed IFC
floor-to-floor to 0.5 %, so the capture is already in metres, Z-up, floor at z ≈ 0. Given
that, the capture is the better frame — it bounds the *room*, while the IFC slab continues
past the room's walls, and it is the frame the user is looking at when they point at
something. The IFC frame remains the fallback and the scale witness.

**Synthetic positions are marked as synthetic, everywhere.** Until the real coordinates
are read off the capture, positions are generated from a fixed seed. That makes the
pipeline runnable and the geometry reproducible, and it makes every *map* it produces
fiction. The whole point of this codebase's threshold work is that a system must not
state what its evidence does not support, so ``status`` is carried on the frame, on every
device, and into the executor's provenance envelope — and the executor refuses to phrase
a synthetic result as a measurement. Replacing ``sensor_registration.json`` with surveyed
coordinates and flipping ``status`` to ``surveyed`` is the entire handover.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core_settings import ifc_model_path

# The registration file ships next to the code rather than in ``data/`` because ``data/``
# is gitignored — this is a tracked, reviewable asset, not runtime state.
REGISTRATION_PATH = Path(__file__).resolve().parent / "sensor_registration.json"

# Positions are stored in metres. The IFC model reports millimetres; the conversion
# happens once, here, on the way in.
_MM_PER_M = 1000.0

# Sensors are wall/desk mounted at roughly breathing height. Used only for synthetic
# placement; a surveyed registration carries its own z.
_MOUNT_HEIGHT_M = 1.2

# Keep synthetic sensors off the walls, so a "near the north wall" query is not trivially
# answered by a sensor sitting in the wall.
_WALL_INSET_M = 0.6

# Seeded so the same registration is produced on every machine and every run. Changing it
# changes every synthetic map, so it is a constant rather than a parameter.
_PLACEMENT_SEED = 20260813


@dataclass(frozen=True)
class Frame:
    """The world frame positions are expressed in, plus the room envelope.

    ``seen_mask`` is the capture's floor mask when the frame came from a splat: the set of
    places the capture actually saw. It is the honest domain of a spatial claim, and it is
    strictly smaller than the bounding box — a room is not its box, and an interpolant
    asked about a corner behind a wall will answer anyway.
    """

    name: str
    units: str
    source: str
    min_m: Tuple[float, float, float]
    max_m: Tuple[float, float, float]
    floor_z_m: float
    ceiling_z_m: float
    seen_mask: Optional[Any] = None       # SplatSummary, or None for a box frame

    def was_seen(self, x: float, y: float) -> bool:
        """Did the capture see floor here? True everywhere when there is no capture."""
        if self.seen_mask is None:
            return self.contains_xy(x, y)
        return self.seen_mask.contains_xy(x, y)

    @property
    def size_m(self) -> Tuple[float, float, float]:
        return tuple(hi - lo for hi, lo in zip(self.max_m, self.min_m))  # type: ignore[return-value]

    @property
    def floor_area_m2(self) -> float:
        sx, sy, _ = self.size_m
        return sx * sy

    @property
    def diagonal_m(self) -> float:
        sx, sy, _ = self.size_m
        return math.hypot(sx, sy)

    def contains_xy(self, x: float, y: float) -> bool:
        return self.min_m[0] <= x <= self.max_m[0] and self.min_m[1] <= y <= self.max_m[1]

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "name": self.name,
            "units": self.units,
            "source": self.source,
            "min_m": list(self.min_m),
            "max_m": list(self.max_m),
            "size_m": [round(v, 3) for v in self.size_m],
            "floor_z_m": self.floor_z_m,
            "ceiling_z_m": self.ceiling_z_m,
            "floor_area_m2": round(self.floor_area_m2, 2),
        }
        if self.seen_mask is not None:
            out["seen_area_m2"] = round(self.seen_mask.seen_area_m2, 1)
            out["capture_scale_evidence"] = dict(self.seen_mask.scale_evidence)
        return out


@dataclass(frozen=True)
class SensorPosition:
    """One registered device.

    ``position_sigma_m`` is the positional uncertainty. It is ``None`` for synthetic
    placements — not 0.0, which would claim perfect knowledge of a made-up coordinate.
    """

    device_id: int
    device_name: str
    alias: str
    position_m: Tuple[float, float, float]
    position_source: str
    position_sigma_m: Optional[float] = None

    @property
    def is_synthetic(self) -> bool:
        return self.position_source.startswith("synthetic")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "device_id": self.device_id,
            "device_name": self.device_name,
            "alias": self.alias,
            "position_m": [round(v, 3) for v in self.position_m],
            "position_source": self.position_source,
            "position_sigma_m": self.position_sigma_m,
        }


@dataclass(frozen=True)
class Registration:
    """The frame plus every registered device, and how much to trust the pair."""

    frame: Frame
    devices: List[SensorPosition]
    status: str                      # "synthetic" | "surveyed" | "mixed"
    capture: Dict[str, Any] = dc_field(default_factory=dict)

    @property
    def is_synthetic(self) -> bool:
        return self.status != "surveyed"

    def by_device_id(self) -> Dict[int, SensorPosition]:
        return {d.device_id: d for d in self.devices}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "status": self.status,
            "frame": self.frame.to_dict(),
            "capture": dict(self.capture),
            "devices": [d.to_dict() for d in self.devices],
        }


# ---------------------------------------------------------------------------
# The frame, derived from the building model
# ---------------------------------------------------------------------------

def frame_from_ifc(path: Optional[str] = None) -> Optional[Frame]:
    """Build the world frame from the parsed IFC model, or ``None`` if unavailable.

    The bbox is the model's world-space extent in millimetres; the floor elevation comes
    from the lowest storey. Parsing the model is expensive (it retains every entity to
    resolve placements) but ``ifc_store`` caches by file mtime+size, and the IFC executor
    has usually paid that cost already.
    """
    try:
        from ifc_model.ifc_store import get_ifc_facts

        facts = get_ifc_facts(path or ifc_model_path())
    except Exception:
        return None

    dims = getattr(facts, "dimensions", None)
    if not isinstance(dims, dict) or not dims.get("min") or not dims.get("max"):
        return None

    lo = [float(v) / _MM_PER_M for v in dims["min"]]
    hi = [float(v) / _MM_PER_M for v in dims["max"]]

    # Storey elevations are the authority on where the floor is; the bbox minimum is the
    # underside of the slab, which is not a surface anyone stands on.
    storeys = [s for s in (getattr(facts, "storeys", None) or []) if s.get("elevation") is not None]
    floor_z = min(float(s["elevation"]) / _MM_PER_M for s in storeys) if storeys else lo[2]
    ceiling_z = hi[2]
    if len(storeys) > 1:
        elevations = sorted(float(s["elevation"]) / _MM_PER_M for s in storeys)
        ceiling_z = min(ceiling_z, elevations[1])

    return Frame(
        name="ifc_world",
        units="m",
        source=f"{Path(path or ifc_model_path()).name} world coordinates via ifc_model.ifc_geometry",
        min_m=(lo[0], lo[1], lo[2]),
        max_m=(hi[0], hi[1], hi[2]),
        floor_z_m=round(floor_z, 3),
        ceiling_z_m=round(ceiling_z, 3),
    )


def frame_from_splat(path: Optional[str] = None, ifc_path: Optional[str] = None) -> Optional[Frame]:
    """Build the working frame from the Gaussian-splat capture, if one is available.

    The IFC facts are passed through so ``splat_asset`` can cross-check the decoded height
    against the parsed floor-to-floor height — the measurement that establishes the capture
    is metric rather than assuming it.
    """
    from spatial.splat_asset import get_splat_summary

    facts = None
    try:
        from ifc_model.ifc_store import get_ifc_facts

        facts = get_ifc_facts(ifc_path or ifc_model_path())
    except Exception:
        facts = None

    summary = get_splat_summary(path, ifc_facts=facts)
    if summary is None:
        return None

    return Frame(
        name="splat_capture",
        units="m",
        source=(
            f"{Path(summary.path).name} ({summary.gaussian_count:,} gaussians, "
            f"{summary.generator}); metric scale confirmed against IFC floor-to-floor"
            if summary.scale_evidence.get("metric_scale_confirmed")
            else f"{Path(summary.path).name} ({summary.gaussian_count:,} gaussians)"
        ),
        min_m=summary.bounds_min_m,
        max_m=summary.bounds_max_m,
        floor_z_m=summary.floor_z_m,
        ceiling_z_m=summary.ceiling_z_m,
        seen_mask=summary,
    )


def _fallback_frame() -> Frame:
    """A plain 10 x 15 x 3 m box, used only when the IFC model cannot be parsed.

    Marked in ``source`` so nothing downstream can mistake it for building geometry.
    """
    return Frame(
        name="fallback_box",
        units="m",
        source="fallback: IFC model unavailable, nominal room box",
        min_m=(0.0, 0.0, 0.0),
        max_m=(10.0, 15.0, 3.0),
        floor_z_m=0.0,
        ceiling_z_m=3.0,
    )


# ---------------------------------------------------------------------------
# Synthetic placement
# ---------------------------------------------------------------------------

def _best_candidate_points(
    n: int,
    bounds: Tuple[float, float, float, float],
    seed: int,
    candidates: int = 40,
    accept=None,
) -> List[Tuple[float, float]]:
    """Spread ``n`` points over a region by Mitchell's best-candidate rule.

    Uniform random placement clumps, and a clumped layout makes the interpolation look
    worse than a real deployment would — installers spread sensors out. Best-candidate
    is a two-line approximation of a Poisson-disk sample and needs no extra dependency.

    ``accept`` rejects candidates outside the real floor (the capture's seen-mask), so a
    placeholder sensor lands in space the capture actually saw rather than inside a wall.
    """
    x0, y0, x1, y1 = bounds
    rng = random.Random(seed)
    points: List[Tuple[float, float]] = []
    for _ in range(n):
        best: Optional[Tuple[float, float]] = None
        best_d = -1.0
        for _ in range(candidates * 8):
            p = (rng.uniform(x0, x1), rng.uniform(y0, y1))
            if accept is not None and not accept(p[0], p[1]):
                continue
            if not points:
                best, best_d = p, 0.0
                break
            d = min(math.dist(p, q) for q in points)
            if d > best_d:
                best, best_d = p, d
        if best is None:   # nothing acceptable found — fall back to the centre
            best = ((x0 + x1) / 2, (y0 + y1) / 2)
        points.append(best)
    return points


def synthesize_positions(devices: Sequence[Dict[str, Any]], frame: Frame) -> List[SensorPosition]:
    """Place devices at seeded pseudo-positions inside the room envelope.

    Deterministic in the device ids: sorting by id before placing means adding a device
    later does not reshuffle the ones already placed, so a map does not silently change
    identity between runs.
    """
    ordered = sorted(devices, key=lambda d: int(d.get("device_id") or 0))
    x0 = frame.min_m[0] + _WALL_INSET_M
    y0 = frame.min_m[1] + _WALL_INSET_M
    x1 = frame.max_m[0] - _WALL_INSET_M
    y1 = frame.max_m[1] - _WALL_INSET_M
    pts = _best_candidate_points(
        len(ordered), (x0, y0, x1, y1), _PLACEMENT_SEED,
        accept=(frame.was_seen if frame.seen_mask is not None else None),
    )
    z = frame.floor_z_m + _MOUNT_HEIGHT_M
    return [
        SensorPosition(
            device_id=int(d.get("device_id") or 0),
            device_name=str(d.get("device_name") or ""),
            alias=str(d.get("device_alias") or d.get("device_name") or ""),
            position_m=(round(px, 3), round(py, 3), round(z, 3)),
            position_source="synthetic_seeded",
            position_sigma_m=None,
        )
        for d, (px, py) in zip(ordered, pts)
    ]


# ---------------------------------------------------------------------------
# Load / build / persist
# ---------------------------------------------------------------------------

def _parse_registration(raw: Dict[str, Any]) -> Optional[Registration]:
    try:
        f = raw["frame"]
        # The seen-mask is not serialized into this file — it is a 40 x 60 grid derived
        # from a 45 MB asset, and duplicating it here would let the two drift. It is
        # re-attached from the capture's own cached summary, and its absence is not fatal:
        # a registration without a capture simply falls back to bounding-box containment.
        # Restoring it matters, though. Without it the frame loaded from disk had
        # ``seen_mask=None``, so ``in_domain`` was never passed to the field and the
        # coverage gate quietly degraded to "is a sensor nearby" on every real request —
        # the file-loaded path is the only one production uses.
        seen_mask = None
        if str(f.get("name") or "") == "splat_capture":
            try:
                from spatial.splat_asset import get_splat_summary

                seen_mask = get_splat_summary()
            except Exception:
                seen_mask = None

        frame = Frame(
            name=str(f.get("name") or "ifc_world"),
            units=str(f.get("units") or "m"),
            source=str(f.get("source") or ""),
            min_m=tuple(float(v) for v in f["min_m"]),          # type: ignore[arg-type]
            max_m=tuple(float(v) for v in f["max_m"]),          # type: ignore[arg-type]
            floor_z_m=float(f.get("floor_z_m", 0.0)),
            ceiling_z_m=float(f.get("ceiling_z_m", 0.0)),
            seen_mask=seen_mask,
        )
        devices = [
            SensorPosition(
                device_id=int(d["device_id"]),
                device_name=str(d.get("device_name") or ""),
                alias=str(d.get("alias") or d.get("device_name") or ""),
                position_m=tuple(float(v) for v in d["position_m"]),   # type: ignore[arg-type]
                position_source=str(d.get("position_source") or "unknown"),
                position_sigma_m=(
                    float(d["position_sigma_m"]) if d.get("position_sigma_m") is not None else None
                ),
            )
            for d in raw.get("devices") or []
        ]
    except (KeyError, TypeError, ValueError):
        return None

    # ``status`` is recomputed from the devices rather than trusted from the file: a
    # hand-edited file that says "surveyed" while half its devices are seeded would
    # otherwise upgrade fiction to measurement with one word.
    sources = {d.position_source for d in devices}
    if not devices:
        status = str(raw.get("status") or "synthetic")
    elif sources == {"surveyed"}:
        status = "surveyed"
    elif any(s == "surveyed" for s in sources):
        status = "mixed"
    else:
        status = "synthetic"

    return Registration(
        frame=frame, devices=devices, status=status, capture=dict(raw.get("capture") or {})
    )


def load_registration(path: Optional[Path] = None) -> Optional[Registration]:
    """Read the tracked registration file, or ``None`` when it is absent/unreadable."""
    p = path or REGISTRATION_PATH
    try:
        with open(p, "r", encoding="utf-8") as fh:
            return _parse_registration(json.load(fh))
    except (OSError, json.JSONDecodeError):
        return None


def registration_from_config(ifc_path: Optional[str] = None) -> Optional[Registration]:
    """Build the registration from ``lab_config.json`` — surveyed positions, not guesses.

    This is the path that retires the placeholder story. The config carries device
    positions somebody placed in a viewer against the room model, so ``position_source``
    is ``surveyed`` and ``status`` becomes ``surveyed`` — which switches off every
    "locations are provisional" disclosure downstream, correctly, because they no longer
    are.

    Positions arrive in room space (Y-up) and are converted to the spatial layer's
    internal frame (Z-up, shared with the capture) on the way in. Getting that swap wrong
    would put every sensor on a wall at ceiling height and still look superficially
    plausible, so it happens once, here, rather than at each use.
    """
    from spatial.lab_space import load_lab_space, room_to_splat

    lab = load_lab_space()
    if lab is None or not lab.sensors:
        return None

    frame = frame_from_splat(ifc_path=ifc_path) or frame_from_ifc(ifc_path) or _fallback_frame()
    devices = [
        SensorPosition(
            device_id=s.device_id,
            device_name=s.device_name,
            alias=s.alias,
            position_m=room_to_splat(s.position_m),
            position_source="surveyed",
            # Placed in a viewer against the room model rather than laser-measured, so the
            # uncertainty is the placement precision, not zero. Stated rather than omitted:
            # it propagates into every field estimate.
            position_sigma_m=0.25,
        )
        for s in lab.sensors
    ]

    summary = frame.seen_mask
    capture: Dict[str, Any] = {
        "config": "spatial/lab_config.json",
        "config_source": lab.source,
        "config_generated_at": lab.generated_at,
        "frame_source": frame.name,
        "zones": [z.to_dict() for z in lab.zones],
        "room_box_size_m": list(lab.box_size_m),
    }
    if summary is not None:
        capture.update({
            "splat_asset": Path(summary.path).name,
            "gaussian_count": summary.gaussian_count,
            "seen_area_m2": round(summary.seen_area_m2, 1),
            "scale_evidence": dict(summary.scale_evidence),
        })
    return Registration(frame=frame, devices=devices, status="surveyed", capture=capture)


def build_registration(
    devices: Sequence[Dict[str, Any]], ifc_path: Optional[str] = None
) -> Registration:
    """Build a fresh synthetic registration for the given device snapshot.

    The frame comes from the capture when there is one — it bounds the room and carries the
    seen-mask — and from the IFC model otherwise. ``status`` describes the *device
    positions*, which are seeded either way; a real frame does not make a guessed position
    a measured one, and conflating the two is precisely the claim this module exists to
    keep separate.
    """
    frame = frame_from_splat(ifc_path=ifc_path) or frame_from_ifc(ifc_path) or _fallback_frame()
    positions = synthesize_positions(devices, frame)
    summary = frame.seen_mask
    capture: Dict[str, Any] = {
        "splat_asset": None,
        "captured_on": None,
        "frame_source": frame.name,
        "note": (
            "Device positions are seeded placeholders. Replace position_source with "
            "'surveyed' once each device is located in the capture."
        ),
    }
    if summary is not None:
        capture.update({
            "splat_asset": Path(summary.path).name,
            "gaussian_count": summary.gaussian_count,
            "generator": summary.generator,
            "seen_area_m2": round(summary.seen_area_m2, 1),
            "scale_evidence": dict(summary.scale_evidence),
            "ifc_alignment": dict(summary.ifc_alignment),
            "yaw_deg": summary.yaw_deg,
        })
    return Registration(
        frame=frame, devices=positions, status="synthetic", capture=capture
    )


def save_registration(reg: Registration, path: Optional[Path] = None) -> Path:
    p = path or REGISTRATION_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(reg.to_dict(), fh, indent=2)
        fh.write("\n")
    return p


def get_registration(
    devices: Optional[Sequence[Dict[str, Any]]] = None, ifc_path: Optional[str] = None
) -> Optional[Registration]:
    """The registration to use for a query: the tracked file, else a synthetic build.

    Falling back to a build rather than returning ``None`` keeps the executor runnable on
    a fresh checkout. It cannot smuggle in a false claim, because the build is stamped
    ``synthetic`` and the executor renders that stamp into its answer.
    """
    # The authored config outranks the persisted file: it carries surveyed positions, and
    # a stale seeded registration on disk must never shadow them.
    reg = registration_from_config(ifc_path)
    if reg and reg.devices:
        return reg
    reg = load_registration()
    if reg and reg.devices:
        return reg
    if not devices:
        return None
    return build_registration(devices, ifc_path)
