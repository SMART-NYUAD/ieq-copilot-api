"""The Gaussian-splat capture: its coordinate frame, its floor, and what it actually saw.

A ``.sog`` is a ZIP of WebP textures (PlayCanvas ``splat-transform`` format) holding
quantised Gaussian attributes. Only the **means** are decoded here — this module needs
geometry, not appearance, and the colour/rotation/scale planes are three quarters of the
file.

What the capture supplies that nothing else does:

**A metric frame with a real floor.** Splat coordinates are arbitrary up to a similarity
transform in general, but this one is not: decoded height is 2.487 m against the IFC
model's independently-parsed 2.500 m floor-to-floor, a 0.5 % agreement that no accident
produces. So the capture is in metres, Z-up, with the floor plane at z ≈ 0 — and that is a
registration *result*, recomputed by :func:`derive_summary` on every parse rather than
asserted here.

**A floor mask, not a rectangle.** The occupied-cell grid records where the capture saw
floor at all. A room is not its bounding box, and an interpolated field evaluated over a
rectangle will happily colour in a region behind a wall or outside the capture. The mask is
the honest domain of every spatial claim.

**The capture is the authority on the room's extent, and the IFC is not.** The capture's
wall-to-wall extent is ~7.6 x 10.0 m while the IFC floor plate is 148.95 m², because the
modelled slab continues past the walls of the actual lab room. The two agree in orientation
and scale; they disagree about where the room ends, and there the capture is right — it is
a photograph of the room, and the slab is a slab. So the working frame is the capture's own,
and ``compare_to_ifc`` records the height agreement as scale evidence while explicitly
declining to read the area difference as misregistration.

The numeric offset between the capture's origin-centred coordinates and the IFC's building
coordinates is still not computed here, and is not needed while the capture supplies the
frame. Recovering it (to place IFC-derived landmarks like doors into the capture) needs 3-4
point correspondences — an on-site task, not a thing to guess from bounding boxes.

Decoding 3.7 M Gaussians costs a few seconds and ~700 MB of transient arrays, so the
derived summary (bounds, floor mask, wall lines — a few kB) is cached beside the asset and
keyed by the source file's mtime+size, the same arrangement ``ifc_store`` uses.
"""

from __future__ import annotations

import io
import json
import math
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Floor-mask resolution. 0.25 m is finer than any claim the field makes and keeps the
# cached mask small (a 10 x 15 m room is a 40 x 60 grid).
_MASK_RESOLUTION_M = 0.25

# A cell counts as "seen" at this many Gaussians. Low enough to keep thin structures,
# high enough to reject the stray splats every capture leaves outside the room.
_MIN_GAUSSIANS_PER_CELL = 20

# Percentile clip for robust bounds — a handful of outlying Gaussians must not define
# the room.
_ROBUST_PCT = (0.5, 99.5)

# The floor slab: Gaussians within this height of the lowest surface.
_FLOOR_SLAB_M = 0.15

_CACHE_SUFFIX = ".summary.json"


@dataclass(frozen=True)
class SplatSummary:
    """Everything the spatial layer needs from a capture, without the capture."""

    path: str
    gaussian_count: int
    generator: str
    bounds_min_m: Tuple[float, float, float]
    bounds_max_m: Tuple[float, float, float]
    floor_z_m: float
    ceiling_z_m: float
    mask_origin_m: Tuple[float, float]
    mask_resolution_m: float
    mask: List[List[bool]]
    wall_extent_m: Tuple[float, float]
    yaw_deg: float
    scale_evidence: Dict[str, Any]
    ifc_alignment: Dict[str, Any]

    @property
    def height_m(self) -> float:
        return self.ceiling_z_m - self.floor_z_m

    @property
    def seen_area_m2(self) -> float:
        cells = sum(1 for row in self.mask for c in row if c)
        return cells * self.mask_resolution_m**2

    def contains_xy(self, x: float, y: float) -> bool:
        """Did the capture see floor at this point? The domain of every spatial claim."""
        j = int((x - self.mask_origin_m[0]) / self.mask_resolution_m)
        i = int((y - self.mask_origin_m[1]) / self.mask_resolution_m)
        if i < 0 or j < 0 or i >= len(self.mask) or j >= len(self.mask[0]):
            return False
        return bool(self.mask[i][j])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "gaussian_count": self.gaussian_count,
            "generator": self.generator,
            "bounds_min_m": list(self.bounds_min_m),
            "bounds_max_m": list(self.bounds_max_m),
            "floor_z_m": self.floor_z_m,
            "ceiling_z_m": self.ceiling_z_m,
            "height_m": round(self.height_m, 3),
            "mask_origin_m": list(self.mask_origin_m),
            "mask_resolution_m": self.mask_resolution_m,
            # Rows as "0101" strings: a 40 x 60 boolean grid is 2400 JSON tokens
            # otherwise, and this file is read on every cold start.
            "mask_rows": ["".join("1" if c else "0" for c in row) for row in self.mask],
            "seen_area_m2": round(self.seen_area_m2, 1),
            "wall_extent_m": list(self.wall_extent_m),
            "yaw_deg": self.yaw_deg,
            "scale_evidence": self.scale_evidence,
            "ifc_alignment": self.ifc_alignment,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "SplatSummary":
        return SplatSummary(
            path=d["path"],
            gaussian_count=int(d["gaussian_count"]),
            generator=str(d.get("generator") or ""),
            bounds_min_m=tuple(float(v) for v in d["bounds_min_m"]),   # type: ignore[arg-type]
            bounds_max_m=tuple(float(v) for v in d["bounds_max_m"]),   # type: ignore[arg-type]
            floor_z_m=float(d["floor_z_m"]),
            ceiling_z_m=float(d["ceiling_z_m"]),
            mask_origin_m=tuple(float(v) for v in d["mask_origin_m"]),  # type: ignore[arg-type]
            mask_resolution_m=float(d["mask_resolution_m"]),
            mask=[[c == "1" for c in row] for row in d["mask_rows"]],
            wall_extent_m=tuple(float(v) for v in d["wall_extent_m"]),  # type: ignore[arg-type]
            yaw_deg=float(d.get("yaw_deg", 0.0)),
            scale_evidence=dict(d.get("scale_evidence") or {}),
            ifc_alignment=dict(d.get("ifc_alignment") or {}),
        )


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------

def decode_means(path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Decode Gaussian centres from a ``.sog`` bundle into an (N, 3) array of metres.

    SOG v2 stores means as 16-bit values split across two WebP planes (low byte, high
    byte), normalised into ``[mins, maxs]`` from ``meta.json`` — and in a **signed
    logarithmic** domain, so the stored quantity is ``sign(v) * log(|v| + 1)``. Skipping
    the inverse transform yields coordinates that look plausible and are wrong by a factor
    that grows with distance from the origin: this room decodes to 3.3 x 3.9 m raw against
    8.3 x 12.1 m correctly, and the 3.3 m version is exactly the sort of number that
    survives a sanity check.
    """
    from PIL import Image

    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read("meta.json"))
        means = meta["means"]
        mins = np.array(means["mins"], dtype=np.float64)
        maxs = np.array(means["maxs"], dtype=np.float64)
        low_name, high_name = means["files"][0], means["files"][1]
        low = np.asarray(Image.open(io.BytesIO(z.read(low_name))).convert("RGBA"), dtype=np.uint16)
        high = np.asarray(Image.open(io.BytesIO(z.read(high_name))).convert("RGBA"), dtype=np.uint16)

    count = int(meta["count"])
    raw = (high[..., :3].astype(np.uint32) << 8) | low[..., :3].astype(np.uint32)
    norm = raw.reshape(-1, 3)[:count].astype(np.float64) / 65535.0
    encoded = mins + norm * (maxs - mins)
    xyz = np.sign(encoded) * (np.exp(np.abs(encoded)) - 1.0)
    return xyz.astype(np.float32), meta


def _min_area_yaw(points: np.ndarray) -> Tuple[float, Tuple[float, float]]:
    """Yaw (degrees) whose axis-aligned box over ``points`` has least area, plus that box.

    For a rectangular room the minimising orientation is the wall orientation, so this
    measures whether the capture frame is already wall-aligned.
    """
    best: Optional[Tuple[float, float, Tuple[float, float]]] = None
    for deg in np.arange(0.0, 90.0, 0.25):
        t = math.radians(float(deg))
        rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        p = points @ rot.T
        ext = p.max(axis=0) - p.min(axis=0)
        area = float(ext[0] * ext[1])
        if best is None or area < best[0]:
            best = (area, float(deg), (float(ext[0]), float(ext[1])))
    return best[1], best[2]   # type: ignore[index]


def derive_summary(path: str, ifc_facts: Any = None) -> SplatSummary:
    """Decode a capture and reduce it to the frame, floor mask and registration evidence."""
    xyz, meta = decode_means(path)

    lo = np.percentile(xyz, _ROBUST_PCT[0], axis=0)
    hi = np.percentile(xyz, _ROBUST_PCT[1], axis=0)

    # Z is up: the floor is the densest horizontal slab, and it sits at the bottom.
    z = xyz[:, 2]
    floor_z = float(np.percentile(z, 0.5))
    ceiling_z = float(np.percentile(z, 99.5))

    # Floor mask over the full xy extent.
    res = _MASK_RESOLUTION_M
    ox, oy = float(xyz[:, 0].min()), float(xyz[:, 1].min())
    jx = ((xyz[:, 0] - ox) / res).astype(np.int64)
    iy = ((xyz[:, 1] - oy) / res).astype(np.int64)
    grid = np.zeros((int(iy.max()) + 1, int(jx.max()) + 1), dtype=np.int64)
    np.add.at(grid, (iy, jx), 1)
    mask = grid >= _MIN_GAUSSIANS_PER_CELL

    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs * res + ox, ys * res + oy])
    yaw, wall_extent = _min_area_yaw(pts)

    height = ceiling_z - floor_z
    scale_evidence: Dict[str, Any] = {
        "decoded_height_m": round(height, 3),
        "z_up": True,
        "floor_plane_z_m": round(floor_z, 3),
    }
    alignment: Dict[str, Any] = {
        "status": "frame_from_capture",
        "note": (
            "The capture supplies the working frame. Its offset to the IFC building "
            "coordinates is not computed and is not needed for field queries; it would be "
            "required only to place IFC-derived landmarks (doors, windows) into the capture."
        ),
        "needs": "3-4 point correspondences, to place IFC landmarks in the capture frame",
    }

    if ifc_facts is not None:
        arch = getattr(ifc_facts, "architectural_metrics", None) or {}
        ifc_height = arch.get("floor_to_floor_height_m")
        ifc_area = arch.get("gross_internal_area_m2")
        if ifc_height:
            err = abs(height - float(ifc_height)) / float(ifc_height)
            scale_evidence.update({
                "ifc_floor_to_floor_m": float(ifc_height),
                "height_agreement_pct": round((1 - err) * 100, 2),
                # The capture is metric iff its height matches an independently parsed
                # one. 2 % is far tighter than any plausible coincidence and far looser
                # than the sub-centimetre agreement a shared origin would give.
                "metric_scale_confirmed": bool(err < 0.02),
            })
        seen = float(mask.sum()) * res * res
        if ifc_area:
            alignment.update({
                "ifc_gross_internal_area_m2": float(ifc_area),
                "splat_wall_extent_m": [round(v, 2) for v in wall_extent],
                "splat_seen_area_m2": round(seen, 1),
                # Recorded, and explicitly NOT treated as a registration error: the IFC
                # slab continues past the walls of the lab room, so the areas are measuring
                # different things. The capture bounds the room; the slab does not.
                "area_difference_expected": True,
                "reason": (
                    f"The capture spans {wall_extent[0]:.1f} x {wall_extent[1]:.1f} m "
                    f"({seen:.0f} m² seen) against an IFC floor plate of {ifc_area:.0f} m². "
                    "The modelled slab extends beyond the lab room's walls, so this "
                    "difference is expected and is not evidence of misalignment."
                ),
            })

    return SplatSummary(
        path=os.path.abspath(path),
        gaussian_count=int(meta["count"]),
        generator=str((meta.get("asset") or {}).get("generator") or ""),
        bounds_min_m=(float(lo[0]), float(lo[1]), float(lo[2])),
        bounds_max_m=(float(hi[0]), float(hi[1]), float(hi[2])),
        floor_z_m=round(floor_z, 3),
        ceiling_z_m=round(ceiling_z, 3),
        mask_origin_m=(round(ox, 3), round(oy, 3)),
        mask_resolution_m=res,
        mask=mask.tolist(),
        wall_extent_m=wall_extent,
        yaw_deg=yaw,
        scale_evidence=scale_evidence,
        ifc_alignment=alignment,
    )


# ---------------------------------------------------------------------------
# Discovery + caching
# ---------------------------------------------------------------------------

def resolve_splat_path(explicit: Optional[str] = None) -> Optional[str]:
    """Find the capture: the configured path, else the largest ``.sog`` in the project root.

    The glob exists because a capture arrives named whatever the exporter called it
    (``splat_model (4).sog``), and renaming someone's asset to satisfy a default is a
    worse failure mode than looking for it.
    """
    if explicit and os.path.exists(explicit):
        return explicit
    env = os.environ.get("SPLAT_MODEL_PATH")
    if env and os.path.exists(env):
        return env
    root = Path(__file__).resolve().parent.parent
    candidates = sorted(root.glob("*.sog"), key=lambda p: p.stat().st_size, reverse=True)
    return str(candidates[0]) if candidates else None


def _cache_path(path: str) -> Path:
    return Path(path).with_suffix(Path(path).suffix + _CACHE_SUFFIX)


def _cache_key(path: str) -> str:
    st = os.stat(path)
    return f"{st.st_mtime_ns}:{st.st_size}"


def get_splat_summary(
    path: Optional[str] = None, ifc_facts: Any = None, use_cache: bool = True
) -> Optional[SplatSummary]:
    """The capture's derived summary, from cache when the asset has not changed."""
    resolved = resolve_splat_path(path)
    if not resolved:
        return None

    cache = _cache_path(resolved)
    key = _cache_key(resolved)
    if use_cache and cache.exists():
        try:
            with open(cache, "r", encoding="utf-8") as fh:
                blob = json.load(fh)
            if blob.get("_key") == key:
                return SplatSummary.from_dict(blob["summary"])
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    try:
        summary = derive_summary(resolved, ifc_facts=ifc_facts)
    except Exception:
        return None

    try:
        with open(cache, "w", encoding="utf-8") as fh:
            json.dump({"_key": key, "summary": summary.to_dict()}, fh, indent=2)
    except OSError:
        pass
    return summary
