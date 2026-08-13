"""Render the Gaussian splat to images, so something can look at the room.

This module exists because of a design objection that is correct: a spatial assistant that
knows only coordinates has not earned the capture. "The hotspot is at x=-3.7, y=-4.5" is a
worse sentence than "the hotspot is in the north-east corner", and both are worse than "the
hotspot is by the door" — and only the last requires a photorealistic capture at all. A
floor plan gives you geometry. What the splat uniquely holds is *appearance*: what the room
actually contains and what those things look like.

To get at it, something has to see the room. That is what this renders for — views suitable
for a vision-language model to identify objects in, with the camera pose recorded so a 2-D
detection can be pushed back into 3-D (see ``spatial.landmarks``).

**Point splatting, not the real thing.** A correct 3DGS rasteriser evaluates and alpha-
composites anisotropic Gaussians per pixel. This projects each Gaussian to a point, sizes it
from its world scale, and composites back-to-front with a Z-buffer. That is enough to
produce a recognisable photograph of a room, which is the whole requirement here — nothing
downstream measures radiometry, it only needs to be able to tell a chair from a door. Doing
it in NumPy keeps the dependency footprint at what the project already installs.

Views are cached as PNGs beside the asset, keyed by the source file's mtime+size, because
3.7 M Gaussians is several seconds per view and the landmark pass is a build-time step.
"""

from __future__ import annotations

import io
import json
import math
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Rendered view size. Large enough for a VLM to resolve objects, small enough to encode
# into a prompt without the request getting silly.
DEFAULT_SIZE = (1024, 768)

# A Gaussian's on-screen radius is clamped to this many pixels: the long tail of huge
# background splats otherwise paints over the whole frame. Kept small deliberately — the
# first pass used 14 px over the *mean* of the three axis scales and produced a bubble
# mosaic in which the room's structure was visible but no object was identifiable, which
# defeats the point of rendering at all. Most Gaussians here are flat discs (median axis
# scales 5 mm / 4.9 mm / 1.2 mm), so the mean overstates the on-screen footprint by roughly
# 3x and the smallest axis is the one that governs how sharp a surface looks.
_MAX_SPLAT_PX = 5

# Footprint multiplier on the Gaussian's second-smallest axis scale.
_SPLAT_SIGMA = 1.5

# Gaussians fainter than this contribute nothing and cost a sort.
_MIN_ALPHA = 0.08


@dataclass(frozen=True)
class Camera:
    """A pinhole camera in the splat's own frame (Z-up)."""

    name: str
    eye: Tuple[float, float, float]
    target: Tuple[float, float, float]
    up: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    fov_deg: float = 70.0
    width: int = DEFAULT_SIZE[0]
    height: int = DEFAULT_SIZE[1]

    def view_matrix(self) -> np.ndarray:
        eye = np.array(self.eye, dtype=np.float64)
        target = np.array(self.target, dtype=np.float64)
        up = np.array(self.up, dtype=np.float64)
        fwd = target - eye
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, up)
        nr = np.linalg.norm(right)
        if nr < 1e-8:                       # looking straight along `up`
            right = np.array([1.0, 0.0, 0.0])
        else:
            right /= nr
        true_up = np.cross(right, fwd)
        m = np.eye(4)
        m[0, :3], m[1, :3], m[2, :3] = right, true_up, fwd
        m[:3, 3] = -m[:3, :3] @ eye
        return m

    def focal_px(self) -> float:
        return (self.height / 2.0) / math.tan(math.radians(self.fov_deg) / 2.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name, "eye": list(self.eye), "target": list(self.target),
            "up": list(self.up), "fov_deg": self.fov_deg,
            "width": self.width, "height": self.height, "focal_px": round(self.focal_px(), 3),
        }


def load_splat_arrays(path: str) -> Dict[str, np.ndarray]:
    """Decode positions, colours, opacities and scales from a ``.sog``."""
    from PIL import Image
    from spatial.splat_asset import decode_means

    xyz, meta = decode_means(path)
    n = int(meta["count"])
    with zipfile.ZipFile(path) as z:
        sh0 = np.asarray(Image.open(io.BytesIO(z.read(meta["sh0"]["files"][0]))).convert("RGBA"))
        scl = np.asarray(Image.open(io.BytesIO(z.read(meta["scales"]["files"][0]))).convert("RGBA"))

    sh_cb = np.array(meta["sh0"]["codebook"], dtype=np.float32)
    sh_idx = sh0.reshape(-1, 4)[:n]
    # DC term of the spherical-harmonic colour, converted to linear RGB by the standard
    # 3DGS constant. The alpha plane rides in the same texture.
    rgb = np.clip(0.5 + 0.28209479177387814 * sh_cb[sh_idx[:, :3]], 0.0, 1.0)
    alpha = sh_idx[:, 3].astype(np.float32) / 255.0

    sc_cb = np.array(meta["scales"]["codebook"], dtype=np.float32)
    scales = np.exp(sc_cb[scl.reshape(-1, 4)[:n][:, :3]])

    return {"xyz": xyz, "rgb": rgb.astype(np.float32), "alpha": alpha,
            "scales": scales.astype(np.float32)}


def render(arrays: Dict[str, np.ndarray], cam: Camera, background: float = 0.0) -> np.ndarray:
    """Render one view. Returns an (H, W, 3) uint8 image.

    Back-to-front painter's algorithm with per-splat square footprints. Sorting 3.7 M
    depths dominates the cost and is what keeps occlusion roughly correct — without it
    the far wall paints over the near furniture.
    """
    xyz, rgb, alpha, scales = arrays["xyz"], arrays["rgb"], arrays["alpha"], arrays["scales"]

    keep = alpha >= _MIN_ALPHA
    P = xyz[keep].astype(np.float64)
    C = rgb[keep]
    A = alpha[keep]
    # Second-smallest axis: these Gaussians are mostly flat discs lying on surfaces, so the
    # mean of all three axes describes a blob the splat is not.
    S = np.sort(scales[keep], axis=1)[:, 1] * _SPLAT_SIGMA

    view = cam.view_matrix()
    cam_xyz = (view[:3, :3] @ P.T).T + view[:3, 3]
    depth = cam_xyz[:, 2]
    front = depth > 0.05
    cam_xyz, C, A, S, depth = cam_xyz[front], C[front], A[front], S[front], depth[front]

    f = cam.focal_px()
    u = (cam_xyz[:, 0] / depth) * f + cam.width / 2.0
    v = (-cam_xyz[:, 1] / depth) * f + cam.height / 2.0
    radius = np.clip((S / depth) * f, 0.5, _MAX_SPLAT_PX)

    inside = (u > -_MAX_SPLAT_PX) & (u < cam.width + _MAX_SPLAT_PX) & \
             (v > -_MAX_SPLAT_PX) & (v < cam.height + _MAX_SPLAT_PX)
    u, v, C, A, S, depth, radius = (
        u[inside], v[inside], C[inside], A[inside], S[inside], depth[inside], radius[inside]
    )

    order = np.argsort(-depth)              # far to near
    u, v, C, A, radius = u[order], v[order], C[order], A[order], radius[order]

    img = np.full((cam.height, cam.width, 3), background, dtype=np.float32)
    ui, vi = np.rint(u).astype(np.int64), np.rint(v).astype(np.int64)
    ri = np.rint(radius).astype(np.int64)

    # Composite in radius bands so each band is one vectorised scatter rather than a
    # per-splat Python loop; within a band the far-to-near order is preserved.
    for r in range(0, _MAX_SPLAT_PX + 1):
        band = ri == r
        if not np.any(band):
            continue
        bu, bv, bc, ba = ui[band], vi[band], C[band], A[band]
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy > r * r:
                    continue
                yy, xx = bv + dy, bu + dx
                ok = (yy >= 0) & (yy < cam.height) & (xx >= 0) & (xx < cam.width)
                if not np.any(ok):
                    continue
                yo, xo, co, ao = yy[ok], xx[ok], bc[ok], ba[ok][:, None]
                img[yo, xo] = img[yo, xo] * (1.0 - ao) + co * ao

    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def orbit_cameras(
    bounds_min: Sequence[float],
    bounds_max: Sequence[float],
    count: int = 8,
    height_frac: float = 0.55,
    inset: float = 0.30,
    fov_deg: float = 90.0,
) -> List[Camera]:
    """Cameras ringing the room's centre, each looking outward at a wall.

    Outward-facing rather than inward: a camera at the centre looking at a wall sees that
    wall's furniture at usable scale, while an inward ring mostly photographs the middle of
    the floor from eight angles. The room's contents are around its edges.

    The field of view is wide (90 degrees) so adjacent cameras OVERLAP. That overlap is not
    redundancy — it is the entire confidence signal downstream. An object appearing in one
    view is one model's opinion; the same object in three overlapping views, whose rays
    converge on one point, is corroborated by geometry the model does not control. At 70
    degrees with eight cameras the frusta barely met and 44 of 52 landmarks came back
    single-view, which is to say unchecked.
    """
    lo = np.array(bounds_min, dtype=float)
    hi = np.array(bounds_max, dtype=float)
    centre = (lo + hi) / 2.0
    eye_z = lo[2] + (hi[2] - lo[2]) * height_frac
    rx = (hi[0] - lo[0]) / 2.0 * inset
    ry = (hi[1] - lo[1]) / 2.0 * inset

    cams: List[Camera] = []
    for i in range(count):
        a = 2 * math.pi * i / count
        eye = (centre[0] + rx * math.cos(a), centre[1] + ry * math.sin(a), eye_z)
        # Look outward, at wall height slightly below the camera.
        target = (
            centre[0] + (hi[0] - lo[0]) * math.cos(a),
            centre[1] + (hi[1] - lo[1]) * math.sin(a),
            eye_z - 0.15 * (hi[2] - lo[2]),
        )
        cams.append(Camera(name=f"orbit_{i:02d}_{int(math.degrees(a)):03d}deg",
                           eye=eye, target=target, fov_deg=fov_deg))
    return cams


def overhead_camera(
    bounds_min: Sequence[float], bounds_max: Sequence[float], fov_deg: float = 90.0
) -> Camera:
    """A single top-down view — the layout shot, for reading zones and furniture blocks."""
    lo = np.array(bounds_min, dtype=float)
    hi = np.array(bounds_max, dtype=float)
    centre = (lo + hi) / 2.0
    span = max(hi[0] - lo[0], hi[1] - lo[1])
    height = hi[2] + (span / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    return Camera(
        name="overhead", eye=(centre[0], centre[1], height),
        target=(centre[0], centre[1], lo[2]), up=(0.0, 1.0, 0.0), fov_deg=fov_deg,
    )


def render_view_set(
    splat_path: str,
    out_dir: Path,
    *,
    orbit: int = 8,
    include_overhead: bool = True,
    size: Tuple[int, int] = DEFAULT_SIZE,
) -> Dict[str, Any]:
    """Render the standard view set and write PNGs plus a manifest of camera poses.

    The manifest is what makes the renders useful rather than decorative: a 2-D box in
    ``orbit_03.png`` means nothing until the pose that produced it is known.
    """
    from PIL import Image

    from spatial.splat_asset import get_splat_summary

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = get_splat_summary(splat_path)
    if summary is None:
        raise RuntimeError("could not summarise the splat asset")

    arrays = load_splat_arrays(splat_path)
    lo, hi = summary.bounds_min_m, summary.bounds_max_m

    cams = orbit_cameras(lo, hi, count=orbit)
    if include_overhead:
        cams.append(overhead_camera(lo, hi))
    cams = [
        Camera(name=c.name, eye=c.eye, target=c.target, up=c.up, fov_deg=c.fov_deg,
               width=size[0], height=size[1])
        for c in cams
    ]

    views: List[Dict[str, Any]] = []
    for cam in cams:
        img = render(arrays, cam)
        rel = f"{cam.name}.png"
        Image.fromarray(img).save(out_dir / rel)
        views.append({**cam.to_dict(), "file": rel})

    manifest = {
        "splat": os.path.abspath(splat_path),
        "gaussian_count": summary.gaussian_count,
        "bounds_min_m": list(lo),
        "bounds_max_m": list(hi),
        "floor_z_m": summary.floor_z_m,
        "views": views,
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest
