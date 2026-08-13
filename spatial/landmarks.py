"""What is actually in the room: objects identified in the capture, located in 3-D.

This is the module that makes the splat worth having. Everything else in ``spatial/`` works
from a floor plan: a bounding box, cardinal halves, sensor coordinates. A user does not
think in coordinates — they think *by the door*, *near the printer*, *at my desk* — and a
system that can only say "x = -3.7, y = -4.5, the north-east corner" has spent 45 MB of
capture to reproduce what a rectangle already told it.

The pipeline, run offline and cached:

    render views (splat_render)  ->  a VLM names objects and boxes them in 2-D
                                 ->  each box is back-projected into the Gaussian cloud
                                 ->  detections are merged across views into landmarks
                                 ->  landmarks.json, in room space

**Back-projection is where a 2-D label becomes a place.** A bounding box is a direction from
a known camera, nothing more. Casting that ray into the Gaussian cloud and taking the
*front* surface it meets — the near mode of the depth distribution of the Gaussians close to
the ray, not the mean — recovers the distance. The mean is wrong here in a specific way: a
ray through a chair also passes through the wall behind it, and averaging places the chair
inside the wall.

**Multi-view agreement is the confidence, not the VLM's self-report.** A model asked how
sure it is will say 0.85 about a hallucination. An object seen from three camera positions,
whose three back-projected rays converge on the same cubic metre, is corroborated by
geometry that the model does not control. Detections that appear once are kept but marked
``single_view``, and the executor treats them accordingly.

Landmarks are written to ``spatial/landmarks.json`` and are reviewable: this is a build-time
artefact produced by a model, so it is a file a human can read and correct, not a hidden
inference re-run per request.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

LANDMARKS_PATH = Path(__file__).resolve().parent / "landmarks.json"

# Angular half-width around the back-projection ray, in radians. Gaussians within this
# cone of the ray are candidates for the surface it hits.
_RAY_CONE_RAD = math.radians(1.2)

# The front surface is the near end of the depth distribution along the ray. A hard
# minimum would latch onto a stray floater, so a low percentile is used instead.
_FRONT_SURFACE_PCT = 15.0

# Detections from different views merge into one landmark when their 3-D points fall
# within this distance and their labels agree.
_MERGE_RADIUS_M = 1.6

# Labels that name the room or the render rather than a thing inside it.
_SCENE_LABELS = {
    "building", "store", "room", "interior", "scene", "wall", "floor", "ceiling",
    "background", "space", "laboratory", "lab", "office", "warehouse", "shop",
}

_VLM_PROMPT = (
    "This image is a render of a REAL INDOOR RESEARCH LABORATORY, reconstructed from a 3D "
    "Gaussian splat scan. It is grainy and speckled — that is a rendering artefact, not fog "
    "or weather. You are looking at the INSIDE of one room: walls, a structural column, "
    "workbenches, shelving, lab equipment, furniture.\n\n"
    "Identify each distinct physical OBJECT or piece of FURNITURE you can see inside this "
    "room. Use specific indoor-lab nouns (e.g. workbench, shelving unit, monitor, chair, "
    "desk, cabinet, trolley, column, door, whiteboard, 3d printer, storage bin, sink, "
    "fridge, server rack, projector, window). Do NOT label whole scenes ('building', "
    "'store', 'room') — only objects within the room. Do not guess at objects you cannot "
    "see; an empty list is a valid answer.\n\n"
    '"Return JSON: {"objects": [{"label": "<noun>", "bbox_1000": [x0,y0,x1,y1], '
    '"confidence": 0.0-1.0}]}\n'
    "bbox_1000 uses integer coordinates 0-1000 with (0,0) at the top-left of the image."
)


@dataclass(frozen=True)
class Detection:
    """One object seen in one view, with the 3-D point its box back-projects to."""

    label: str
    view: str
    bbox_1000: Tuple[int, int, int, int]
    vlm_confidence: float
    position_m: Optional[Tuple[float, float, float]]
    depth_m: Optional[float]
    support: int = 0            # Gaussians near the ray


@dataclass(frozen=True)
class Landmark:
    """An object in the room, merged across the views that saw it."""

    key: str
    label: str
    position_m: Tuple[float, float, float]      # room space
    radius_m: float
    views: List[str] = dc_field(default_factory=list)
    detections: int = 1
    vlm_confidence: float = 0.0
    spread_m: float = 0.0
    # Share of this cluster's confidence held by the winning label. Below ~0.6 the cameras
    # disagreed about what the thing is, and naming it in an answer would be a guess.
    label_agreement: float = 1.0
    alternatives: List[str] = dc_field(default_factory=list)

    @property
    def single_view(self) -> bool:
        return len(set(self.views)) < 2

    @property
    def contested(self) -> bool:
        """Other labels were proposed at this location and together outweigh the winner.

        Separate from corroboration on purpose. ``views`` already counts only the cameras
        that voted for the WINNING label, so a landmark can be strongly corroborated and
        contested at once: the two doors in this lab were each seen as a door from three
        independent cameras, while the 1.6 m merge radius also swept in nearby whiteboard
        and wall detections that diluted the vote to 0.4-0.5.
        """
        return self.label_agreement < 0.5

    @property
    def corroborated(self) -> bool:
        """Was the winning label seen from more than one camera? The bar for naming it.

        This deliberately does NOT require high ``label_agreement``. An earlier version did
        (``>= 0.6``) and it suppressed both real doors — three-camera detections at the
        exact same spot — because their cluster also contained other objects. Agreement
        measures how crowded the neighbourhood is; it is not evidence against the thing
        that was actually seen three times. Crowding is reported via ``contested`` and the
        answer hedges accordingly, rather than the landmark vanishing.
        """
        return not self.single_view

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "position_m": [round(v, 3) for v in self.position_m],
            "radius_m": round(self.radius_m, 2),
            "views": sorted(set(self.views)),
            "detections": self.detections,
            "vlm_confidence": round(self.vlm_confidence, 3),
            "spread_m": round(self.spread_m, 3),
            "label_agreement": round(self.label_agreement, 3),
            "alternatives": list(self.alternatives),
            "single_view": self.single_view,
            "corroborated": self.corroborated,
            "contested": self.contested,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Landmark":
        return Landmark(
            key=d["key"], label=d["label"],
            position_m=tuple(float(v) for v in d["position_m"]),   # type: ignore[arg-type]
            radius_m=float(d.get("radius_m", 1.0)),
            views=list(d.get("views") or []),
            detections=int(d.get("detections", 1)),
            vlm_confidence=float(d.get("vlm_confidence", 0.0)),
            spread_m=float(d.get("spread_m", 0.0)),
            label_agreement=float(d.get("label_agreement", 1.0)),
            alternatives=list(d.get("alternatives") or []),
        )


# ---------------------------------------------------------------------------
# The VLM pass
# ---------------------------------------------------------------------------

def _extract_json(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Read the model's JSON from ``response`` or ``thinking``.

    Vision models on this host route structured output into ``thinking`` when the request
    asks for JSON, leaving ``response`` empty — so reading only the documented field
    silently yields nothing at all.
    """
    for key in ("response", "thinking"):
        text = str(payload.get(key) or "").strip()
        if not text:
            continue
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if m:
                try:
                    return json.loads(m.group())
                except json.JSONDecodeError:
                    continue
    return None


def detect_objects(
    image_path: Path, *, model: str = "qwen3-vl:8b", base_url: Optional[str] = None,
    timeout: float = 600.0,
) -> List[Dict[str, Any]]:
    """Ask the vision model what is in one rendered view."""
    import httpx

    from core_settings import ollama_base_url

    url = (base_url or ollama_base_url()).rstrip("/")
    img = base64.b64encode(image_path.read_bytes()).decode()
    try:
        resp = httpx.post(
            f"{url}/api/generate", timeout=timeout,
            json={
                "model": model, "prompt": _VLM_PROMPT, "images": [img], "stream": False,
                "format": "json", "think": False,
                "options": {"temperature": 0.1, "num_predict": 1500},
            },
        )
        resp.raise_for_status()
    except Exception:
        return []

    data = _extract_json(resp.json()) or {}
    out: List[Dict[str, Any]] = []
    for obj in data.get("objects") or []:
        label = str(obj.get("label") or "").strip().lower()
        box = obj.get("bbox_1000") or obj.get("bbox")
        if not label or label in _SCENE_LABELS or not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            coords = [float(v) for v in box]
        except (TypeError, ValueError):
            continue
        # Tolerate a model that normalised to 0-1 despite being asked for 0-1000.
        if max(coords) <= 1.5:
            coords = [c * 1000.0 for c in coords]
        x0, y0, x1, y1 = coords
        if x1 <= x0 or y1 <= y0:
            continue
        out.append({
            "label": label,
            "bbox_1000": (int(x0), int(y0), int(x1), int(y1)),
            "confidence": float(obj.get("confidence") or 0.5),
        })
    return out


# ---------------------------------------------------------------------------
# 2-D box -> 3-D point
# ---------------------------------------------------------------------------

def backproject(
    xyz: np.ndarray, cam: Dict[str, Any], bbox_1000: Sequence[float]
) -> Tuple[Optional[np.ndarray], Optional[float], int]:
    """Cast a ray through a box centre and return where it first meets the cloud.

    Returns ``(point, depth, support)``. ``support`` is how many Gaussians lay near the
    ray — a detection the geometry does not corroborate returns few, and is dropped by the
    caller rather than being placed somewhere plausible.
    """
    eye = np.array(cam["eye"], dtype=np.float64)
    target = np.array(cam["target"], dtype=np.float64)
    up = np.array(cam["up"], dtype=np.float64)

    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    nr = np.linalg.norm(right)
    right = np.array([1.0, 0.0, 0.0]) if nr < 1e-8 else right / nr
    true_up = np.cross(right, fwd)

    cx = (bbox_1000[0] + bbox_1000[2]) / 2.0 / 1000.0 * cam["width"]
    cy = (bbox_1000[1] + bbox_1000[3]) / 2.0 / 1000.0 * cam["height"]
    f = float(cam["focal_px"])
    dx = (cx - cam["width"] / 2.0) / f
    dy = -(cy - cam["height"] / 2.0) / f

    ray = fwd + dx * right + dy * true_up
    ray /= np.linalg.norm(ray)

    rel = xyz - eye
    along = rel @ ray
    ahead = along > 0.15
    if not np.any(ahead):
        return None, None, 0
    rel_a, along_a = rel[ahead], along[ahead]
    perp = np.linalg.norm(rel_a - np.outer(along_a, ray), axis=1)
    near = perp <= (along_a * math.tan(_RAY_CONE_RAD) + 0.05)
    support = int(near.sum())
    if support < 12:
        return None, None, support

    depths = along_a[near]
    depth = float(np.percentile(depths, _FRONT_SURFACE_PCT))
    return eye + ray * depth, depth, support


# ---------------------------------------------------------------------------
# Merge + persist
# ---------------------------------------------------------------------------

def _label_key(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def merge_detections(detections: Sequence[Detection]) -> List[Landmark]:
    """Cluster detections by PLACE first, then decide what each place is called.

    Clustering by label first looked natural and was wrong. Two cameras looking at the same
    corner from different angles disagree about what they see, so a single spot came back
    as three landmarks — *workbench*, *shelving unit* and *chair*, all at (-1.98, 0.72,
    -4.63) — and another was both *column* and *monitor*. Label-first clustering cannot
    notice that, because it never compares detections that disagree; it just emits each
    one. Space-first does: co-located detections form one cluster, the labels inside it
    compete on summed confidence, and the losers are recorded as ``alternatives`` rather
    than promoted to landmarks of their own.

    Disagreement is kept rather than hidden. A place several cameras saw but could not
    agree on is a real fact about the capture, and ``label_agreement`` reports it so the
    executor can decline to say "by the workbench" about somewhere that might be a chair.
    """
    located = [d for d in detections if d.position_m is not None]
    if not located:
        return []

    # Space-first clustering, strongest support first so cluster centres start on the
    # best-corroborated detections rather than on whatever came back from view 0.
    clusters: List[List[Detection]] = []
    for d in sorted(located, key=lambda x: -x.support):
        placed = False
        for cluster in clusters:
            centre = np.mean([c.position_m for c in cluster], axis=0)
            if float(np.linalg.norm(np.array(d.position_m) - centre)) <= _MERGE_RADIUS_M:
                cluster.append(d)
                placed = True
                break
        if not placed:
            clusters.append([d])

    landmarks: List[Landmark] = []
    used_keys: Dict[str, int] = {}
    for cluster in clusters:
        # Which label does this place have? Summed confidence, so two cameras agreeing at
        # 0.7 beat one camera asserting 0.95.
        weight: Dict[str, float] = {}
        views_for: Dict[str, set] = {}
        for c in cluster:
            k = _label_key(c.label)
            weight[k] = weight.get(k, 0.0) + c.vlm_confidence
            views_for.setdefault(k, set()).add(c.view)
        winner = max(weight, key=lambda k: (weight[k], len(views_for[k])))
        agreement = weight[winner] / sum(weight.values())

        winning = [c for c in cluster if _label_key(c.label) == winner]
        pts = np.array([c.position_m for c in winning], dtype=float)
        centre = pts.mean(axis=0)
        spread = float(np.linalg.norm(pts - centre, axis=1).max()) if len(pts) > 1 else 0.0

        n = used_keys.get(winner, 0) + 1
        used_keys[winner] = n
        landmarks.append(Landmark(
            key=winner if n == 1 else f"{winner}_{n}",
            label=winning[0].label,
            position_m=(float(centre[0]), float(centre[1]), float(centre[2])),
            # A landmark is a region, not a point: its radius is how far the views
            # disagreed, floored at arm's reach so "near the door" means something.
            radius_m=max(1.0, spread + 0.5),
            views=[c.view for c in winning],
            detections=len(winning),
            vlm_confidence=float(np.mean([c.vlm_confidence for c in winning])),
            spread_m=spread,
            label_agreement=round(agreement, 3),
            alternatives=sorted(
                (k for k in weight if k != winner), key=lambda k: -weight[k]
            )[:3],
        ))
    landmarks.sort(key=lambda L: (-len(set(L.views)), -L.vlm_confidence))
    return landmarks


def load_landmarks(path: Optional[Path] = None) -> List[Landmark]:
    p = path or LANDMARKS_PATH
    try:
        with open(p, "r", encoding="utf-8") as fh:
            blob = json.load(fh)
        return [Landmark.from_dict(d) for d in blob.get("landmarks") or []]
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return []


def save_landmarks(
    landmarks: Sequence[Landmark], meta: Dict[str, Any], path: Optional[Path] = None
) -> Path:
    p = path or LANDMARKS_PATH
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(
            {"version": 1, "meta": meta, "landmarks": [L.to_dict() for L in landmarks]},
            fh, indent=2,
        )
        fh.write("\n")
    return p
