"""Referring expressions → volumes in the world frame.

"Where is it hottest?" needs no region. "How is the air in the north half?" needs one, and
the answer is only as good as the volume the phrase resolved to.

**Resolution is a closed-vocabulary alias map, not LLM routing, and that is deliberate.**
It is the same arrangement the router already uses for viewer type, heatmap metric and
download format: the *intent* is LLM-decided, while a parameter drawn from a fixed
vocabulary is mapped deterministically from the resolved question. Reading
``resolved_question`` rather than the raw text is what keeps elliptical follow-ups working
("and the other side?"), because the router has already rewritten the reference.

**Three sources of place, in decreasing authority.**

1. **Authored zones** (``lab_config.json``) — "the work zone", "the meeting zone". Someone
   who works in the room named and bounded these, so they are ground truth and they are
   what occupants actually say.
2. **Landmarks identified in the capture** (``landmarks.json``) — "near the door", "by the
   workbench". A vision model named these and multi-view ray convergence placed them; only
   the corroborated ones (seen from 2+ cameras and agreed on) are offered, because a
   single camera's opinion is not a fact about the room.
3. **Cardinal partitions** of the room box — "the north half", "the centre". Derived from
   geometry alone, always available, and the least useful: nobody stands in a room thinking
   about its north-east quadrant.

The landmark tier is the reason the capture is worth its 45 MB. Tiers 1 and 3 need only a
floor plan; a photorealistic capture is what lets the system say "by the workbench", which
is how a person would say it.

**What is still not in the vocabulary abstains rather than approximating.** "Near the
window" remains the sharp case: the IFC model contains *zero* windows and the capture's
corroborated landmarks contain none either, so there is no window to be near. Resolving it
to the nearest cardinal half would produce a confident answer about a landmark that does
not exist — the spatial version of the fabrication this codebase keeps designing against.
``resolve_region`` returns an ``unresolved`` region naming what it would have needed, and
the executor reports that instead of substituting a different place.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field as dc_field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from spatial.registration import Frame


@dataclass(frozen=True)
class Region:
    """A named volume, or a phrase that could not be turned into one."""

    key: str
    label: str
    resolved: bool
    bounds_m: Optional[Tuple[float, float, float, float]] = None   # x0, y0, x1, y1
    reason: Optional[str] = None
    needs: Optional[str] = None
    source: str = "frame_partition"
    aliases: List[str] = dc_field(default_factory=list)
    # Provenance when the region came from a capture landmark, so an answer can say how
    # well corroborated the place it is naming actually is.
    landmark_key: Optional[str] = None
    landmark_views: int = 0
    landmark_confidence: float = 0.0
    # Other objects were detected at this location too. The place is real (multi-view), but
    # what it is called is less certain, and the answer should hedge the NAME not the value.
    landmark_contested: bool = False
    landmark_alternatives: List[str] = dc_field(default_factory=list)

    def sample_points(self, resolution_m: float = 0.5, max_points: int = 400) -> List[Tuple[float, float]]:
        """Grid points inside the region, for summarising the field over it."""
        if not self.bounds_m:
            return []
        x0, y0, x1, y1 = self.bounds_m
        nx = max(2, int(round((x1 - x0) / resolution_m)) + 1)
        ny = max(2, int(round((y1 - y0) / resolution_m)) + 1)
        while nx * ny > max_points:
            resolution_m *= 1.5
            nx = max(2, int(round((x1 - x0) / resolution_m)) + 1)
            ny = max(2, int(round((y1 - y0) / resolution_m)) + 1)
        return [
            (x0 + (x1 - x0) * i / (nx - 1), y0 + (y1 - y0) * j / (ny - 1))
            for j in range(ny)
            for i in range(nx)
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "resolved": self.resolved,
            "bounds_m": list(self.bounds_m) if self.bounds_m else None,
            "reason": self.reason,
            "needs": self.needs,
            "source": self.source,
            "landmark_key": self.landmark_key,
            "landmark_views": self.landmark_views,
            "landmark_confidence": round(self.landmark_confidence, 3) if self.landmark_confidence else 0.0,
            "landmark_contested": self.landmark_contested,
            "landmark_alternatives": list(self.landmark_alternatives),
        }


# The frame's +Y is treated as north. IFC carries a TrueNorth direction on the geometric
# representation context which this parser does not extract, so the mapping is an
# assumption and is reported as one — a room described as "the north half" when the model
# means east is wrong in a way no amount of interpolation accuracy fixes.
NORTH_AXIS = "+y"
NORTH_AXIS_ASSUMED = True

_HALF_SPECS: Dict[str, Tuple[str, Tuple[float, float, float, float]]] = {
    # key: (label, (x0_frac, y0_frac, x1_frac, y1_frac))
    "north_half": ("the north half", (0.0, 0.5, 1.0, 1.0)),
    "south_half": ("the south half", (0.0, 0.0, 1.0, 0.5)),
    "east_half": ("the east half", (0.5, 0.0, 1.0, 1.0)),
    "west_half": ("the west half", (0.0, 0.0, 0.5, 1.0)),
    "centre": ("the centre of the room", (0.3, 0.3, 0.7, 0.7)),
    "north_east": ("the north-east corner", (0.6, 0.6, 1.0, 1.0)),
    "north_west": ("the north-west corner", (0.0, 0.6, 0.4, 1.0)),
    "south_east": ("the south-east corner", (0.6, 0.0, 1.0, 0.4)),
    "south_west": ("the south-west corner", (0.0, 0.0, 0.4, 0.4)),
    "whole_room": ("the whole room", (0.0, 0.0, 1.0, 1.0)),
}

# Phrase → region key. Longest match wins, so "north east corner" beats "north".
_REGION_ALIASES: Dict[str, str] = {
    "north half": "north_half",
    "northern half": "north_half",
    "north side": "north_half",
    "north end": "north_half",
    "north of the room": "north_half",
    "north": "north_half",
    "south half": "south_half",
    "southern half": "south_half",
    "south side": "south_half",
    "south end": "south_half",
    "south": "south_half",
    "east half": "east_half",
    "eastern half": "east_half",
    "east side": "east_half",
    "east": "east_half",
    "west half": "west_half",
    "western half": "west_half",
    "west side": "west_half",
    "west": "west_half",
    "north east": "north_east",
    "north-east": "north_east",
    "northeast": "north_east",
    "north west": "north_west",
    "north-west": "north_west",
    "northwest": "north_west",
    "south east": "south_east",
    "south-east": "south_east",
    "southeast": "south_east",
    "south west": "south_west",
    "south-west": "south_west",
    "southwest": "south_west",
    "centre": "centre",
    "center": "centre",
    "middle": "centre",
    "middle of the room": "centre",
    "whole room": "whole_room",
    "entire room": "whole_room",
    "the room": "whole_room",
    "everywhere": "whole_room",
    "the lab": "whole_room",
    "the space": "whole_room",
}

# Phrases that name a physical landmark. Recognised so they can abstain informatively
# instead of falling through to "no region mentioned" and being answered room-wide.
_LANDMARK_TERMS: Dict[str, str] = {
    "window": "window positions (the IFC model contains zero windows)",
    "windows": "window positions (the IFC model contains zero windows)",
    "door": "door positions (parsed but not retained as world centroids)",
    "doors": "door positions (parsed but not retained as world centroids)",
    "entrance": "door positions (parsed but not retained as world centroids)",
    "printer": "an annotated volume for the 3D printer",
    "3d printer": "an annotated volume for the 3D printer",
    "desk": "annotated desk volumes",
    "my desk": "an annotated volume for the user's desk",
    "vent": "HVAC diffuser positions",
    "ac": "HVAC diffuser positions",
    "air conditioner": "HVAC diffuser positions",
    "radiator": "radiator positions",
    "whiteboard": "an annotated volume for the whiteboard",
    "kitchen": "an annotated volume for the kitchen area",
}

_NEAR_RE = re.compile(
    r"\b(near|next to|beside|by|around|close to|at|adjacent to)\b", re.IGNORECASE
)


def region_bounds(frame: Frame, key: str) -> Optional[Tuple[float, float, float, float]]:
    """Turn a fractional partition spec into absolute world-frame bounds."""
    spec = _HALF_SPECS.get(key)
    if not spec:
        return None
    _, (fx0, fy0, fx1, fy1) = spec
    x0, y0 = frame.min_m[0], frame.min_m[1]
    sx, sy, _ = frame.size_m
    return (x0 + sx * fx0, y0 + sy * fy0, x0 + sx * fx1, y0 + sy * fy1)


def whole_room(frame: Frame) -> Region:
    return Region(
        key="whole_room",
        label="the whole room",
        resolved=True,
        bounds_m=region_bounds(frame, "whole_room"),
        source="frame_partition",
    )


def _matched_alias(question: str) -> Optional[Tuple[str, str]]:
    q = question.lower()
    for phrase in sorted(_REGION_ALIASES, key=len, reverse=True):
        if re.search(rf"\b{re.escape(phrase)}\b", q):
            return phrase, _REGION_ALIASES[phrase]
    return None


def _matched_landmark(question: str) -> Optional[Tuple[str, str]]:
    q = question.lower()
    for term in sorted(_LANDMARK_TERMS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(term)}\b", q):
            return term, _LANDMARK_TERMS[term]
    return None


def _zone_region(zone, frame: Frame) -> Region:
    x0, z0, x1, z1 = zone.bounds_xz
    return Region(
        key=f"zone:{zone.id}", label=f"the {zone.name.lower()}", resolved=True,
        bounds_m=(x0, z0, x1, z1), source="authored_zone",
    )


def _landmark_region(lm, frame: Frame) -> Region:
    """A landmark's neighbourhood: a square of its radius about its position.

    Room space is (x right, y up, z depth) and the field works in the floor plane, so the
    footprint is x/z — taking x/y here would silently build a vertical slice and answer
    about a column of air above the object.
    """
    x, _, z = lm.position_m
    r = lm.radius_m
    return Region(
        key=f"landmark:{lm.key}", label=f"near the {lm.label}", resolved=True,
        bounds_m=(x - r, z - r, x + r, z + r), source="splat_landmark",
        landmark_key=lm.key, landmark_views=len(set(lm.views)),
        landmark_confidence=lm.vlm_confidence,
        landmark_contested=bool(getattr(lm, "contested", False)),
        landmark_alternatives=list(getattr(lm, "alternatives", []) or []),
    )


def _find_landmark(question: str, landmarks: Sequence[Any]) -> Tuple[Optional[Any], Optional[Any]]:
    """Match the question against identified landmarks: ``(usable, matched_but_weak)``.

    Only corroborated landmarks are usable. A single camera's detection is one model's
    opinion about a grainy render, and answering "the air by the 3D printer is fine" on
    that basis asserts both a measurement and an object, of which the object may not exist.

    The weak match is returned separately rather than discarded, because dropping it is a
    silent failure: "how is the air near the workbench?" then matched nothing at all, fell
    past every tier, and resolved to *the whole room* — reporting a room-wide figure as
    though it were about the workbench. Refusing needs the near-miss.
    """
    q = question.lower()
    usable: Optional[Any] = None
    weak: Optional[Any] = None
    for lm in sorted(landmarks, key=lambda L: -len(L.label)):
        if not re.search(rf"\b{re.escape(lm.label.lower())}\b", q):
            continue
        if getattr(lm, "corroborated", False):
            if usable is None:
                usable = lm
        elif weak is None:
            weak = lm
    return usable, weak


def resolve_region(
    question: str,
    frame: Frame,
    lab_space: Any = None,
    landmarks: Optional[Sequence[Any]] = None,
) -> Region:
    """Resolve the region a question refers to, in the tier order documented above.

    An authored zone or an identified landmark beats a cardinal alias whenever the question
    names one: "how is the air in the work zone, on the north side?" is asking about the
    work zone, and answering about the north half would silently substitute a different
    question. Between the two, the landmark wins only when the question pairs it with a
    proximity word — "the door" names a thing, "near the door" names a place.
    """
    q = question.lower()

    if lab_space is not None:
        for zone in getattr(lab_space, "zones", None) or []:
            if re.search(rf"\b{re.escape(zone.name.lower())}\b", q):
                return _zone_region(zone, frame)

    lm, weak = _find_landmark(question, landmarks or [])
    if lm is not None:
        return _landmark_region(lm, frame)

    if weak is not None:
        views = len(set(getattr(weak, "views", []) or []))
        return Region(
            key=f"landmark:{weak.key}", label=f"near the {weak.label}", resolved=False,
            reason="landmark_not_corroborated", source="splat_landmark",
            needs=(
                f"corroboration for '{weak.label}' — it was identified in only {views} "
                "camera view(s), or the views disagreed about what it is"
            ),
        )

    # Recognised as a landmark word, but not one this capture actually contains.
    unknown = _matched_landmark(question)
    if unknown and _NEAR_RE.search(question):
        term, needs = unknown
        return Region(
            key=f"landmark:{term.replace(' ', '_')}", label=f"near the {term}",
            resolved=False, reason="landmark_not_identified", needs=needs, source="landmark",
        )

    alias = _matched_alias(question)
    if alias:
        _, key = alias
        label, _ = _HALF_SPECS[key]
        return Region(
            key=key, label=label, resolved=True,
            bounds_m=region_bounds(frame, key), source="frame_partition",
        )

    if unknown:
        term, needs = unknown
        return Region(
            key=f"landmark:{term.replace(' ', '_')}", label=f"the {term}", resolved=False,
            reason="landmark_not_identified", needs=needs, source="landmark",
        )

    return whole_room(frame)


def available_places(
    frame: Frame, lab_space: Any = None, landmarks: Optional[Sequence[Any]] = None
) -> List[str]:
    """Every place name an answer is allowed to use, in tier order.

    This is the closed vocabulary handed to the answer model. Listing what may be said is
    what stopped it inventing "the wall opposite the main door" — a landmark that appears
    nowhere in the evidence — when asked where the hotspot was.
    """
    names: List[str] = []
    for zone in (getattr(lab_space, "zones", None) or []):
        names.append(f"the {zone.name.lower()}")
    for lm in (landmarks or []):
        if getattr(lm, "corroborated", False):
            names.append(f"near the {lm.label}")
    names.extend(label for _, (label, _) in _HALF_SPECS.items())
    return names


def mentions_region(question: str) -> bool:
    """Did the question name a place at all? Used to tell a where-question from a what-question."""
    return bool(_matched_alias(question) or _matched_landmark(question))


def available_regions(frame: Frame) -> List[Dict[str, Any]]:
    """Every region that can currently be resolved — served by the debug endpoint."""
    return [
        Region(key=key, label=label, resolved=True, bounds_m=region_bounds(frame, key)).to_dict()
        for key, (label, _) in _HALF_SPECS.items()
    ]


def opposing_region(key: str) -> Optional[str]:
    """The natural counterpart for a comparison ("is the north half worse than the south?")."""
    pairs = {
        "north_half": "south_half", "south_half": "north_half",
        "east_half": "west_half", "west_half": "east_half",
        "north_east": "south_west", "south_west": "north_east",
        "north_west": "south_east", "south_east": "north_west",
    }
    return pairs.get(key)


def comparison_regions(question: str, frame: Frame) -> Optional[Tuple[Region, Region]]:
    """Two regions when the question compares places, else ``None``.

    Detects an explicit pair ("north half versus south half") and the elliptical form
    ("is the north side worse than the rest?"), which resolves against the counterpart.
    """
    q = question.lower()
    if not re.search(r"\b(versus|vs\.?|compared? (?:to|with)|than|between|or)\b", q):
        return None

    found: List[str] = []
    for phrase in sorted(_REGION_ALIASES, key=len, reverse=True):
        for m in re.finditer(rf"\b{re.escape(phrase)}\b", q):
            key = _REGION_ALIASES[phrase]
            if key not in found and key != "whole_room":
                found.append(key)
            del m
    if len(found) >= 2:
        a, b = found[0], found[1]
    elif len(found) == 1:
        counterpart = opposing_region(found[0])
        if not counterpart:
            return None
        a, b = found[0], counterpart
    else:
        return None

    def _mk(key: str) -> Region:
        label, _ = _HALF_SPECS[key]
        return Region(key=key, label=label, resolved=True, bounds_m=region_bounds(frame, key))

    return _mk(a), _mk(b)
