"""Room space: the one frame the whole spatial layer speaks.

Three sources describe this lab and none of them agree on axes:

    lab_config.json   Y-up, footprint centroid at origin, floor at y=0, metres.
                      Carries the SURVEYED sensor positions and the named zones.
    the .sog capture  Z-up, origin near the room centre, floor at z~0, metres.
    smart.ifc         Z-up, building coordinates in millimetres, floor at z=-7200.

``lab_config.json`` wins, because it is the only one that is both metric and *authored* —
someone placed those sensors in a viewer and rebased them, and its ``metadata.source``
records the exact rebase (delta -10.595, 7.200, 11.721) that carries IFC building
coordinates into it. That delta is independently corroborated: the IFC world bbox centre
computed from ``ifc_geometry`` is (10.596, 11.721) with the lowest storey at -7.200 m, which
is the same numbers with the sign flipped. The two files were built from the same model.

The capture needs only an axis relabel to join them — it is already metric (its decoded
height matches the IFC floor-to-floor to 0.5 %) and already wall-aligned (its minimum-area
footprint rectangle sits at yaw 0). Splat Z is up, room Y is up, so:

    room_x = splat_x        room_y = splat_z        room_z = splat_y

**What is assumed and what is measured.** That the capture is metric, floor-referenced and
wall-aligned is measured. That its X maps to room X rather than to room Z, and with no 180
degree flip, is inferred from the extents fitting inside the room box on that assignment and
not on the alternatives — which is good evidence, not proof. A landmark table gives the
cheap check: once the capture says where the door is, anyone who knows the room can confirm
it in one glance, and a flip would put it on the wrong wall.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

CONFIG_PATH = Path(__file__).resolve().parent / "lab_config.json"


# The capture loads lying down and the viewer stands it up with a 270-degree rotation
# about X (`SPLAT_TEMP_TILT_X` in the frontend's splat/splatCamera.ts). Reproducing that
# exact rotation here is what keeps the server's coordinates and the user's screen talking
# about the same place.
#
#     R_x(270) : (x, y, z) -> (x, z, -y)
#
# The sign on the depth axis is the whole point. An earlier version relabelled the axes
# without it — (x, y, z) -> (x, z, y) — which is a MIRROR of the room, not a rotation. It
# survived every check that looked at extents, because a mirrored room has identical
# extents, and it put every landmark on the wrong end of the lab: the two doors came out at
# z = -5.48 when they are at z = +5.48. Nothing but a correspondence catches that, and the
# frontend's rotation constant is the correspondence.
SPLAT_TILT_X_DEG = 270.0


def splat_to_room(p: Sequence[float]) -> Tuple[float, float, float]:
    """Splat frame (Z-up, as captured) -> room space (Y-up), via R_x(270)."""
    return (float(p[0]), float(p[2]), -float(p[1]))


def room_to_splat(p: Sequence[float]) -> Tuple[float, float, float]:
    """Room space (Y-up) -> splat frame (Z-up). Inverse of :func:`splat_to_room`."""
    return (float(p[0]), -float(p[2]), float(p[1]))


@dataclass(frozen=True)
class Zone:
    """A named, authored region of the room — the frontend's zones, reused verbatim.

    These are worth more than the cardinal halves ``regions.py`` derives, because somebody
    who works in the room named them. "The meeting zone" is a place a person can be told to
    move away from; "the north-east quadrant" is a place they have to work out.
    """

    id: str
    name: str
    center_m: Tuple[float, float, float]
    size_m: Tuple[float, float, float]
    color: Optional[str] = None

    @property
    def bounds_xz(self) -> Tuple[float, float, float, float]:
        """Footprint as (x0, z0, x1, z1) in room space."""
        return (
            self.center_m[0] - self.size_m[0] / 2.0,
            self.center_m[2] - self.size_m[2] / 2.0,
            self.center_m[0] + self.size_m[0] / 2.0,
            self.center_m[2] + self.size_m[2] / 2.0,
        )

    def contains_xz(self, x: float, z: float) -> bool:
        x0, z0, x1, z1 = self.bounds_xz
        return x0 <= x <= x1 and z0 <= z <= z1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id, "name": self.name,
            "center_m": list(self.center_m), "size_m": list(self.size_m),
            "bounds_xz": [round(v, 3) for v in self.bounds_xz],
            "color": self.color,
        }


@dataclass(frozen=True)
class ConfiguredSensor:
    device_id: int
    device_name: str
    alias: str
    position_m: Tuple[float, float, float]
    rotation_y_deg: float = 0.0


@dataclass(frozen=True)
class LabSpace:
    """The room: its box, its authored zones, and its surveyed sensor placements."""

    slug: str
    name: str
    location: str
    box_center_m: Tuple[float, float, float]
    box_size_m: Tuple[float, float, float]
    zones: List[Zone]
    sensors: List[ConfiguredSensor]
    source: str
    generated_at: Optional[str] = None

    @property
    def bounds_xz(self) -> Tuple[float, float, float, float]:
        cx, _, cz = self.box_center_m
        sx, _, sz = self.box_size_m
        return (cx - sx / 2, cz - sz / 2, cx + sx / 2, cz + sz / 2)

    @property
    def floor_area_m2(self) -> float:
        return self.box_size_m[0] * self.box_size_m[2]

    def sensor_by_id(self) -> Dict[int, ConfiguredSensor]:
        return {s.device_id: s for s in self.sensors}

    def zone_at(self, x: float, z: float) -> Optional[Zone]:
        for zone in self.zones:
            if zone.contains_xz(x, z):
                return zone
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slug": self.slug, "name": self.name, "location": self.location,
            "box_center_m": list(self.box_center_m), "box_size_m": list(self.box_size_m),
            "bounds_xz": [round(v, 3) for v in self.bounds_xz],
            "floor_area_m2": round(self.floor_area_m2, 2),
            "zones": [z.to_dict() for z in self.zones],
            "sensor_count": len(self.sensors),
            "source": self.source,
            "generated_at": self.generated_at,
        }


def _xyz(d: Dict[str, Any]) -> Tuple[float, float, float]:
    return (float(d["x"]), float(d["y"]), float(d["z"]))


def load_lab_space(path: Optional[Path] = None) -> Optional[LabSpace]:
    """Read ``lab_config.json``, or ``None`` when it is absent/unreadable."""
    p = path or CONFIG_PATH
    try:
        with open(p, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None

    try:
        space = cfg.get("space") or {}
        box = cfg["model_box"]
        zones = [
            Zone(
                id=str(z.get("id") or ""), name=str(z.get("name") or ""),
                center_m=_xyz(z["center"]), size_m=_xyz(z["size"]),
                color=z.get("color"),
            )
            for z in cfg.get("zones") or []
        ]
        sensors = [
            ConfiguredSensor(
                device_id=int(s["device_id"]),
                device_name=str(s.get("device_name") or ""),
                alias=str(s.get("device_alias") or s.get("device_name") or ""),
                position_m=tuple(float(v) for v in s["position"]),   # type: ignore[arg-type]
                rotation_y_deg=float(s.get("rotation_y_deg") or 0.0),
            )
            for s in cfg.get("sensors") or []
        ]
    except (KeyError, TypeError, ValueError):
        return None

    return LabSpace(
        slug=str(space.get("slug") or "smart_lab"),
        name=str(space.get("name") or "Lab"),
        location=str(space.get("location") or ""),
        box_center_m=_xyz(box["center"]),
        box_size_m=_xyz(box["size"]),
        zones=zones,
        sensors=sensors,
        source=str((cfg.get("metadata") or {}).get("source") or "lab_config.json"),
        generated_at=(cfg.get("metadata") or {}).get("generated_at"),
    )
