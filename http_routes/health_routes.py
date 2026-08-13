"""Health and root endpoints."""

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse

from executors.sensors_endpoint import get_sensor_latest
from http_routes.auth import require_api_key

router = APIRouter()

_DEBUG_PAGE = Path(__file__).resolve().parent.parent / "static" / "spatial_debug.html"


@router.get("/")
async def root():
    return {
        "message": "Environment Cards RAG API",
        "version": "3.0.0",
        "endpoints": {
            "query": "POST /query - Routed query endpoint",
            "query_stream": "POST /query/stream - Routed streaming query",
            "health": "GET /health - Health check",
            "roles": "GET /roles - Stakeholder roles accepted by /query",
        },
    }


@router.get("/health")
async def health():
    return {"status": "healthy"}


@router.get("/roles", dependencies=[Depends(require_api_key)])
async def roles():
    """The stakeholder roles ``/query`` accepts, for a client to render a selector from.

    Served rather than documented-only so a frontend does not hardcode a closed vocabulary
    that then drifts away from ``prompting/roles.py``.
    """
    from core_settings import default_stakeholder_role
    from prompting.roles import role_catalog

    return {"roles": role_catalog(), "default": default_stakeholder_role()}


@router.get("/sensors/latest/{space}", dependencies=[Depends(require_api_key)])
async def sensors_latest(space: str):
    return await run_in_threadpool(get_sensor_latest, space)


@router.get("/spatial/field/{space}/{metric}", dependencies=[Depends(require_api_key)])
async def spatial_field(space: str, metric: str):
    """The interpolated sensor field for one metric — the viewer's heatmap overlay.

    Serves the same computed analysis the ``spatial_query`` branch narrates, so the map the
    user sees and the sentence they read cannot disagree. The frontend needs this as a
    standalone GET because the overlay is also togglable without asking a question.

    Cells outside sensor coverage carry ``null`` rather than an interpolated number, and
    ``registration_status`` states whether the positions are surveyed or placeholders — a
    map drawn from seeded coordinates must be badged as one.
    """
    from core_settings import slugify_space
    from executors.db_support import api_client
    from executors.spatial_executor import analyse, build_render_payload
    from spatial.registration import get_registration

    def _load():
        slug = slugify_space(space)
        devices = api_client.fetch_heatmap_metrics(slug)
        registration = get_registration(devices)
        if not devices or registration is None:
            return {"available": False, "error": "no positioned sensor readings for this space"}
        analysis = analyse("", devices, registration, metric_type=metric)
        return {"space": slug, **build_render_payload(analysis)}

    return await run_in_threadpool(_load)


@router.get("/spatial/scene/{space}", dependencies=[Depends(require_api_key)])
async def spatial_scene(space: str, metric: str = "temperature"):
    """Everything a viewer needs to draw the spatial layer over the splat, in ROOM space.

    One call rather than four, and every coordinate already converted out of the capture's
    frame by the same ``R_x(270)`` the frontend applies to the splat itself
    (``SPLAT_TEMP_TILT_X``). The server and the screen must agree about where things are;
    handing the client raw capture coordinates and asking it to rotate them is how they
    stop agreeing.

    Returns the sensors with their live values, the authored zones, the objects identified
    in the capture, and the interpolated field grid — enough to render markers, zone boxes,
    landmark pins and a heatmap without any further round-trips.
    """
    from core_settings import slugify_space
    from executors.db_support import api_client
    from executors.spatial_executor import analyse
    from spatial.lab_space import SPLAT_TILT_X_DEG, load_lab_space, splat_to_room
    from spatial.landmarks import load_landmarks
    from spatial.registration import get_registration

    def _load():
        slug = slugify_space(space)
        devices = api_client.fetch_heatmap_metrics(slug)
        registration = get_registration(devices)
        if not devices or registration is None:
            return {"available": False, "error": "no positioned sensor readings"}

        analysis = analyse("", devices, registration, metric_type=metric)
        lab = load_lab_space()
        frame = registration.frame

        sensors = [
            {
                "device_id": s["device_id"],
                "alias": s["alias"],
                "position_m": [round(v, 3) for v in splat_to_room(s["position_m"])],
                "value": s["value"],
                "unit": s["unit"],
                "timestamp": s["timestamp"],
            }
            for s in analysis.get("sensors", [])
        ]
        excluded = [
            {"alias": e["alias"], "reason": e["reason"]}
            for e in analysis.get("excluded", [])
        ]

        # The field grid is sampled in the capture frame; ship its cells as room-space
        # points so the client plots them without knowing the convention.
        grid = analysis.get("grid") or {}
        points = []
        for j, yv in enumerate(grid.get("y_m") or []):
            for i, xv in enumerate(grid.get("x_m") or []):
                val = grid["values"][j][i]
                if val is None:
                    continue
                rx, ry, rz = splat_to_room((xv, yv, frame.floor_z_m + 1.2))
                points.append([round(rx, 2), round(rz, 2), val])

        return {
            "available": True,
            "space": slug,
            "metric": analysis.get("metric"),
            "metric_display": analysis.get("metric_display"),
            "unit": analysis.get("unit"),
            "registration_status": analysis.get("registration_status"),
            "frame": {
                "convention": "room space: x right, y up, z depth; metres",
                "splat_tilt_x_deg": SPLAT_TILT_X_DEG,
                "model_box": (
                    {"center": list(lab.box_center_m), "size": list(lab.box_size_m)}
                    if lab else None
                ),
                "captured_floor_m2": (
                    round(frame.seen_mask.seen_area_m2, 1) if frame.seen_mask else None
                ),
            },
            "sensors": sensors,
            "excluded_sensors": excluded,
            "zones": [z.to_dict() for z in (lab.zones if lab else [])],
            "landmarks": [
                L.to_dict() for L in load_landmarks() if L.corroborated
            ],
            "field": {
                "room_mean": analysis.get("room_mean"),
                "spread": analysis.get("spread"),
                "method": analysis.get("method"),
                "coverage_fraction": analysis.get("coverage_fraction"),
                "value_min": grid.get("value_min"),
                "value_max": grid.get("value_max"),
                "resolves_gradient": (analysis.get("field_diagnostics") or {}).get(
                    "resolves_gradient"
                ),
                "points_xzv": points,
            },
        }

    return await run_in_threadpool(_load)


@router.get("/spatial/regions", dependencies=[Depends(require_api_key)])
async def spatial_regions():
    """The referring regions that currently resolve, and the frame they live in.

    A client asking "how is the air near the window?" gets an abstention; this is how it
    can know in advance what it *can* ask about.
    """
    from spatial.regions import NORTH_AXIS, NORTH_AXIS_ASSUMED, available_regions
    from spatial.registration import get_registration

    def _load():
        reg = get_registration()
        if reg is None:
            return {"available": False, "error": "no registration"}
        return {
            "available": True,
            "registration_status": reg.status,
            "frame": reg.frame.to_dict(),
            "north_axis": NORTH_AXIS,
            "north_axis_assumed": NORTH_AXIS_ASSUMED,
            "regions": available_regions(reg.frame),
        }

    return await run_in_threadpool(_load)


@router.get("/spatial/asset")
async def spatial_asset():
    """Serve the ``.sog`` capture to the debug viewer.

    Unauthenticated and deliberately local-only in spirit: it is a ~45 MB static asset for
    a debug page, and gating it behind the API key would mean teaching a plain <script> tag
    to send headers. Production serves the capture from the asset bucket instead — this
    exists so the debug page works against a checkout with no bucket credentials.
    """
    from spatial.splat_asset import resolve_splat_path

    path = resolve_splat_path()
    if not path:
        raise HTTPException(status_code=404, detail="no .sog capture found")
    return FileResponse(path, media_type="application/octet-stream")


@router.get("/debug/spatial", response_class=HTMLResponse)
async def spatial_debug_page():
    """The splat + chat debug viewer. Ask a question, watch what it points at."""
    if not _DEBUG_PAGE.exists():
        raise HTTPException(status_code=404, detail="debug page not installed")
    return HTMLResponse(_DEBUG_PAGE.read_text(encoding="utf-8"))


@router.get("/ifc/summary", dependencies=[Depends(require_api_key)])
async def ifc_summary():
    """Debug: parsed structured summary of the IFC building model."""
    from core_settings import ifc_model_path
    from ifc_model.ifc_store import get_ifc_summary

    def _load():
        try:
            return {"available": True, **get_ifc_summary(ifc_model_path())}
        except FileNotFoundError:
            return {"available": False, "error": "IFC model file not found"}

    return await run_in_threadpool(_load)
