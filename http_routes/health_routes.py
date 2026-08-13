"""Health and root endpoints."""

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool

from executors.sensors_endpoint import get_sensor_latest
from http_routes.auth import require_api_key

router = APIRouter()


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
