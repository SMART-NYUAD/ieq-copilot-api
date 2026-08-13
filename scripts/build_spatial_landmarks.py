"""Build the landmark table: render the capture, ask a VLM what is in it, locate it in 3-D.

    python scripts/build_spatial_landmarks.py                 # full run
    python scripts/build_spatial_landmarks.py --orbit 12      # more views
    python scripts/build_spatial_landmarks.py --keep-views DIR

Offline and deliberately so. This calls a vision model several times and rasterises 3.7 M
Gaussians per view; it is a build step whose output — ``spatial/landmarks.json`` — is a
tracked, human-reviewable file. Nothing in the request path runs any of it.

Reviewable is the point. The landmark table is the one artefact here produced by a model
rather than computed, so it is written where a person can read it, correct a label, delete a
hallucination, or add the thing the model missed. A landmark nobody has checked still says
so: ``single_view`` marks the ones only one camera saw.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from spatial.landmarks import (  # noqa: E402
    Detection,
    backproject,
    detect_objects,
    merge_detections,
    save_landmarks,
)
from spatial.lab_space import splat_to_room  # noqa: E402
from spatial.splat_asset import resolve_splat_path  # noqa: E402
from spatial.splat_render import load_splat_arrays, render_view_set  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Identify objects in the splat and locate them")
    ap.add_argument("--splat", default=None, help="path to the .sog (default: auto-discover)")
    ap.add_argument("--orbit", type=int, default=8, help="number of outward-facing views")
    ap.add_argument("--model", default="qwen3-vl:8b", help="ollama vision model")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=960)
    ap.add_argument("--keep-views", default=None, help="write renders here instead of a temp dir")
    ap.add_argument("--dry-run", action="store_true", help="render and detect, do not write")
    args = ap.parse_args()

    splat = resolve_splat_path(args.splat)
    if not splat:
        print("No .sog capture found.")
        return 1
    print(f"Capture: {splat}")

    view_dir = Path(args.keep_views) if args.keep_views else Path(tempfile.mkdtemp(prefix="splat_views_"))
    try:
        print(f"Rendering {args.orbit} orbit views + overhead at {args.width}x{args.height} ...")
        manifest = render_view_set(
            splat, view_dir, orbit=args.orbit, size=(args.width, args.height)
        )
        arrays = load_splat_arrays(splat)
        xyz = arrays["xyz"].astype(np.float64)
        print(f"  {len(manifest['views'])} views, {len(xyz):,} gaussians")

        detections = []
        for view in manifest["views"]:
            # The overhead view is a layout shot: a VLM reads a top-down room poorly and
            # its boxes back-project down the vertical axis, where the "front surface" is
            # the floor rather than the object. Rendered for humans, skipped here.
            if view["name"] == "overhead":
                continue
            image = view_dir / view["file"]
            objects = detect_objects(image, model=args.model)
            print(f"  {view['name']}: {len(objects)} object(s)")
            for obj in objects:
                point, depth, support = backproject(xyz, view, obj["bbox_1000"])
                status = (
                    f"{obj['label']:<16} -> "
                    + (f"({point[0]:6.2f},{point[1]:6.2f},{point[2]:5.2f}) "
                       f"d={depth:4.1f}m support={support}"
                       if point is not None else f"no geometry (support={support})")
                )
                print(f"      {status}")
                detections.append(Detection(
                    label=obj["label"], view=view["name"], bbox_1000=obj["bbox_1000"],
                    vlm_confidence=obj["confidence"],
                    position_m=None if point is None else tuple(point),
                    depth_m=depth, support=support,
                ))

        landmarks = merge_detections(detections)
        # Detections are in the splat's own frame; the room frame is what every other
        # component and the frontend config speak.
        landmarks = [
            type(L)(**{**L.__dict__, "position_m": splat_to_room(L.position_m)})
            for L in landmarks
        ]

        print(f"\n{len(landmarks)} landmark(s) after merging {len(detections)} detection(s):")
        print(f"  {'label':<18} {'position (room space)':<26} {'views':>5} {'conf':>5}  flag")
        for L in landmarks:
            x, y, z = L.position_m
            flag = "SINGLE-VIEW" if L.single_view else ""
            print(f"  {L.label:<18} ({x:6.2f}, {y:5.2f}, {z:6.2f}) r={L.radius_m:4.1f} "
                  f"{len(set(L.views)):>5} {L.vlm_confidence:>5.2f}  {flag}")

        if args.dry_run:
            print("\n--dry-run: not written.")
            return 0

        path = save_landmarks(landmarks, meta={
            "splat": os.path.basename(splat),
            "gaussian_count": manifest["gaussian_count"],
            "vlm_model": args.model,
            "views_used": len(manifest["views"]) - 1,
            "frame": "room space (x right, y up, z depth); see spatial/lab_config.json",
            "review_note": (
                "Model-generated. Correct or delete wrong labels by hand; entries flagged "
                "single_view were seen by only one camera and are the least corroborated."
            ),
        })
        print(f"\nWrote {path}")
        return 0
    finally:
        if not args.keep_views:
            shutil.rmtree(view_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
