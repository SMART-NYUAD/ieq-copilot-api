"""Splat-grounded spatial layer: positions, fields, and referring regions.

The deployed assistant answers every environmental question from a single per-space
aggregate — "the temperature in the SMART Lab is 25.5 °C". A room is not a point, and
the live sensors disagree with each other by more than the aggregate admits. This
package is what turns positioned readings into a continuous, queryable field so a
question about *where* can be answered as a question about where.

Modules, in the order a query flows through them:

    registration  device id → world coordinates, and the frame those coordinates live in
    field         positioned readings → field(metric, xyz) with an uncertainty and a
                  coverage mask, plus the baseline ladder the field is measured against
    regions       a referring expression ("the north half", "near the door") → a volume

The splat itself is not in this package and does not need to be: it is the *coordinate
frame and visual index*, not the data. Geometry changes on a timescale of months and
readings on a timescale of minutes, so the substrate is static and the field is live.
What the splat contributes is (a) a frame in which a sensor has a position at all and
(b) a surface a person can point at. Both are represented here by the frame definition
in ``registration``; the rendering happens in the frontend viewer.
"""
