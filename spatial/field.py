"""field(metric, xyz) — positioned readings interpolated into a continuous field.

Four estimators, deliberately kept as a ladder rather than a single "best" method:

    room_mean   what the deployed system answers today — one number for the whole space
    nearest     the reading from the closest sensor
    idw         inverse-distance weighting over all sensors
    gp          Gaussian-process regression, the only one that returns a real variance

``room_mean`` is in the ladder because it is the incumbent. Any claim that a spatial
answer is better than a per-space aggregate is a claim about the gap between ``room_mean``
and the rest, and a ladder that omits the incumbent cannot measure its own contribution.
GP regression over sparse indoor IEQ sensors is established method (it is what supplies
the estimator here, not a contribution) — what has to be earned is that it beats the mean
*on this room, at this sensor count*, and ``loo_ladder`` is what decides that.

**Coverage is a first-class output, not a footnote.** With six sensors in 150 m² most of
the room is far from any of them, and an interpolant will cheerfully return a number for a
corner it knows nothing about. ``FieldEstimate.covered`` is false when the nearest sensor
is beyond ``coverage_radius_m``, and the executor abstains rather than narrating the
number. An interpolated value outside coverage is the spatial version of the failure this
codebase keeps fixing: a confident sentence about something the evidence does not reach.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field as dc_field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Beyond this distance from every sensor, the field abstains instead of interpolating.
# Chosen as roughly the spacing six sensors give in a 10 x 15 m room; it is a setting on
# the estimator rather than a constant so the eval harness can sweep it.
DEFAULT_COVERAGE_RADIUS_M = 4.0

# IDW exponent. 2.0 is the standard choice and makes the weight fall off as 1/d².
_IDW_POWER = 2.0

# Below this, a sample point is treated as sitting on the sensor.
_EPS_M = 1e-6

METHODS = ("room_mean", "nearest", "idw", "gp")


@dataclass(frozen=True)
class PositionedReading:
    """One sensor's reading for one metric, with the position it was taken at."""

    device_id: int
    alias: str
    position_m: Tuple[float, float, float]
    value: float
    unit: str
    timestamp: Optional[str] = None
    stale: bool = False

    @property
    def xy(self) -> Tuple[float, float]:
        return (self.position_m[0], self.position_m[1])


@dataclass(frozen=True)
class Contributor:
    """A sensor that influenced an estimate, and by how much."""

    device_id: int
    alias: str
    distance_m: float
    weight: float
    value: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "device_id": self.device_id,
            "alias": self.alias,
            "distance_m": round(self.distance_m, 2),
            "weight": round(self.weight, 4),
            "value": round(self.value, 3),
        }


@dataclass(frozen=True)
class FieldEstimate:
    """What the field says at one point, and how much of it is knowledge vs. inference."""

    value: Optional[float]
    std: Optional[float]
    method: str
    unit: str
    position_m: Tuple[float, float, float]
    covered: bool
    nearest_distance_m: Optional[float]
    contributors: List[Contributor] = dc_field(default_factory=list)
    note: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "value": None if self.value is None else round(self.value, 3),
            "std": None if self.std is None else round(self.std, 3),
            "method": self.method,
            "unit": self.unit,
            "position_m": [round(v, 3) for v in self.position_m],
            "covered": self.covered,
            "nearest_distance_m": (
                None if self.nearest_distance_m is None else round(self.nearest_distance_m, 2)
            ),
            "contributors": [c.to_dict() for c in self.contributors],
            "note": self.note,
        }


# ---------------------------------------------------------------------------
# The estimators
# ---------------------------------------------------------------------------

def _distances(readings: Sequence[PositionedReading], x: float, y: float) -> np.ndarray:
    pts = np.array([r.xy for r in readings], dtype=float)
    return np.hypot(pts[:, 0] - x, pts[:, 1] - y)


def _fit_gp(readings: Sequence[PositionedReading], diagonal_m: float):
    """Fit a GP over the sensor positions, or return ``None`` if it is not identifiable.

    The length-scale is bounded below by 0.5 m and above by the room diagonal: an
    unbounded fit on six points routinely collapses to either a nearest-neighbour
    interpolant (length-scale → 0) or the room mean (length-scale → ∞), and both of those
    are already separate rungs on the ladder. A ``WhiteKernel`` carries sensor noise so
    the posterior does not claim zero variance at the sensors themselves.
    """
    if len(readings) < 4:
        return None
    try:
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    except ImportError:
        return None

    X = np.array([r.xy for r in readings], dtype=float)
    y = np.array([r.value for r in readings], dtype=float)
    spread = float(np.std(y))
    if spread <= 0:
        return None

    kernel = ConstantKernel(spread**2, (1e-4, 1e4)) * Matern(
        length_scale=max(1.0, diagonal_m / 4.0),
        length_scale_bounds=(0.5, max(1.0, diagonal_m)),
        nu=1.5,
    ) + WhiteKernel(noise_level=max(1e-3, (0.05 * spread) ** 2), noise_level_bounds=(1e-6, 1e2))
    try:
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=3)
        # The noise term routinely optimises to its lower bound on five points and sklearn
        # warns about it every fit. That is the expected shape of this problem, not a
        # misconfiguration — six near-noiseless sensors give the marginal likelihood
        # nothing to push against — and letting it through would emit three warnings per
        # request into the server log.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit(X, y)
        return gp
    except Exception:
        return None


class SpatialField:
    """A queryable field for one metric, built from that metric's positioned readings."""

    def __init__(
        self,
        readings: Sequence[PositionedReading],
        *,
        unit: str = "",
        diagonal_m: float = 20.0,
        coverage_radius_m: float = DEFAULT_COVERAGE_RADIUS_M,
        method: str = "gp",
        in_domain=None,
    ) -> None:
        """``in_domain(x, y)`` restricts the field to real space.

        Sensor proximity alone is not coverage. A point 1 m from a sensor but on the other
        side of a wall, or outside what the capture saw, is close in metres and unrelated
        in air. Passing the capture's seen-mask here is what makes ``covered`` mean *this
        claim is about somewhere that exists*, rather than *some sensor is nearby*.
        """
        self.readings = list(readings)
        self.unit = unit or (readings[0].unit if readings else "")
        self.diagonal_m = diagonal_m
        self.coverage_radius_m = coverage_radius_m
        self.in_domain = in_domain
        self.requested_method = method
        self._gp = _fit_gp(self.readings, diagonal_m) if method == "gp" else None
        # A GP that would not fit degrades to IDW rather than to nothing, and says so on
        # every estimate it produces — silently swapping estimators is how a scorecard
        # ends up measuring a method nobody ran.
        self.method = method if (method != "gp" or self._gp is not None) else "idw"
        self._degraded = method == "gp" and self._gp is None

    @property
    def n_sensors(self) -> int:
        return len(self.readings)

    @property
    def values(self) -> List[float]:
        return [r.value for r in self.readings]

    def room_mean(self) -> Optional[float]:
        return float(np.mean(self.values)) if self.readings else None

    def spread(self) -> Optional[float]:
        return (max(self.values) - min(self.values)) if len(self.readings) > 1 else None

    # -- point evaluation ---------------------------------------------------

    def evaluate(self, x: float, y: float, z: Optional[float] = None) -> FieldEstimate:
        """Estimate the field at one point, with coverage and contributing sensors."""
        pos = (x, y, z if z is not None else (self.readings[0].position_m[2] if self.readings else 0.0))
        if not self.readings:
            return FieldEstimate(
                value=None, std=None, method=self.method, unit=self.unit, position_m=pos,
                covered=False, nearest_distance_m=None,
                note="No positioned readings for this metric.",
            )

        d = _distances(self.readings, x, y)
        nearest_i = int(np.argmin(d))
        nearest_d = float(d[nearest_i])
        covered = nearest_d <= self.coverage_radius_m
        if self.in_domain is not None and not self.in_domain(x, y):
            covered = False
        note = (
            "GP could not be identified from this sensor count; degraded to IDW."
            if self._degraded else None
        )

        if self.method == "room_mean":
            return FieldEstimate(
                value=self.room_mean(), std=float(np.std(self.values)) if len(self.readings) > 1 else None,
                method="room_mean", unit=self.unit, position_m=pos, covered=True,
                nearest_distance_m=nearest_d,
                contributors=[
                    Contributor(r.device_id, r.alias, float(d[i]), 1.0 / len(self.readings), r.value)
                    for i, r in enumerate(self.readings)
                ],
                note="Per-space aggregate — identical at every point in the room.",
            )

        if self.method == "nearest":
            r = self.readings[nearest_i]
            return FieldEstimate(
                value=r.value, std=None, method="nearest", unit=self.unit, position_m=pos,
                covered=covered, nearest_distance_m=nearest_d,
                contributors=[Contributor(r.device_id, r.alias, nearest_d, 1.0, r.value)], note=note,
            )

        if self.method == "gp" and self._gp is not None:
            mean, std = self._gp.predict(np.array([[x, y]]), return_std=True)
            # Contributors are reported by proximity: the GP's influence is a smooth
            # function of distance, so the nearest sensors are the honest attribution.
            order = np.argsort(d)[:3]
            w = 1.0 / np.maximum(d[order], _EPS_M) ** _IDW_POWER
            w = w / w.sum()
            return FieldEstimate(
                value=float(mean[0]), std=float(std[0]), method="gp", unit=self.unit,
                position_m=pos, covered=covered, nearest_distance_m=nearest_d,
                contributors=[
                    Contributor(
                        self.readings[i].device_id, self.readings[i].alias,
                        float(d[i]), float(wi), self.readings[i].value,
                    )
                    for i, wi in zip(order, w)
                ],
                note=note,
            )

        # IDW (also the degraded-GP path).
        if nearest_d < _EPS_M:
            r = self.readings[nearest_i]
            return FieldEstimate(
                value=r.value, std=None, method="idw", unit=self.unit, position_m=pos,
                covered=covered, nearest_distance_m=nearest_d,
                contributors=[Contributor(r.device_id, r.alias, 0.0, 1.0, r.value)], note=note,
            )
        w = 1.0 / d**_IDW_POWER
        w = w / w.sum()
        value = float(np.dot(w, np.array(self.values)))
        # Weighted spread around the estimate — not a posterior, so it is reported as a
        # spread and the executor never calls it a confidence interval.
        var = float(np.dot(w, (np.array(self.values) - value) ** 2))
        order = np.argsort(d)[:3]
        return FieldEstimate(
            value=value, std=math.sqrt(var), method="idw", unit=self.unit, position_m=pos,
            covered=covered, nearest_distance_m=nearest_d,
            contributors=[
                Contributor(
                    self.readings[i].device_id, self.readings[i].alias,
                    float(d[i]), float(w[i]), self.readings[i].value,
                )
                for i in order
            ],
            note=note,
        )

    # -- aggregate queries --------------------------------------------------

    def grid(
        self,
        bounds: Tuple[float, float, float, float],
        *,
        resolution_m: float = 0.5,
        max_cells: int = 4096,
    ) -> Dict[str, Any]:
        """Sample the field over a rectangle — the payload the viewer overlays on the splat.

        Cells outside coverage carry ``null`` rather than a number, so the frontend renders
        a hole instead of a colour it cannot justify.
        """
        x0, y0, x1, y1 = bounds
        nx = max(2, int(round((x1 - x0) / resolution_m)) + 1)
        ny = max(2, int(round((y1 - y0) / resolution_m)) + 1)
        while nx * ny > max_cells:
            resolution_m *= 1.5
            nx = max(2, int(round((x1 - x0) / resolution_m)) + 1)
            ny = max(2, int(round((y1 - y0) / resolution_m)) + 1)

        xs = np.linspace(x0, x1, nx)
        ys = np.linspace(y0, y1, ny)
        cells: List[List[Optional[float]]] = []
        covered_mask: List[List[bool]] = []
        vmin, vmax = math.inf, -math.inf
        for yv in ys:
            row: List[Optional[float]] = []
            crow: List[bool] = []
            for xv in xs:
                est = self.evaluate(float(xv), float(yv))
                ok = est.covered and est.value is not None
                row.append(round(est.value, 3) if ok else None)
                crow.append(ok)
                if ok:
                    vmin = min(vmin, est.value)   # type: ignore[type-var]
                    vmax = max(vmax, est.value)   # type: ignore[type-var]
            cells.append(row)
            covered_mask.append(crow)

        covered_cells = sum(1 for row in covered_mask for c in row if c)
        return {
            "method": self.method,
            "unit": self.unit,
            "bounds_m": [x0, y0, x1, y1],
            "resolution_m": round(resolution_m, 3),
            "shape": [ny, nx],
            "x_m": [round(float(v), 3) for v in xs],
            "y_m": [round(float(v), 3) for v in ys],
            "values": cells,
            "value_min": None if vmin is math.inf else round(vmin, 3),
            "value_max": None if vmax is -math.inf else round(vmax, 3),
            "covered_fraction": round(covered_cells / float(nx * ny), 3),
            "coverage_radius_m": self.coverage_radius_m,
        }

    def extremum(
        self, bounds: Tuple[float, float, float, float], *, want_max: bool = True,
        resolution_m: float = 0.5,
    ) -> Optional[FieldEstimate]:
        """The covered point where the field is highest (or lowest).

        Searched over the covered grid rather than returned as "the winning sensor": the
        distinction between *which sensor reads highest* and *where the room is hottest*
        is exactly what separates this from ``sensor_inspection``. With an interpolant the
        two usually coincide, and saying so is honest; with a real gradient they need not.
        """
        x0, y0, x1, y1 = bounds
        nx = max(2, int(round((x1 - x0) / resolution_m)) + 1)
        ny = max(2, int(round((y1 - y0) / resolution_m)) + 1)
        best: Optional[FieldEstimate] = None
        for yv in np.linspace(y0, y1, ny):
            for xv in np.linspace(x0, x1, nx):
                est = self.evaluate(float(xv), float(yv))
                if not est.covered or est.value is None:
                    continue
                if best is None or (est.value > best.value) == want_max and est.value != best.value:
                    best = est
        return best

    def region_stats(
        self, points: Sequence[Tuple[float, float]]
    ) -> Dict[str, Any]:
        """Summarise the field over a set of sample points inside a region."""
        ests = [self.evaluate(x, y) for x, y in points]
        covered = [e for e in ests if e.covered and e.value is not None]
        if not covered:
            return {
                "covered": False, "n_samples": len(ests), "n_covered": 0,
                "mean": None, "min": None, "max": None, "unit": self.unit,
                "method": self.method, "contributors": [],
            }
        vals = [e.value for e in covered]
        stds = [e.std for e in covered if e.std is not None]
        seen: Dict[int, Contributor] = {}
        for e in covered:
            for c in e.contributors:
                prev = seen.get(c.device_id)
                if prev is None or c.distance_m < prev.distance_m:
                    seen[c.device_id] = c
        return {
            "covered": True,
            "n_samples": len(ests),
            "n_covered": len(covered),
            "coverage_fraction": round(len(covered) / float(len(ests)), 3),
            "mean": round(float(np.mean(vals)), 3),
            "min": round(float(min(vals)), 3),
            "max": round(float(max(vals)), 3),
            "std": round(float(np.mean(stds)), 3) if stds else None,
            "unit": self.unit,
            "method": self.method,
            "contributors": [c.to_dict() for c in sorted(seen.values(), key=lambda c: c.distance_m)[:4]],
        }


# ---------------------------------------------------------------------------
# Measuring the ladder: leave-one-out
# ---------------------------------------------------------------------------

def loo_ladder(
    readings: Sequence[PositionedReading],
    *,
    diagonal_m: float = 20.0,
    methods: Sequence[str] = METHODS,
) -> Dict[str, Any]:
    """Leave-one-out MAE/RMSE for each estimator on one metric.

    This is the number that decides whether interpolating is better than averaging. Held
    out one sensor at a time, every method predicts it from the rest; ``room_mean`` is the
    incumbent and the others have to beat it.

    Reported with ``n``, because with six sensors these are six-sample estimates and a
    point estimate alone would be read as more solid than it is.
    """
    n = len(readings)
    out: Dict[str, Any] = {"n": n, "methods": {}}
    if n < 3:
        out["note"] = f"Only {n} positioned reading(s); leave-one-out needs at least 3."
        return out

    for method in methods:
        errors: List[float] = []
        for i in range(n):
            train = [r for j, r in enumerate(readings) if j != i]
            held = readings[i]
            fld = SpatialField(
                train, unit=held.unit, diagonal_m=diagonal_m,
                coverage_radius_m=math.inf, method=method,
            )
            est = fld.evaluate(held.position_m[0], held.position_m[1])
            if est.value is None:
                continue
            errors.append(abs(est.value - held.value))
        if not errors:
            continue
        arr = np.array(errors)
        out["methods"][method] = {
            "mae": round(float(arr.mean()), 4),
            "rmse": round(float(np.sqrt((arr**2).mean())), 4),
            "n_folds": len(errors),
        }

    baseline = out["methods"].get("room_mean", {}).get("mae")
    if baseline:
        for name, stats in out["methods"].items():
            stats["skill_vs_room_mean"] = round(1.0 - (stats["mae"] / baseline), 3)
    return out


def position_shuffle_control(
    readings: Sequence[PositionedReading],
    *,
    diagonal_m: float = 20.0,
    method: str = "idw",
    trials: int = 200,
    seed: int = 7,
) -> Dict[str, Any]:
    """Does the geometry carry any information? Re-run LOO with positions shuffled.

    The control that makes a positive LOO result meaningful and a negative one
    interpretable. If a method's error with the real positions sits in the middle of the
    distribution obtained by permuting those positions among the sensors, then the layout
    told the estimator nothing — the number it produced came from the values alone.

    With synthetic coordinates this is expected to be non-significant *by construction*,
    which is the point: it is the check that catches a map being read as a measurement,
    and it is the first thing to re-run once real coordinates arrive.
    """
    n = len(readings)
    if n < 4:
        return {"note": f"Only {n} reading(s); the shuffle control needs at least 4."}

    rng = np.random.default_rng(seed)
    observed = loo_ladder(readings, diagonal_m=diagonal_m, methods=(method,))
    obs_mae = observed["methods"].get(method, {}).get("mae")
    if obs_mae is None:
        return {"note": f"{method} produced no leave-one-out predictions."}

    null: List[float] = []
    positions = [r.position_m for r in readings]
    for _ in range(trials):
        perm = rng.permutation(n)
        shuffled = [
            PositionedReading(
                device_id=r.device_id, alias=r.alias, position_m=positions[perm[i]],
                value=r.value, unit=r.unit, timestamp=r.timestamp, stale=r.stale,
            )
            for i, r in enumerate(readings)
        ]
        res = loo_ladder(shuffled, diagonal_m=diagonal_m, methods=(method,))
        mae = res["methods"].get(method, {}).get("mae")
        if mae is not None:
            null.append(mae)

    if not null:
        return {"note": "Shuffle control produced no valid permutations."}
    arr = np.array(null)
    # One-sided: how often does a random layout do at least as well as the real one?
    p = float((arr <= obs_mae).mean())
    return {
        "method": method,
        "observed_mae": round(obs_mae, 4),
        "null_mae_mean": round(float(arr.mean()), 4),
        "null_mae_p05": round(float(np.percentile(arr, 5)), 4),
        "trials": len(null),
        "p_value": round(p, 4),
        "positions_informative": bool(p < 0.05),
    }
