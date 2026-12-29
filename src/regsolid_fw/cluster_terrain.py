"""Continuous seabed shared by the cluster planner and its OCC model.

Heights and XY coordinates are in metres. Only solid() converts to mm.
"""

import math

import numpy as np
from scipy.interpolate import RectBivariateSpline

from .terrain import BathymetryField
from .units import ensure_finite_float, ensure_finite_int


def _pair(value, key):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"terrain.{key} requires two numbers")
    return tuple(ensure_finite_float(v, "terrain." + key) for v in value)


def _resolution(t, key, default, lo, hi):
    values = _pair(t.get(key, default), key)
    if any(q < lo or q > hi for q in values):
        raise ValueError(f"terrain.{key} must be in [{lo}, {hi}]")
    return tuple(ensure_finite_int(v, "terrain." + key) for v in values)


def _features(t, key, required, extra=()):
    items = t.get(key, [])
    if not isinstance(items, list):
        raise ValueError(f"terrain.{key} must be a list")
    allowed = set(required) | set(extra) | {"yaw_deg"}
    for item in items:
        if not isinstance(item, dict) or set(item) - allowed or set(required) - set(item):
            raise ValueError(f"Invalid terrain.{key} feature, expected {required}")
        yaw = math.radians(ensure_finite_float(item.get("yaw_deg", 0), "yaw_deg"))
        yield item, math.cos(yaw), math.sin(yaw)


def _samples(t, xs, ys, default_wave):
    """Start from the repository's planar slope and Gaussian ridge pair."""
    field = BathymetryField(
        slope_x=t.get("slope_x", 0),
        slope_y=t.get("slope_y", 0),
        datum_offset_z_m=t.get("datum_offset_z_m", 0),
        ridge_amp_m=t.get("ridge_amp_m", 0),
        wave_amp_m=0,
    )
    amp = ensure_finite_float(t.get("wave_amp_m", default_wave), "terrain.wave_amp_m")
    if amp < 0:
        raise ValueError("terrain.wave_amp_m must be nonnegative")
    x, y = np.meshgrid(xs, ys, indexing="ij")
    z = field.elevation_grid(xs, ys)
    z += amp * np.sin(math.tau * x / np.ptp(xs)) * np.cos(math.tau * y / np.ptp(ys))
    for g, c, s in _features(t, "gaussians", ("center_xy", "sigma_xy", "height_m")):
        x0, y0 = _pair(g["center_xy"], "gaussians.center_xy")
        a, b = _pair(g["sigma_xy"], "gaussians.sigma_xy")
        if min(a, b) <= 0:
            raise ValueError("terrain.gaussians.sigma_xy must be positive")
        u, v = x - x0, y - y0
        r2 = ((u * c + v * s) / a) ** 2 + ((v * c - u * s) / b) ** 2
        z += ensure_finite_float(g["height_m"], "height_m") * np.exp(-0.5 * r2)
    for wave, c, s in _features(t, "waves", ("wavelength_m", "amplitude_m"), ("phase_deg",)):
        length = ensure_finite_float(wave["wavelength_m"], "wavelength_m")
        if length <= 0:
            raise ValueError("terrain.waves.wavelength_m must be positive")
        phase = math.radians(ensure_finite_float(wave.get("phase_deg", 0), "phase_deg"))
        z += ensure_finite_float(wave["amplitude_m"], "amplitude_m") * np.sin(
            math.tau * (x * c + y * s) / length + phase
        )
    return z


def _greville(knots, degree):
    # Linear reproduction at the Greville abscissae makes X(u)=u and Y(v)=v.
    return np.convolve(knots[1:-1], np.ones(degree) / degree, mode="valid")


class ClusterTerrain:
    """An interpolating tensor-product B-spline with a conservative height bound."""

    def __init__(self, config):
        w, d, h = (ensure_finite_float(n, "seabed_xyz") for n in config["seabed_xyz"])
        if min(w, d, h) <= 0:
            raise ValueError("seabed_xyz lengths must be positive")
        t = config.get("terrain", {})
        keys = {
            "mode",
            "datum_offset_z_m",
            "slope_x",
            "slope_y",
            "resolution",
            "smooth_resolution",
            "wave_amp_m",
            "ridge_amp_m",
            "gaussians",
            "waves",
        }
        if not isinstance(t, dict) or set(t) - keys:
            raise ValueError("Invalid terrain configuration or unknown parameter")
        self.mode = t.get("mode", "flat")
        if self.mode not in ("flat", "sloped", "undulating"):
            raise ValueError("terrain.mode must be flat, sloped or undulating")
        if self.mode == "flat" and (t.get("slope_x") or t.get("slope_y")):
            raise ValueError("Slopes require sloped or undulating terrain")
        if self.mode != "undulating" and any(
            t.get(k) for k in ("wave_amp_m", "ridge_amp_m", "gaussians", "waves")
        ):
            raise ValueError("Waves and ridges require undulating terrain")
        self.width, self.depth = w, d
        nx, ny = _resolution(t, "resolution", (18, 12), 2, 160)
        if "smooth_resolution" in t:
            # Older configurations described a second visual mesh. There is
            # now one authoritative surface for both export and rendering.
            legacy = _resolution(t, "smooth_resolution", (60, 36), 4, 240)
            if "resolution" not in t:
                nx, ny = legacy
        if self.mode != "undulating":
            nx = ny = 1
        self.resolution = (nx, ny)
        xs = np.linspace(-w / 2, w / 2, nx + 1)
        ys = np.linspace(-d / 2, d / 2, ny + 1)
        default_wave = (
            0.18
            if self.mode == "undulating"
            and not (t.get("waves") or t.get("gaussians") or t.get("ridge_amp_m"))
            else 0.0
        )
        z = _samples(t, xs, ys, default_wave)
        if not np.isfinite(z).all():
            raise ValueError("Invalid terrain heights")
        self._surface = RectBivariateSpline(xs, ys, z, kx=min(nx, 3), ky=min(ny, 3))
        coefficients = self._surface.get_coeffs()
        # Each height is a convex combination of control point heights.
        self.maximum_m = float(coefficients.max())
        self.minimum_m = float(coefficients.min())
        self.bottom_m = self.minimum_m - h

    def elevation(self, x, y):
        if not (-self.width / 2 <= x <= self.width / 2 and -self.depth / 2 <= y <= self.depth / 2):
            raise ValueError("Point outside seabed")
        return float(self._surface.ev(x, y))

    def height_range(self, bounds):
        """Enclose the surface over an XY box, including extrema between samples."""
        x0, y0, x1, y1 = bounds
        knots = self._surface.get_knots()
        degrees = self._surface.degrees
        coeff = self._surface.get_coeffs().reshape(*(len(t) - k - 1 for t, k in zip(knots, degrees)))
        axes, error = [], 0.0
        for axis, (lo, hi) in enumerate(((x0, x1), (y0, y1))):
            t, k = knots[axis], degrees[axis]
            # A B-spline derivative is bounded by its largest absolute pole.
            span = t[k + 1 : -1] - t[1 : -k - 1]
            diff = np.diff(coeff, axis=axis)
            slope = np.max(abs(k * diff / (span[:, None] if axis == 0 else span)))
            n = max(1, min(512, math.ceil((hi - lo) * slope / 0.01)))
            axes.append(np.linspace(lo, hi, n + 1))
            error += slope * (hi - lo) / (2 * n)
        z = self._surface(*axes)
        return (max(self.minimum_m, float(z.min() - error)), min(self.maximum_m, float(z.max() + error)))

    def solid(self):
        """Create one OCC volume with a flat bottom and four vertical sides."""
        import gmsh

        model = gmsh.model
        occ = model.occ
        bottom = self.bottom_m * 1000
        if self.mode == "flat":
            w, d = self.width * 1000, self.depth * 1000
            return occ.addBox(-w / 2, -d / 2, bottom, w, d, self.maximum_m * 1000 - bottom)

        tx, ty = self._surface.get_knots()
        kx, ky = self._surface.degrees
        xs, ys = _greville(tx, kx), _greville(ty, ky)
        heights = self._surface.get_coeffs().reshape(len(xs), len(ys))
        poles = [
            occ.addPoint(x * 1000, y * 1000, heights[i, j] * 1000)
            for j, y in enumerate(ys)
            for i, x in enumerate(xs)
        ]
        u, mu = np.unique(tx, return_counts=True)
        v, mv = np.unique(ty, return_counts=True)
        top = occ.addBSplineSurface(
            poles,
            len(xs),
            degreeU=kx,
            degreeV=ky,
            knotsU=u,
            knotsV=v,
            multiplicitiesU=mu,
            multiplicitiesV=mv,
        )
        occ.remove([(0, p) for p in poles])
        occ.synchronize()
        # Reuse the surface's exact edge curves to avoid cracks along the sides.
        corners, uprights = {}, {}
        base_edges, faces = [], [top]
        for _, edge in model.getBoundary([(2, top)], oriented=False):
            a, b = [p for _, p in model.getBoundary([(1, edge)], combined=False, oriented=False)]
            for p in (a, b):
                if p not in corners:
                    x, y, _ = model.getValue(0, p, [])
                    corners[p] = occ.addPoint(x, y, bottom)
                    uprights[p] = occ.addLine(p, corners[p])
            lower = occ.addLine(corners[a], corners[b])
            base_edges.append(lower)
            wire = occ.addCurveLoop([edge, uprights[b], -lower, -uprights[a]])
            faces.append(occ.addPlaneSurface([wire]))
        faces.append(occ.addPlaneSurface([occ.addCurveLoop(base_edges)]))
        return occ.addVolume([occ.addSurfaceLoop(faces)])
