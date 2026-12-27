"""
Configurable Planar / Sloped / Multi-Ridge Undulating Subsea Bathymetry Surface,
Discretized Terrain Surface Evaluation & Conformal Seabed Seating (`P1-01`, `P1-05`, `P2-04`).

Guarantees:
1. `BathymetryField.from_dict` scales ONLY keys explicitly present in raw user dicts
   (never scaling internal SI defaults like `ridge_amp_m = 0.65 m` when omitted in `mm` mode!).
2. Strict unknown-key and `NaN` / `Inf` rejection across ALL three modes (`flat`, `sloped`, `undulating`).
3. Piecewise-linear surface evaluator `discretized_elevation` matching the exact triangulation
   of `bathymetry_seabed_terrain.stl`, plus post-export vertex/edge/interior gap & burial audit.
"""
from typing import Tuple, Dict, Any, Optional
import math
import numpy as np
import shapely

from .units import ensure_finite_float, normalize_group_dict


class BathymetryField:
    """Configurable flat, sloped, or multi-ridge Gaussian deepwater seabed bathymetry z_bed(x, y)."""

    def __init__(
        self,
        slope_x: float = 0.008,
        slope_y: float = -0.005,
        ridge_amp_m: float = 0.65,
        wave_amp_m: float = 0.18,
        datum_offset_z_m: float = 0.0,
    ):
        self.slope_x = ensure_finite_float(slope_x, "seabed.slope_x")
        self.slope_y = ensure_finite_float(slope_y, "seabed.slope_y")
        self.ridge_amp_m = ensure_finite_float(ridge_amp_m, "seabed.ridge_amp_m")
        self.wave_amp_m = ensure_finite_float(wave_amp_m, "seabed.wave_amp_m")
        self.datum_offset_z_m = ensure_finite_float(datum_offset_z_m, "seabed.datum_offset_z_m")
        if abs(self.slope_x) > 1.5 or abs(self.slope_y) > 1.5:
            raise ValueError(f"Seabed slopes ({self.slope_x}, {self.slope_y}) exceed physical range [-1.5, 1.5]")

    @classmethod
    def flat(cls, datum_offset_z_m: float = 0.0) -> "BathymetryField":
        """Creates an exact horizontal planar seabed at z = datum_offset_z_m."""
        return cls(
            slope_x=0.0,
            slope_y=0.0,
            ridge_amp_m=0.0,
            wave_amp_m=0.0,
            datum_offset_z_m=datum_offset_z_m,
        )

    @classmethod
    def sloped(cls, slope_x: float = 0.01, slope_y: float = 0.0, datum_offset_z_m: float = 0.0) -> "BathymetryField":
        """Creates an inclined planar seabed without Gaussian ridges or ripples."""
        return cls(
            slope_x=slope_x,
            slope_y=slope_y,
            ridge_amp_m=0.0,
            wave_amp_m=0.0,
            datum_offset_z_m=datum_offset_z_m,
        )

    def is_flat(self, tol: float = 1e-7) -> bool:
        return (
            abs(self.slope_x) <= tol
            and abs(self.slope_y) <= tol
            and abs(self.ridge_amp_m) <= tol
            and abs(self.wave_amp_m) <= tol
        )

    def comsol_z_expression(self, u_var: str = "s1", v_var: str = "s2") -> str:
        """Returns the exact analytic COMSOL ParametricSurface z(s1, s2) expression string in meters."""
        if self.is_flat():
            return f"{round(self.datum_offset_z_m, 6)}"
        terms = [
            f"{self.slope_x}*{u_var}",
            f"({self.slope_y})*{v_var}",
        ]
        if abs(self.ridge_amp_m) > 1e-7:
            terms.append(f"{self.ridge_amp_m}*exp(-((({u_var}-6.0)^2)/950.0 + (({v_var}-4.0)^2)/720.0))")
            terms.append(f"({-0.48 * self.ridge_amp_m})*exp(-((({u_var}+18.0)^2)/800.0 + (({v_var}+20.0)^2)/680.0))")
        if abs(self.wave_amp_m) > 1e-7:
            terms.append(f"{self.wave_amp_m}*sin(0.055*{u_var})*cos(0.065*{v_var})")
        if abs(self.datum_offset_z_m) > 1e-7:
            terms.append(f"({round(self.datum_offset_z_m, 6)})")
        return " + ".join(terms)

    def elevation(self, x: float, y: float) -> float:
        g1 = self.ridge_amp_m * math.exp(-((x - 6.0) ** 2 / 950.0 + (y - 4.0) ** 2 / 720.0)) if self.ridge_amp_m else 0.0
        g2 = -0.48 * self.ridge_amp_m * math.exp(-((x + 18.0) ** 2 / 800.0 + (y + 20.0) ** 2 / 680.0)) if self.ridge_amp_m else 0.0
        wave = self.wave_amp_m * math.sin(0.055 * x) * math.cos(0.065 * y) if self.wave_amp_m else 0.0
        return self.datum_offset_z_m + self.slope_x * x + self.slope_y * y + g1 + g2 + wave

    def elevation_grid(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        g1 = self.ridge_amp_m * np.exp(-((X - 6.0) ** 2 / 950.0 + (Y - 4.0) ** 2 / 720.0)) if self.ridge_amp_m else 0.0
        g2 = -0.48 * self.ridge_amp_m * np.exp(-((X + 18.0) ** 2 / 800.0 + (Y + 20.0) ** 2 / 680.0)) if self.ridge_amp_m else 0.0
        wave = self.wave_amp_m * np.sin(0.055 * X) * np.cos(0.065 * Y) if self.wave_amp_m else 0.0
        return self.datum_offset_z_m + self.slope_x * X + self.slope_y * Y + g1 + g2 + wave

    def discretized_elevation_array(
        self,
        xy: np.ndarray,
        domain_box_xy: Tuple[float, float, float, float],
        nx: int = 97,
        ny: int = 73,
    ) -> np.ndarray:
        """
        Evaluates the exact piecewise-linear triangulated top surface of `bathymetry_seabed_terrain.stl`
        at arbitrary `(N, 2)` points `(x, y)` (`t00 -> t10 -> t11` if `u >= v`, else `t00 -> t11 -> t01`).
        """
        if len(xy) == 0:
            return np.zeros(0, dtype=np.float64)
        x0, x1, y0, y1 = domain_box_xy
        xs = np.linspace(x0, x1, nx)
        ys = np.linspace(y0, y1, ny)
        Z = self.elevation_grid(xs, ys)
        dx = (x1 - x0) / max(1, nx - 1)
        dy = (y1 - y0) / max(1, ny - 1)

        fx = np.clip((xy[:, 0] - x0) / max(1e-12, dx), 0.0, nx - 1.0 - 1e-12)
        fy = np.clip((xy[:, 1] - y0) / max(1e-12, dy), 0.0, ny - 1.0 - 1e-12)
        ix = np.floor(fx).astype(np.int32)
        iy = np.floor(fy).astype(np.int32)
        u = fx - ix
        v = fy - iy

        z00 = Z[ix, iy]
        z10 = Z[ix + 1, iy]
        z01 = Z[ix, iy + 1]
        z11 = Z[ix + 1, iy + 1]

        # Matches _build_watertight_bathymetry_slab_mesh split: [t00, t10, t11] (u >= v) and [t00, t11, t01] (u < v)
        return np.where(
            u >= v,
            z00 + u * (z10 - z00) + v * (z11 - z10),
            z00 + u * (z11 - z01) + v * (z01 - z00),
        )

    def surface_triangles(
        self, domain_box_xy: Tuple[float, float, float, float],
        nx: int = 97, ny: int = 73,
    ) -> np.ndarray:
        """Top faces only, using the STL slab's lower-left to upper-right diagonal."""
        x0, x1, y0, y1 = domain_box_xy
        if nx < 2 or ny < 2 or not (x0 < x1 and y0 < y1):
            raise ValueError("Invalid bathymetry grid or domain")
        xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
        x, y = np.meshgrid(xs, ys, indexing="ij")
        v = np.stack((x, y, self.elevation_grid(xs, ys)), axis=-1)
        ll, lr, ur, ul = v[:-1, :-1], v[1:, :-1], v[1:, 1:], v[:-1, 1:]
        return np.stack((ll, lr, ur, ll, ur, ul), axis=2).reshape(-1, 3, 3)

    def seat_footprint(self, cx: float, cy: float, span_x: float, span_y: float, safety_embed_m: float = 0.18) -> Dict[str, float]:
        zs = []
        for dx in np.linspace(-0.5 * span_x, 0.5 * span_x, 11):
            for dy in np.linspace(-0.5 * span_y, 0.5 * span_y, 11):
                zs.append(self.elevation(cx + float(dx), cy + float(dy)))
        z_center = self.elevation(cx, cy)
        z_min = min(zs)
        z_max = max(zs)
        root_ext = 0.0 if (self.is_flat() and safety_embed_m <= 0.0) else ((z_max - z_min) + safety_embed_m)
        return {
            "z_center_m": round(z_center, 6),
            "z_seabed_min_m": round(z_min, 6),
            "z_seabed_max_m": round(z_max, 6),
            "datum_z_seated_m": round(z_max, 6),
            "root_embed_depth_m": round(root_ext, 6),
            "under_skirt_gap_m": max(0.0, z_max - root_ext - z_min),
        }

    def to_dict(self) -> Dict[str, float]:
        return {
            "slope_x": self.slope_x,
            "slope_y": self.slope_y,
            "ridge_amp_m": self.ridge_amp_m,
            "wave_amp_m": self.wave_amp_m,
            "datum_offset_z_m": self.datum_offset_z_m,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], length_scale: float = 1.0) -> "BathymetryField":
        if not isinstance(data, dict):
            raise ValueError("Terrain / seabed configuration must be a dict")
        # Normalize ONLY keys present in `data` and reject unknown keys across ALL modes (`P1-05`, `P2-04`)
        si = normalize_group_dict(data, "seabed", length_scale=length_scale, allow_unknown=False)
        mode = str(si.get("mode", "undulating")).strip().lower()
        z0 = float(si.get("datum_offset_z_m", 0.0))

        if mode == "flat":
            disallowed_flat = {k for k in ("slope_x", "slope_y", "ridge_amp_m", "wave_amp_m") if k in si and abs(float(si[k])) > 1e-12}
            if disallowed_flat:
                raise ValueError(f"Seabed mode='flat' cannot have non-zero slope/ridge fields: {sorted(disallowed_flat)}")
            return cls.flat(datum_offset_z_m=z0)

        if mode == "sloped":
            disallowed_sloped = {k for k in ("ridge_amp_m", "wave_amp_m") if k in si and abs(float(si[k])) > 1e-12}
            if disallowed_sloped:
                raise ValueError(f"Seabed mode='sloped' cannot have non-zero ridge/wave fields: {sorted(disallowed_sloped)}")
            return cls.sloped(
                slope_x=float(si.get("slope_x", 0.0)),
                slope_y=float(si.get("slope_y", 0.0)),
                datum_offset_z_m=z0,
            )

        if mode != "undulating":
            raise ValueError(f"Unsupported seabed mode '{mode}'; expected 'flat', 'sloped', or 'undulating'")

        return cls(
            slope_x=float(si.get("slope_x", 0.008)),
            slope_y=float(si.get("slope_y", -0.005)),
            ridge_amp_m=float(si["ridge_amp_m"]) if "ridge_amp_m" in si else 0.65,
            wave_amp_m=float(si["wave_amp_m"]) if "wave_amp_m" in si else 0.18,
            datum_offset_z_m=z0,
        )


def subdivide_mesh_max_edge(
    vertices: np.ndarray,
    faces: np.ndarray,
    max_xy_edge_m: float = 0.40,
    max_passes: int = 6,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Conformally splits triangles whose XY projection edge exceeds `max_xy_edge_m` via longest-edge
    1-to-2 / 1-to-4 midpoint bisection while strictly preserving watertight 2-manifold topology!
    Eliminates long straight chords over curved bathymetry (`P1-01`: `12 m` `BERM-UMB` chord -> `<= 0.40 m`).
    """
    v = vertices.astype(np.float64).copy()
    f = faces.astype(np.int32).copy()

    for _ in range(max_passes):
        t = v[f]
        l01 = np.hypot(t[:, 1, 0] - t[:, 0, 0], t[:, 1, 1] - t[:, 0, 1])
        l12 = np.hypot(t[:, 2, 0] - t[:, 1, 0], t[:, 2, 1] - t[:, 1, 1])
        l20 = np.hypot(t[:, 0, 0] - t[:, 2, 0], t[:, 0, 1] - t[:, 2, 1])
        long_01 = l01 > max_xy_edge_m
        long_12 = l12 > max_xy_edge_m
        long_20 = l20 > max_xy_edge_m
        if not (np.any(long_01) or np.any(long_12) or np.any(long_20)):
            break

        mid_map: Dict[Tuple[int, int], int] = {}
        v_list = v.tolist()

        def get_mid(ia: int, ib: int) -> int:
            key = (ia, ib) if ia < ib else (ib, ia)
            m_idx = mid_map.get(key)
            if m_idx is None:
                m_idx = len(v_list)
                pa, pb = v_list[ia], v_list[ib]
                v_list.append([0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2])])
                mid_map[key] = m_idx
            return m_idx

        # Pre-populate midpoints for all edges exceeding max_xy_edge_m so shared edges split identically on both sides!
        for tri, s01, s12, s20 in zip(f.tolist(), long_01.tolist(), long_12.tolist(), long_20.tolist()):
            a, b, c = tri
            if s01:
                get_mid(a, b)
            if s12:
                get_mid(b, c)
            if s20:
                get_mid(c, a)

        new_faces = []
        for a, b, c in f.tolist():
            m01 = mid_map.get((a, b) if a < b else (b, a))
            m12 = mid_map.get((b, c) if b < c else (c, b))
            m20 = mid_map.get((c, a) if c < a else (a, c))
            n_split = (m01 is not None) + (m12 is not None) + (m20 is not None)
            if n_split == 0:
                new_faces.append([a, b, c])
            elif n_split == 3:
                new_faces.extend([
                    [a, m01, m20],
                    [m01, b, m12],
                    [m20, m12, c],
                    [m01, m12, m20],
                ])
            elif n_split == 1:
                if m01 is not None:
                    new_faces.extend([[a, m01, c], [m01, b, c]])
                elif m12 is not None:
                    new_faces.extend([[a, b, m12], [a, m12, c]])
                else:
                    new_faces.extend([[a, b, m20], [m20, b, c]])
            else:
                # 2 split edges: rotate so unsplit edge is (c, a), split edges are (a,b)->m01 and (b,c)->m12
                if m20 is None:
                    u0, u1, u2, e01, e12 = a, b, c, m01, m12
                elif m01 is None:
                    u0, u1, u2, e01, e12 = b, c, a, m12, m20
                else:
                    u0, u1, u2, e01, e12 = c, a, b, m20, m01
                new_faces.extend([
                    [e01, u1, e12],
                    [u0, e01, e12],
                    [u0, e12, u2],
                ])

        v = np.asarray(v_list, dtype=np.float64)
        f = np.asarray(new_faces, dtype=np.int32)

    return v, f


def _plane_heights(tris: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Evaluate nonvertical triangle planes, pairing each point with its triangle."""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    dz = np.einsum("ij,ij->i", n[:, :2], xy - tris[:, 0, :2])
    return tris[:, 0, 2] - dz / n[:, 2]


def _vertical_overlay(upper: np.ndarray, lower: np.ndarray, exclude_xy=None) -> np.ndarray:
    """Return (x, y, z_upper, z_lower) on overlapping triangle projection vertices.

    On each overlap polygon the vertical difference is affine. Its extrema lie
    on the polygon vertices, including intersections along the edges of both
    triangulations. Vertical walls are bounded by their incident cap faces on
    closed meshes. The optional XY exclusion uses a polygonal boundary.
    """
    empty = np.empty((0, 4), dtype=np.float64)
    if not len(upper) or not len(lower):
        return empty
    lo = np.maximum(upper[:, :, :2].min(axis=(0, 1)), lower[:, :, :2].min(axis=(0, 1)))
    hi = np.minimum(upper[:, :, :2].max(axis=(0, 1)), lower[:, :, :2].max(axis=(0, 1)))
    if np.any(lo > hi):
        return empty

    def projected(tris):
        xy = tris[:, :, :2]
        active = np.all((xy.min(axis=1) <= hi) & (xy.max(axis=1) >= lo), axis=1)
        t = tris[active]
        nz = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 2]
        return t[np.abs(nz) > 1e-12]

    a, b = projected(upper), projected(lower)
    if not len(a) or not len(b):
        return empty
    ap, bp = shapely.polygons(a[:, :, :2]), shapely.polygons(b[:, :, :2])
    if exclude_xy is not None:
        ap = shapely.difference(ap, exclude_xy)
    ia, ib = shapely.STRtree(bp).query(ap, predicate="intersects")
    if not len(ia):
        return empty
    polygons = shapely.intersection(ap[ia], bp[ib])
    xy, pairs = shapely.get_coordinates(polygons, return_index=True)
    return np.column_stack((xy, _plane_heights(a[ia[pairs]], xy), _plane_heights(b[ib[pairs]], xy)))


def audit_seated_mesh_seabed_conformality(
    v_world: np.ndarray,
    f_world: np.ndarray,
    terrain: BathymetryField,
    domain_box_xy: Tuple[float, float, float, float],
    is_porous_trimmed: bool = False,
    nx: int = 97,
    ny: int = 73,
    support_centers_xy: Optional[np.ndarray] = None,
    support_face_indices: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Audits true seabed seating across vertices, edge midpoints, AND interior triangle barycenters
    of the bottom skirt / base faces (`P1-01`), returning exact unrounded high-precision gap/burial
    maxima and 3D witness coordinates `(X, Y, Z)`.
    """
    tris = v_world[f_world]
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nlen = np.linalg.norm(nrm, axis=1)
    valid = nlen > 1e-12
    tris_v = tris[valid]
    nz_hat = nrm[valid, 2] / nlen[valid]

    if support_face_indices is not None:
        # The porous mesh retains the same faces throughout seating. Identify
        # its root before the warp, independently of its eventual gap.
        declared = np.zeros(len(tris), dtype=bool)
        declared[support_face_indices] = True
        bot_mask = declared[valid] & (nz_hat < 0)
    elif is_porous_trimmed:
        bot_mask = nz_hat < -1e-9
    else:
        # Bottom cap of embedded skirt/mudmat/conductor (`z == z_min_mesh`)
        z_cent = tris_v[:, :, 2].mean(axis=1)
        bot_mask = (nz_hat < -0.75) & (z_cent <= float(v_world[:, 2].min()) + 0.02)

    # A low root on one sleeper cannot establish support of all the others.
    # Check the lowest surface at every declared cutout center independently.
    bot_tris = tris_v[bot_mask]
    missing = []
    center_pts = []
    if support_centers_xy is not None:
        downward = tris_v[nz_hat < -1e-9]
        caps = shapely.polygons(downward[:, :, :2])
        for xy in support_centers_xy:
            covering = downward[shapely.intersects_xy(caps, xy[0], xy[1])]
            if not len(covering):
                missing.append([float(xy[0]), float(xy[1])])
                continue
            lowest = _plane_heights(covering, np.broadcast_to(xy, (len(covering), 2))).min()
            center_pts.append([xy[0], xy[1], lowest])
    supported = bool(len(bot_tris) and not missing)
    a, b, c = bot_tris[:, 0], bot_tris[:, 1], bot_tris[:, 2]
    sample_pts = np.vstack([
        a, b, c,
        0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a),
        (a + b + c) / 3.0,
        0.6 * a + 0.2 * b + 0.2 * c,
        0.2 * a + 0.6 * b + 0.2 * c,
        0.2 * a + 0.2 * b + 0.6 * c,
        np.asarray(center_pts, dtype=np.float64).reshape(-1, 3),
    ])
    bed_faces = terrain.surface_triangles(domain_box_xy, nx, ny)
    cap_overlay = _vertical_overlay(bot_tris, bed_faces)
    sample_pts = np.vstack((sample_pts, cap_overlay[:, :3]))
    z_bed_disc = terrain.discretized_elevation_array(sample_pts[:, :2], domain_box_xy, nx=nx, ny=ny)
    gaps = sample_pts[:, 2] - z_bed_disc  # > 0 means floating above seabed!
    idx_max_gap = int(np.argmax(gaps)) if len(gaps) else None
    max_gap_m = max(0.0, float(gaps[idx_max_gap])) if idx_max_gap is not None else 0.0
    gap_xyz = sample_pts[idx_max_gap].tolist() if idx_max_gap is not None else None

    # Check ALL vertices/barycenters for illegal burial on trimmed porous meshes, or root embedment depth on solids
    all_bary = np.vstack([v_world, tris_v.mean(axis=1), sample_pts])
    if is_porous_trimmed:
        other_caps = tris_v[(nz_hat < -1e-9) & ~bot_mask]
        all_bary = np.vstack((all_bary, _vertical_overlay(other_caps, bed_faces)[:, :3]))
    z_bed_all = terrain.discretized_elevation_array(all_bary[:, :2], domain_box_xy, nx=nx, ny=ny)
    burials = z_bed_all - all_bary[:, 2]  # > 0 means below seabed
    idx_max_bur = int(np.argmax(burials))
    max_burial_m = max(0.0, float(burials[idx_max_bur]))
    burial_xyz = [round(float(v), 6) for v in all_bary[idx_max_bur]]

    return {
        "support_evaluated": supported,
        "support_face_count": int(len(bot_tris)),
        "missing_support_centers_xy_m": missing,
        "max_under_skirt_gap_m": max_gap_m,
        "max_under_skirt_gap_mm": round(max_gap_m * 1000.0, 4),
        "max_gap_witness_xyz_m": gap_xyz,
        "max_sub_seabed_depth_m": max_burial_m,
        "max_sub_seabed_witness_xyz_m": burial_xyz,
        "illegal_porous_burial_m": max_burial_m if is_porous_trimmed else 0.0,
    }
