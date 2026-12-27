"""
3D surface intersection and sampled volumetric interference audit (`P1-08`, `P0-01`).

The volume probes can miss very small features and do not prove disjointness.
The following regimes are distinguished within numerical tolerances:
1. Transverse non-coplanar triangle-triangle crossings (including edge-edge diagonal crossings
   where Möller-Trumbore `u + v < 1 - eps` previously missed triangulation diagonals!).
2. Partial corner/column overlaps between boxes with coplanar caps (e.g. Codex counterexample
   `A = [0,1]^3, B = A + (15/16, -15/16, 0)` -> `62.5 x 62.5 x 1000 mm` overlap).
3. Coplanar overlapping slabs / cubes (`50%` overlap).
4. Strictly nested containment (`B` inside `A` with zero surface triangle intersections).
5. Flush exterior face/edge/corner contact (`0.0 mm` touching, zero volumetric interpenetration -> `0` illegal hits).
6. Authorized port-mating zones (`AUTHORIZED_PORT_MATE` vs `ILLEGAL_COLLISION`) when two connected
   units use an explicit weld/collar overlap inside the target flange cylinder.
"""
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

# Numerical distance tolerance in metres for near-coincident compiled surfaces.
_CROSSING_TOL_M = 2.0e-5


@dataclass
class AuthorizedPortMateZone:
    """Bounded cylindrical mating zone around a verified pipeline-to-equipment port joint."""
    link_id: str
    unit_a: str
    unit_b: str
    center_xyz_m: Tuple[float, float, float]
    normal_xyz: Tuple[float, float, float]
    max_radius_m: float
    max_axial_depth_m: float

    def __post_init__(self) -> None:
        c, n = np.asarray(self.center_xyz_m, dtype=float), np.asarray(self.normal_xyz, dtype=float)
        if (c.shape != (3,) or n.shape != (3,) or not np.isfinite(c).all()
                or not np.isfinite(n).all() or not 0 < np.linalg.norm(n) < math.inf
                or not 0 < self.max_radius_m < math.inf or not 0 < self.max_axial_depth_m < math.inf):
            raise ValueError("A mating cylinder needs a finite center, nonzero normal and positive finite dimensions")

    def contains_points(self, pts: np.ndarray) -> np.ndarray:
        if len(pts) == 0:
            return np.zeros(0, dtype=bool)
        c = np.asarray(self.center_xyz_m, dtype=np.float64)
        n = np.asarray(self.normal_xyz, dtype=np.float64)
        n = n / np.linalg.norm(n)
        rel = pts - c[None, :]
        axial = rel @ n
        radial_vec = rel - axial[:, None] * n[None, :]
        radial = np.linalg.norm(radial_vec, axis=1)
        return (np.abs(axial) <= self.max_axial_depth_m + 1e-12) & (radial <= self.max_radius_m + 1e-12)


def batch_seg_pierces_tri_interior(
    p0: np.ndarray, p1: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """Vectorized Möller-Trumbore segment-triangle pierce check (boundary-tolerant on target triangle edges)."""
    d = p1 - p0
    e1 = b - a
    e2 = c - a
    h = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(det) >= 1e-11
    out = np.zeros(len(p0), dtype=bool)
    if not np.any(valid):
        return out

    idx = np.where(valid)[0]
    f_inv = 1.0 / det[idx]
    s = p0[idx] - a[idx]
    u = f_inv * np.einsum("ij,ij->i", s, h[idx])
    m_u = (u > eps) & (u < 1.0 - eps)
    if not np.any(m_u):
        return out

    idx2 = idx[m_u]
    f2 = f_inv[m_u]
    u2 = u[m_u]
    q = np.cross(s[m_u], e1[idx2])
    v = f2 * np.einsum("ij,ij->i", d[idx2], q)
    m_v = (v > eps) & (u2 + v < 1.0 - eps)
    if not np.any(m_v):
        return out

    idx3 = idx2[m_v]
    t = f2[m_v] * np.einsum("ij,ij->i", e2[idx3], q[m_v])
    m_t = (t > 1e-5) & (t < 1.0 - 1e-5)
    out[idx3[m_t]] = True
    return out


def _triangle_plane_clip_interval(
    tri: np.ndarray, signed_dists: np.ndarray, line_dir: np.ndarray, line_orig: np.ndarray
) -> Optional[Tuple[float, float, np.ndarray, np.ndarray]]:
    """
    Clips a 3D triangle `tri` (3, 3) that strictly straddles a plane (`min(d) < -tol` and `max(d) > tol`)
    against the plane `d = 0`, returning `(t_min, t_max, pt_min, pt_max)` along `line_dir`.
    Invariant to quad diagonal triangulation (`u + v = 1` edges are interior or vertices of the clip!).
    """
    pts_hit: List[np.ndarray] = []
    for k in range(3):
        dk = float(signed_dists[k])
        dn = float(signed_dists[(k + 1) % 3])
        pk = tri[k]
        pn = tri[(k + 1) % 3]
        if abs(dk) <= 1e-9:
            pts_hit.append(pk)
        if (dk < -1e-9 and dn > 1e-9) or (dk > 1e-9 and dn < -1e-9):
            alpha = dk / (dk - dn)
            pts_hit.append(pk + alpha * (pn - pk))
    if len(pts_hit) < 2:
        return None
    ts = [float(np.dot(p - line_orig, line_dir)) for p in pts_hit]
    i_min = int(np.argmin(ts))
    i_max = int(np.argmax(ts))
    return ts[i_min], ts[i_max], pts_hit[i_min], pts_hit[i_max]


def detect_transverse_triangle_intersections(
    ti: np.ndarray,
    tj: np.ndarray,
    straddle_tol_m: float = _CROSSING_TOL_M,
    *,
    witness_segments: Optional[List[np.ndarray]] = None,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Detects genuine 3D transverse triangle-triangle intersections across candidate pairs `(K, 3, 3)`:
    - Requires BOTH triangles to strictly straddle each other's supporting plane by `> straddle_tol_m`
      (so flush exterior face-to-face, edge-to-face, or corner-to-face contact has `0` false positives),
      AND their clipped 1D segments along the plane-intersection line `n1 x n2` to overlap by `> straddle_tol_m`
      for oblique intersections across triangulation diagonals.
    - Also runs interior segment-triangle pierce as a backup for single-vertex-shared open triangle pairs.
    Returns `(hit_mask, witness_midpoints)`.
    """
    k_len = len(ti)
    if k_len == 0:
        return np.zeros(0, dtype=bool), []

    ti, tj = np.asarray(ti, dtype=np.float64), np.asarray(tj, dtype=np.float64)
    n1 = np.cross(ti[:, 1] - ti[:, 0], ti[:, 2] - ti[:, 0])
    n2 = np.cross(tj[:, 1] - tj[:, 0], tj[:, 2] - tj[:, 0])
    l1 = np.linalg.norm(n1, axis=1, keepdims=True)
    l2 = np.linalg.norm(n2, axis=1, keepdims=True)
    non_deg = (l1[:, 0] > 1e-12) & (l2[:, 0] > 1e-12)
    hits = np.zeros(k_len, dtype=bool)
    witness_pts: List[np.ndarray] = []
    if not np.any(non_deg):
        return hits, witness_pts

    u1 = np.zeros_like(n1)
    u2 = np.zeros_like(n2)
    u1[non_deg] = n1[non_deg] / l1[non_deg]
    u2[non_deg] = n2[non_deg] / l2[non_deg]

    d1 = np.einsum("ij,ij->i", u1, ti[:, 0])
    d2 = np.einsum("ij,ij->i", u2, tj[:, 0])

    # Signed distances of tj vertices to plane 1, and ti vertices to plane 2
    s2 = np.einsum("ikj,ij->ik", tj, u1) - d1[:, None]
    s1 = np.einsum("ikj,ij->ik", ti, u2) - d2[:, None]

    straddle = (
        non_deg
        & (s2.min(axis=1) < -straddle_tol_m)
        & (s2.max(axis=1) > straddle_tol_m)
        & (s1.min(axis=1) < -straddle_tol_m)
        & (s1.max(axis=1) > straddle_tol_m)
    )
    cand_indices = np.where(straddle)[0]
    for idx in cand_indices:
        ldir = np.cross(u1[idx], u2[idx])
        lnorm = float(np.linalg.norm(ldir))
        if lnorm <= 1e-8:
            continue
        ldir = ldir / lnorm
        lorig = ti[idx, 0]
        iv1 = _triangle_plane_clip_interval(ti[idx], s1[idx], ldir, lorig)
        if iv1 is None:
            continue
        iv2 = _triangle_plane_clip_interval(tj[idx], s2[idx], ldir, lorig)
        if iv2 is None:
            continue
        t_lo = max(iv1[0], iv2[0])
        t_hi = min(iv1[1], iv2[1])
        if t_hi - t_lo > straddle_tol_m:
            hits[idx] = True
            # Reconstruct actual 3D midpoint on the shared intersection line!
            p_base = iv1[2] - iv1[0] * ldir
            witness_pts.append(p_base + 0.5 * (t_lo + t_hi) * ldir)
            if witness_segments is not None:
                witness_segments.append(np.array([p_base + t_lo * ldir, p_base + t_hi * ldir]))

    # Backup interior segment-triangle pierce for 1-shared-vertex open test triangles where one vertex sits at s=0
    rem = np.where(~hits & non_deg)[0]
    if len(rem) > 0:
        for src, dst, signed in ((ti, tj, s1), (tj, ti, s2)):
            for edge in range(3):
                nxt = (edge + 1) % 3
                d0, d1 = signed[rem, edge], signed[rem, nxt]
                ix = rem[(np.minimum(d0, d1) < -straddle_tol_m)
                         & (np.maximum(d0, d1) > straddle_tol_m)]
                if not len(ix):
                    continue
                pierced = batch_seg_pierces_tri_interior(
                    src[ix, edge], src[ix, nxt], dst[ix, 0], dst[ix, 1], dst[ix, 2])
                for k in ix[pierced]:
                    # The midpoint between centroids need not be on either
                    # triangle. Reconstruct the actual piercing point instead.
                    t = signed[k, edge] / (signed[k, edge] - signed[k, nxt])
                    p = src[k, edge] + t * (src[k, nxt] - src[k, edge])
                    if witness_segments is not None:
                        witness_segments.append(np.array([p, p]))
                    if not hits[k]:
                        hits[k] = True
                        witness_pts.append(p)

    return hits, witness_pts


def _has_triangle_contact(a: np.ndarray, b: np.ndarray) -> bool:
    """Separating-axis contact test, including in-plane axes for coplanar faces."""
    if not len(a):
        return False
    ea, eb = np.roll(a, -1, axis=1) - a, np.roll(b, -1, axis=1) - b
    na, nb = np.cross(ea[:, 0], ea[:, 1]), np.cross(eb[:, 0], eb[:, 1])
    active = (np.linalg.norm(na, axis=1) > 1e-12) & (np.linalg.norm(nb, axis=1) > 1e-12)

    def separated(axis):
        pa = np.einsum("ikj,ij->ik", a, axis)
        pb = np.einsum("ikj,ij->ik", b, axis)
        eps = 1e-9 * np.linalg.norm(axis, axis=1)
        return (pa.max(axis=1) + eps < pb.min(axis=1)) | (pb.max(axis=1) + eps < pa.min(axis=1))

    active &= ~(separated(na) | separated(nb))
    for i in range(3):
        active &= ~(separated(np.cross(na, ea[:, i])) | separated(np.cross(nb, eb[:, i])))
        for j in range(3):
            active &= ~separated(np.cross(ea[:, i], eb[:, j]))
        if not np.any(active):
            return False
    return bool(active.any())


def points_inside_closed_shell_zray(pts: np.ndarray, s_tris: np.ndarray) -> np.ndarray:
    """
    Vectorized +Z ray signed winding test returning a boolean mask `(P,)` indicating which
    points in `pts` `(P, 3)` lie strictly inside the closed shell `s_tris` `(T, 3, 3)`.
    Perturbs `(x, y)` by irrational sub-nanometer offsets so rays never hit triangle edges/vertices.
    """
    if len(pts) == 0 or len(s_tris) == 0:
        return np.zeros(len(pts), dtype=bool)
    px = pts[:, 0][:, None] + 1.3719e-8
    py = pts[:, 1][:, None] + 2.1937e-8
    pz = pts[:, 2][:, None]

    v0, v1, v2 = s_tris[:, 0], s_tris[:, 1], s_tris[:, 2]
    area2 = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v1[:, 1] - v0[:, 1]) * (v2[:, 0] - v0[:, 0])
    act = np.abs(area2) > 1e-12
    if not np.any(act):
        return np.zeros(len(pts), dtype=bool)
    v0, v1, v2, area2 = v0[act], v1[act], v2[act], area2[act]

    tx0 = np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])[None, :]
    tx1 = np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])[None, :]
    ty0 = np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])[None, :]
    ty1 = np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])[None, :]
    tz1 = np.maximum(np.maximum(v0[:, 2], v1[:, 2]), v2[:, 2])[None, :]

    cand = (px >= tx0) & (px <= tx1) & (py >= ty0) & (py <= ty1) & (tz1 > pz)
    if not np.any(cand):
        return np.zeros(len(pts), dtype=bool)

    pi, ti = np.where(cand)
    px_c, py_c, pz_c = px[pi, 0], py[pi, 0], pz[pi, 0]
    a, b, c, ar2 = v0[ti], v1[ti], v2[ti], area2[ti]

    w0 = (b[:, 0] - px_c) * (c[:, 1] - py_c) - (b[:, 1] - py_c) * (c[:, 0] - px_c)
    w1 = (c[:, 0] - px_c) * (a[:, 1] - py_c) - (c[:, 1] - py_c) * (a[:, 0] - px_c)
    w2 = (a[:, 0] - px_c) * (b[:, 1] - py_c) - (a[:, 1] - py_c) * (b[:, 0] - px_c)
    inside_2d = np.where(ar2 > 0, (w0 >= 0) & (w1 >= 0) & (w2 >= 0), (w0 <= 0) & (w1 <= 0) & (w2 <= 0))
    if not np.any(inside_2d):
        return np.zeros(len(pts), dtype=bool)

    pi2, ti2 = pi[inside_2d], ti[inside_2d]
    w0_2, w1_2, w2_2, ar2_2 = w0[inside_2d], w1[inside_2d], w2[inside_2d], ar2[inside_2d]
    z_hit = (w0_2 * v0[ti2, 2] + w1_2 * v1[ti2, 2] + w2_2 * v2[ti2, 2]) / ar2_2
    above = z_hit > pz_c[inside_2d] + 1e-6
    if not np.any(above):
        return np.zeros(len(pts), dtype=bool)

    pi3 = pi2[above]
    sgn = np.where(ar2_2[above] > 0, 1, -1)
    wind = np.bincount(pi3, weights=sgn, minlength=len(pts))
    return np.abs(wind) > 0.5


def _build_inward_surface_probes(st: np.ndarray, eps: float = 1.5e-4) -> np.ndarray:
    nrm = np.cross(st[:, 1] - st[:, 0], st[:, 2] - st[:, 0])
    nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
    vn = nlen[:, 0] > 1e-11
    if not np.any(vn):
        return np.zeros((0, 3), dtype=np.float64)
    stv = st[vn]
    n_hat = nrm[vn] / nlen[vn]
    eps_in = eps * n_hat
    p_c = stv.mean(axis=1) - eps_in
    p_0 = (0.76 * stv[:, 0] + 0.12 * stv[:, 1] + 0.12 * stv[:, 2]) - eps_in
    p_1 = (0.12 * stv[:, 0] + 0.76 * stv[:, 1] + 0.12 * stv[:, 2]) - eps_in
    p_2 = (0.12 * stv[:, 0] + 0.12 * stv[:, 1] + 0.76 * stv[:, 2]) - eps_in
    p_3 = (0.90 * stv[:, 0] + 0.05 * stv[:, 1] + 0.05 * stv[:, 2]) - eps_in
    p_4 = (0.05 * stv[:, 0] + 0.90 * stv[:, 1] + 0.05 * stv[:, 2]) - eps_in
    p_5 = (0.05 * stv[:, 0] + 0.05 * stv[:, 1] + 0.90 * stv[:, 2]) - eps_in
    return np.vstack([p_c, p_0, p_1, p_2, p_3, p_4, p_5])


def _adaptive_overlap_grid_probes(ov_min: np.ndarray, ov_max: np.ndarray, n_grid: int = 6) -> np.ndarray:
    """Build an interior lattice to probe the overlap box above numerical tolerance."""
    span = ov_max - ov_min
    if np.any(span <= _CROSSING_TOL_M):
        return np.zeros((0, 3), dtype=np.float64)
    pad = np.minimum(0.08 * span, 0.45 * span)
    xs = np.linspace(ov_min[0] + pad[0], ov_max[0] - pad[0], n_grid)
    ys = np.linspace(ov_min[1] + pad[1], ov_max[1] - pad[1], n_grid)
    zs = np.linspace(ov_min[2] + pad[2], ov_max[2] - pad[2], n_grid)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])


def audit_pair_3d_collision(
    v_a: np.ndarray,
    f_a: np.ndarray,
    v_b: np.ndarray,
    f_b: np.ndarray,
    unit_a: str = "A",
    unit_b: str = "B",
    authorized_zones: Optional[List[AuthorizedPortMateZone]] = None,
) -> Dict[str, Any]:
    """
    Checks pairwise 3D mesh crossings and probes volume overlap between two closed 2-manifold units:
    - Classifies interaction into:
      `DISJOINT`, `FLUSH_TOUCH`, `AUTHORIZED_PORT_MATE`, `TRANSVERSE_PENETRATION`,
      `COPLANAR_OVERLAP`, or `NESTED_CONTAINMENT`.
    """
    v_a, v_b = np.asarray(v_a, dtype=np.float64), np.asarray(v_b, dtype=np.float64)
    if not len(f_a) or not len(f_b) or not np.isfinite(v_a).all() or not np.isfinite(v_b).all():
        raise ValueError("3D collision audit requires nonempty meshes with finite coordinates")

    min_a, max_a = v_a.min(axis=0), v_a.max(axis=0)
    min_b, max_b = v_b.min(axis=0), v_b.max(axis=0)
    if np.any(min_a > max_b + 1e-4) or np.any(max_a < min_b - 1e-4):
        return {
            "unit_a": unit_a, "unit_b": unit_b, "classification": "DISJOINT",
            "illegal_hits": 0, "authorized_mate_hits": 0, "estimated_overlap_volume_m3": 0.0,
        }

    tris_a = v_a[f_a]
    tris_b = v_b[f_b]
    ta_min, ta_max = tris_a.min(axis=1) - 1e-6, tris_a.max(axis=1) + 1e-6
    tb_min, tb_max = tris_b.min(axis=1) - 1e-6, tris_b.max(axis=1) + 1e-6

    # Filter triangles into the shared AABB first for speed
    ov_lo_loose = np.maximum(min_a, min_b) - 1e-4
    ov_hi_loose = np.minimum(max_a, max_b) + 1e-4
    ma = np.all((ta_max >= ov_lo_loose) & (ta_min <= ov_hi_loose), axis=1)
    mb = np.all((tb_max >= ov_lo_loose) & (tb_min <= ov_hi_loose), axis=1)
    idx_a = np.where(ma)[0]
    idx_b = np.where(mb)[0]

    pair_ia = []
    pair_ib = []
    if len(idx_a) > 0 and len(idx_b) > 0:
        sub_b_min = tb_min[idx_b]
        sub_b_max = tb_max[idx_b]
        for ia in idx_a:
            b0, b1 = ta_min[ia], ta_max[ia]
            ov = (
                (sub_b_min[:, 0] <= b1[0]) & (sub_b_max[:, 0] >= b0[0])
                & (sub_b_min[:, 1] <= b1[1]) & (sub_b_max[:, 1] >= b0[1])
                & (sub_b_min[:, 2] <= b1[2]) & (sub_b_max[:, 2] >= b0[2])
            )
            if np.any(ov):
                jb = idx_b[ov]
                pair_ia.append(np.full(len(jb), ia, dtype=np.int32))
                pair_ib.append(jb.astype(np.int32))

    trans_witness_pts: List[np.ndarray] = []
    segments: List[np.ndarray] = []
    if pair_ia:
        pa = np.concatenate(pair_ia)
        pb = np.concatenate(pair_ib)
        _, trans_witness_pts = detect_transverse_triangle_intersections(
            tris_a[pa], tris_b[pb], witness_segments=segments if authorized_zones else None)

    # Volumetric overlap checks inside strict 3D AABB overlap
    ov_min = np.maximum(min_a, min_b)
    ov_max = np.minimum(max_a, max_b)
    ov_span = ov_max - ov_min
    vol_witness_pts: List[np.ndarray] = []
    est_overlap_vol_m3 = 0.0

    if np.all(ov_span > _CROSSING_TOL_M):
        grid_pts = _adaptive_overlap_grid_probes(ov_min, ov_max, n_grid=6)
        if len(grid_pts) > 0:
            in_both_grid = points_inside_closed_shell_zray(grid_pts, tris_a) & points_inside_closed_shell_zray(grid_pts, tris_b)
            if np.any(in_both_grid):
                vol_witness_pts.append(grid_pts[in_both_grid])
                box_vol = float(ov_span[0] * ov_span[1] * ov_span[2])
                est_overlap_vol_m3 = box_vol * (float(np.sum(in_both_grid)) / len(grid_pts))

        pa_in = _build_inward_surface_probes(tris_a)
        pb_in = _build_inward_surface_probes(tris_b)
        pa_box = pa_in[np.all((pa_in >= ov_min - 1e-4) & (pa_in <= ov_max + 1e-4), axis=1)]
        pb_box = pb_in[np.all((pb_in >= ov_min - 1e-4) & (pb_in <= ov_max + 1e-4), axis=1)]
        if len(pa_box) > 256:
            pa_box = pa_box[np.linspace(0, len(pa_box) - 1, 256).astype(int)]
        if len(pb_box) > 256:
            pb_box = pb_box[np.linspace(0, len(pb_box) - 1, 256).astype(int)]
        if len(pa_box) > 0:
            hit_ab = points_inside_closed_shell_zray(pa_box, tris_b) & points_inside_closed_shell_zray(pa_box, tris_a)
            if np.any(hit_ab):
                vol_witness_pts.append(pa_box[hit_ab])
        if len(pb_box) > 0:
            hit_ba = points_inside_closed_shell_zray(pb_box, tris_a) & points_inside_closed_shell_zray(pb_box, tris_b)
            if np.any(hit_ba):
                vol_witness_pts.append(pb_box[hit_ba])

    all_witness = []
    if trans_witness_pts:
        all_witness.append(np.asarray(trans_witness_pts, dtype=np.float64))
    if vol_witness_pts:
        all_witness.extend(vol_witness_pts)

    if not all_witness:
        # Overlapping AABBs alone cannot prove contact (e.g. coaxial voids).
        touching = bool(pair_ia) and _has_triangle_contact(tris_a[pa], tris_b[pb])
        return {
            "unit_a": unit_a,
            "unit_b": unit_b,
            "classification": "FLUSH_TOUCH" if touching else "DISJOINT",
            "illegal_hits": 0,
            "authorized_mate_hits": 0,
            "estimated_overlap_volume_m3": 0.0,
        }

    pts_cat = np.vstack(all_witness)
    auth_mask = np.zeros(len(pts_cat), dtype=bool)
    segment_ok = np.zeros(len(segments), dtype=bool)
    for zn in (authorized_zones or []):
        if {zn.unit_a, zn.unit_b} == {unit_a, unit_b}:
            auth_mask |= zn.contains_points(pts_cat)
            if segments:
                # An entire clipped segment must fit in one convex cylinder.
                # Two unrelated zones cannot authorize opposite ends of a cut.
                both = zn.contains_points(np.asarray(segments).reshape(-1, 3)).reshape(-1, 2)
                segment_ok |= both.all(axis=1)

    if segments and not segment_ok.all():
        uncovered = np.asarray(segments)[~segment_ok].reshape(-1, 3)
        pts_cat = np.vstack((pts_cat, uncovered))
        auth_mask = np.concatenate((auth_mask, np.zeros(len(uncovered), dtype=bool)))

    illegal_cnt = int(np.sum(~auth_mask))
    auth_cnt = int(np.sum(auth_mask))

    if illegal_cnt == 0 and auth_cnt > 0:
        cls_tag = "AUTHORIZED_PORT_MATE"
    elif len(trans_witness_pts) == 0:
        # Pure volumetric hit without surface intersection -> nested containment or exact coplanar overlap
        nested_a_in_b = np.all(min_a >= min_b - 1e-4) and np.all(max_a <= max_b + 1e-4)
        nested_b_in_a = np.all(min_b >= min_a - 1e-4) and np.all(max_b <= max_a + 1e-4)
        cls_tag = "NESTED_CONTAINMENT" if (nested_a_in_b or nested_b_in_a) else "COPLANAR_OVERLAP"
    else:
        cls_tag = "TRANSVERSE_PENETRATION"

    sample_xyz = [round(float(c), 5) for c in pts_cat[~auth_mask][0]] if illegal_cnt > 0 else [round(float(c), 5) for c in pts_cat[0]]
    return {
        "unit_a": unit_a,
        "unit_b": unit_b,
        "classification": cls_tag,
        "illegal_hits": illegal_cnt,
        "authorized_mate_hits": auth_cnt,
        "transverse_triangle_hits": len(trans_witness_pts),
        "estimated_overlap_volume_m3": round(float(est_overlap_vol_m3), 6),
        "witness_xyz_m": sample_xyz,
    }


def min_surface_distance_between_meshes(
    v_a: np.ndarray, f_a: np.ndarray, v_b: np.ndarray, f_b: np.ndarray, samples_per_tri: int = 7
) -> Tuple[float, Tuple[float, float, float]]:
    """
    Computes an accurate upper-tight 3D surface distance [m] between two triangle meshes by
    dense barycentric + edge + vertex sampling and `cKDTree` nearest-neighbor query (`P0-01`).
    """
    from scipy.spatial import cKDTree

    def _dense_surface_pts(v: np.ndarray, f: np.ndarray) -> np.ndarray:
        tris = v[f]
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        barys = [
            v,
            (a + b + c) / 3.0,
            0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a),
            0.7 * a + 0.15 * b + 0.15 * c,
            0.15 * a + 0.7 * b + 0.15 * c,
            0.15 * a + 0.15 * b + 0.7 * c,
        ]
        if samples_per_tri >= 12:
            barys.extend([
                0.25 * a + 0.25 * b + 0.50 * c,
                0.25 * a + 0.50 * b + 0.25 * c,
                0.50 * a + 0.25 * b + 0.25 * c,
            ])
        return np.vstack(barys)

    pa = _dense_surface_pts(v_a, f_a)
    pb = _dense_surface_pts(v_b, f_b)
    tree_b = cKDTree(pb)
    dists, idxs = tree_b.query(pa, k=1)
    i_best = int(np.argmin(dists))
    mid = 0.5 * (pa[i_best] + pb[int(idxs[i_best])])
    return float(dists[i_best]), (round(float(mid[0]), 5), round(float(mid[1]), 5), round(float(mid[2]), 5))
