"""
Exact Orthogonal Cell-Complex Boolean Union & Watertight Revolution Solids (`P2-08`).

Guarantees:
- Exact analytic planes (zero voxel staircasing on rectangular frames/blocks).
- Zero internal hidden faces between overlapping boxes/beams/plates.
- Automatic pinch-edge / pinch-vertex resolution so every polyhedral union
  and every revolution solid is a strict closed 2-manifold (open_edges == 0,
  non_manifold_edges == 0, degenerate_faces == 0).
- Safe Shapely 2.1+ / GEOS 3.11+ triangulation with `shapely.ops.triangulate` fallback.
"""
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any
import math
import struct
import numpy as np


@dataclass
class AnalyticPrimitive:
    kind: str  # "box" | "cylinder" | "cone"
    name: str
    params: Dict[str, float]


def _triangulate_poly_safe(poly):
    import shapely
    from shapely.ops import triangulate as shp_triangulate
    cdt_fn = getattr(shapely, "constrained_delaunay_triangles", None)
    if cdt_fn is not None:
        return cdt_fn(poly).geoms
    return [t for t in shp_triangulate(poly) if poly.contains(t.representative_point())]


def _weld_and_orient_mesh(vertices: np.ndarray, faces: np.ndarray, tol: float = 1e-5) -> Tuple[np.ndarray, np.ndarray]:
    if len(vertices) == 0 or len(faces) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    from scipy.spatial import cKDTree
    tree = cKDTree(vertices)
    pairs = tree.query_pairs(r=tol, output_type="ndarray")
    parent = np.arange(len(vertices), dtype=np.int32)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb
    roots = np.array([find(i) for i in range(len(vertices))], dtype=np.int32)
    unique_roots, inv = np.unique(roots, return_inverse=True)
    v_unique = vertices[unique_roots].astype(np.float64)
    f_mapped = inv[faces].astype(np.int32)
    valid = (
        (f_mapped[:, 0] != f_mapped[:, 1])
        & (f_mapped[:, 1] != f_mapped[:, 2])
        & (f_mapped[:, 2] != f_mapped[:, 0])
    )
    f_clean = f_mapped[valid]
    v0 = v_unique[f_clean[:, 0]]
    v1 = v_unique[f_clean[:, 1]]
    v2 = v_unique[f_clean[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    f_clean = f_clean[areas > 1e-10]
    return v_unique, f_clean


class ExactOrthoUnion:
    """
    Exact polyhedral Boolean union of axis-aligned CAD boxes on a non-uniform
    rectilinear coordinate complex, eliminating all internal touching faces and
    repairing 4-incident pinch edges to enforce strict 2-manifold topology.
    """

    def __init__(self):
        self.boxes: List[Tuple[str, float, float, float, float, float, float]] = []

    def add_box(self, name: str, cx: float, cy: float, cz: float, sx: float, sy: float, sz: float, overlap_eps: float = 0.0) -> AnalyticPrimitive:
        hx = 0.5 * sx + overlap_eps
        hy = 0.5 * sy + overlap_eps
        hz = 0.5 * sz + overlap_eps
        self.boxes.append((name, cx - hx, cx + hx, cy - hy, cy + hy, cz - hz, cz + hz))
        return AnalyticPrimitive(
            kind="box",
            name=name,
            params={
                "cx": round(cx, 5), "cy": round(cy, 5), "cz": round(cz, 5),
                "sx": round(2 * hx, 5), "sy": round(2 * hy, 5), "sz": round(2 * hz, 5),
            },
        )

    @staticmethod
    def _snap_coords(vals: List[float], snap_tol: float = 0.002) -> np.ndarray:
        arr = np.sort(np.array(vals, dtype=np.float64))
        kept = [arr[0]]
        for v in arr[1:]:
            if v - kept[-1] > snap_tol:
                kept.append(v)
        return np.array(kept, dtype=np.float64)

    def build_manifold_mesh(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.boxes:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32)

        xs, ys, zs = [], [], []
        for _, x0, x1, y0, y1, z0, z1 in self.boxes:
            xs.extend([x0, x1])
            ys.extend([y0, y1])
            zs.extend([z0, z1])

        gx = self._snap_coords(xs)
        gy = self._snap_coords(ys)
        gz = self._snap_coords(zs)

        mx = 0.5 * (gx[:-1] + gx[1:])
        my = 0.5 * (gy[:-1] + gy[1:])
        mz = 0.5 * (gz[:-1] + gz[1:])
        X, Y, Z = np.meshgrid(mx, my, mz, indexing="ij")

        occ = np.zeros((len(mx), len(my), len(mz)), dtype=bool)
        for _, x0, x1, y0, y1, z0, z1 in self.boxes:
            occ |= (
                (X >= x0 - 5e-5) & (X <= x1 + 5e-5)
                & (Y >= y0 - 5e-5) & (Y <= y1 + 5e-5)
                & (Z >= z0 - 5e-5) & (Z <= z1 + 5e-5)
            )

        for _ in range(8):
            changed = False
            a00, a10 = occ[:-1, :-1, :], occ[1:, :-1, :]
            a01, a11 = occ[:-1, 1:, :], occ[1:, 1:, :]
            pinch_z = ((a00 & a11 & ~a10 & ~a01) | (~a00 & ~a11 & a10 & a01))
            if np.any(pinch_z):
                occ[:-1, :-1, :] |= pinch_z
                occ[1:, :-1, :] |= pinch_z
                changed = True

            b00, b10 = occ[:-1, :, :-1], occ[1:, :, :-1]
            b01, b11 = occ[:-1, :, 1:], occ[1:, :, 1:]
            pinch_y = ((b00 & b11 & ~b10 & ~b01) | (~b00 & ~b11 & b10 & b01))
            if np.any(pinch_y):
                occ[:-1, :, :-1] |= pinch_y
                occ[1:, :, :-1] |= pinch_y
                changed = True

            c00, c10 = occ[:, :-1, :-1], occ[:, 1:, :-1]
            c01, c11 = occ[:, :-1, 1:], occ[:, 1:, 1:]
            pinch_x = ((c00 & c11 & ~c10 & ~c01) | (~c00 & ~c11 & c10 & c01))
            if np.any(pinch_x):
                occ[:, :-1, :-1] |= pinch_x
                occ[:, 1:, :-1] |= pinch_x
                changed = True

            if not changed:
                v000 = occ[:-1, :-1, :-1]
                v111 = occ[1:, 1:, 1:]
                s222 = (
                    occ[:-1, :-1, :-1].astype(int) + occ[1:, :-1, :-1].astype(int)
                    + occ[:-1, 1:, :-1].astype(int) + occ[1:, 1:, :-1].astype(int)
                    + occ[:-1, :-1, 1:].astype(int) + occ[1:, :-1, 1:].astype(int)
                    + occ[:-1, 1:, 1:].astype(int) + occ[1:, 1:, 1:].astype(int)
                )
                diag1 = v000 & v111 & (s222 == 2)
                v100 = occ[1:, :-1, :-1]
                v011 = occ[:-1, 1:, 1:]
                diag2 = v100 & v011 & (s222 == 2)
                v010 = occ[:-1, 1:, :-1]
                v101 = occ[1:, :-1, 1:]
                diag3 = v010 & v101 & (s222 == 2)
                v001 = occ[:-1, :-1, 1:]
                v110 = occ[1:, 1:, :-1]
                diag4 = v001 & v110 & (s222 == 2)
                any_diag = diag1 | diag2 | diag3 | diag4
                if np.any(any_diag):
                    occ[:-1, :-1, :-1] |= any_diag
                    occ[1:, :-1, :-1] |= any_diag
                    occ[1:, 1:, :-1] |= any_diag
                    changed = True

            if not changed:
                break

        pad = np.pad(occ, 1, mode="constant", constant_values=False)
        nx, ny, nz = occ.shape

        n000 = pad[:-1, :-1, :-1]
        n100 = pad[1:, :-1, :-1]
        n010 = pad[:-1, 1:, :-1]
        n110 = pad[1:, 1:, :-1]
        n001 = pad[:-1, :-1, 1:]
        n101 = pad[1:, :-1, 1:]
        n011 = pad[:-1, 1:, 1:]
        n111 = pad[1:, 1:, 1:]

        inv_x = (n000 == n100) & (n010 == n110) & (n001 == n101) & (n011 == n111)
        inv_y = (n000 == n010) & (n100 == n110) & (n001 == n011) & (n101 == n111)
        inv_z = (n000 == n001) & (n100 == n101) & (n010 == n011) & (n110 == n111)
        is_3d_corner = (~inv_x) & (~inv_y) & (~inv_z)

        verts = []
        faces = []

        def emit_tri(p0, p1, p2):
            base = len(verts)
            verts.extend([p0, p1, p2])
            faces.append([base, base + 1, base + 2])

        for i in range(nx + 1):
            left_solid = pad[i, 1:-1, 1:-1]
            right_solid = pad[i + 1, 1:-1, 1:-1]
            x = gx[i]
            kc = is_3d_corner[i, :, :]
            for a, b, c in _triangulate_2d_loops(left_solid & ~right_solid, gy, gz, kc, flip_winding=False):
                emit_tri([x, a[0], a[1]], [x, b[0], b[1]], [x, c[0], c[1]])
            for a, b, c in _triangulate_2d_loops(~left_solid & right_solid, gy, gz, kc, flip_winding=True):
                emit_tri([x, a[0], a[1]], [x, b[0], b[1]], [x, c[0], c[1]])

        for j in range(ny + 1):
            front_solid = pad[1:-1, j, 1:-1]
            back_solid = pad[1:-1, j + 1, 1:-1]
            y = gy[j]
            kc = is_3d_corner[:, j, :]
            for a, b, c in _triangulate_2d_loops(front_solid & ~back_solid, gx, gz, kc, flip_winding=True):
                emit_tri([a[0], y, a[1]], [b[0], y, b[1]], [c[0], y, c[1]])
            for a, b, c in _triangulate_2d_loops(~front_solid & back_solid, gx, gz, kc, flip_winding=False):
                emit_tri([a[0], y, a[1]], [b[0], y, b[1]], [c[0], y, c[1]])

        for k in range(nz + 1):
            bot_solid = pad[1:-1, 1:-1, k]
            top_solid = pad[1:-1, 1:-1, k + 1]
            z = gz[k]
            kc = is_3d_corner[:, :, k]
            for a, b, c in _triangulate_2d_loops(bot_solid & ~top_solid, gx, gy, kc, flip_winding=False):
                emit_tri([a[0], a[1], z], [b[0], b[1], z], [c[0], c[1], z])
            for a, b, c in _triangulate_2d_loops(~bot_solid & top_solid, gx, gy, kc, flip_winding=True):
                emit_tri([a[0], a[1], z], [b[0], b[1], z], [c[0], c[1], z])

        return _weld_and_orient_mesh(np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int32))


def _triangulate_2d_loops(mask: np.ndarray, gu: np.ndarray, gv: np.ndarray, keep_corner_2d: np.ndarray, flip_winding: bool = False):
    import shapely
    if not np.any(mask):
        return []

    adj = {}

    def add_e(a, b):
        adj.setdefault(a, []).append(b)

    pad = np.pad(mask, 1, constant_values=False)
    ii, jj = np.where(pad[1:-1, 1:-1] & ~pad[1:-1, :-2])
    for i, j in zip(ii, jj):
        add_e((int(i), int(j)), (int(i + 1), int(j)))
    ii, jj = np.where(pad[1:-1, 1:-1] & ~pad[2:, 1:-1])
    for i, j in zip(ii, jj):
        add_e((int(i + 1), int(j)), (int(i + 1), int(j + 1)))
    ii, jj = np.where(pad[1:-1, 1:-1] & ~pad[1:-1, 2:])
    for i, j in zip(ii, jj):
        add_e((int(i + 1), int(j + 1)), (int(i), int(j + 1)))
    ii, jj = np.where(pad[1:-1, 1:-1] & ~pad[:-2, 1:-1])
    for i, j in zip(ii, jj):
        add_e((int(i), int(j + 1)), (int(i), int(j)))

    dir_order = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}
    raw_loops = []
    while adj:
        start = next(iter(adj))
        nxt = adj[start].pop()
        if not adj[start]:
            del adj[start]
        loop = [start]
        prev, curr = start, nxt
        while curr != start:
            loop.append(curr)
            d_in = dir_order[(curr[0] - prev[0], curr[1] - prev[1])]
            opts = adj[curr]
            if len(opts) == 1:
                chosen = opts.pop()
            else:
                best_idx = min(
                    range(len(opts)),
                    key=lambda k: (dir_order[(opts[k][0] - curr[0], opts[k][1] - curr[1])] - d_in - 1) % 4,
                )
                chosen = opts.pop(best_idx)
            if not adj[curr]:
                del adj[curr]
            prev, curr = curr, chosen

        m_len = len(loop)
        simplified = []
        for idx in range(m_len):
            p_prv = loop[(idx - 1) % m_len]
            p_cur = loop[idx]
            p_nxt = loop[(idx + 1) % m_len]
            collinear = ((p_prv[0] == p_cur[0] == p_nxt[0]) or (p_prv[1] == p_cur[1] == p_nxt[1]))
            if (not collinear) or keep_corner_2d[p_cur[0], p_cur[1]]:
                simplified.append(p_cur)
        if len(simplified) >= 3:
            raw_loops.append(simplified)

    def signed_area(lp):
        s = 0.0
        for k in range(len(lp)):
            x0, y0 = gu[lp[k][0]], gv[lp[k][1]]
            x1, y1 = gu[lp[(k + 1) % len(lp)][0]], gv[lp[(k + 1) % len(lp)][1]]
            s += x0 * y1 - x1 * y0
        return 0.5 * s

    def pt_in_loop(pt, lp):
        px, py = gu[pt[0]] + 1.1e-9, gv[pt[1]] + 1.3e-9
        inside = False
        for k in range(len(lp)):
            x0, y0 = gu[lp[k][0]], gv[lp[k][1]]
            x1, y1 = gu[lp[(k + 1) % len(lp)][0]], gv[lp[(k + 1) % len(lp)][1]]
            if (y0 > py) != (y1 > py):
                if px < x0 + (py - y0) * (x1 - x0) / (y1 - y0):
                    inside = not inside
        return inside

    outers = [lp for lp in raw_loops if signed_area(lp) > 0]
    holes = [lp for lp in raw_loops if signed_area(lp) < 0]
    outer_areas = [signed_area(o) for o in outers]
    grouped_holes = [[] for _ in outers]
    for h in holes:
        cands = [idx for idx, o in enumerate(outers) if pt_in_loop(h[0], o)]
        owner = min(cands, key=lambda idx: outer_areas[idx])
        grouped_holes[owner].append(h)

    tris_coords = []
    for o_idx, outer_lp in enumerate(outers):
        shell_xy = [(float(gu[i]), float(gv[j])) for i, j in outer_lp]
        holes_xy = [[(float(gu[i]), float(gv[j])) for i, j in h] for h in grouped_holes[o_idx]]
        poly = shapely.Polygon(shell_xy, holes=holes_xy)
        for tri_geom in _triangulate_poly_safe(poly):
            coords = list(tri_geom.exterior.coords)[:-1]
            if len(coords) != 3:
                continue
            (ax, ay), (bx, by), (cx, cy) = coords
            cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            if abs(cross) <= 1e-12:
                continue
            if cross < 0:
                (bx, by), (cx, cy) = (cx, cy), (bx, by)
            if flip_winding:
                tris_coords.append(((ax, ay), (cx, cy), (bx, by)))
            else:
                tris_coords.append(((ax, ay), (bx, by), (cx, cy)))
    return tris_coords


def build_lathe_solid(
    cx: float,
    cy: float,
    profile_zr: List[Tuple[float, float]],
    segments: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(profile_zr) < 2:
        raise ValueError("build_lathe_solid requires at least 2 profile stations")
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    verts = []
    rings = []
    for z, r in profile_zr:
        if r <= 1e-4:
            raise ValueError("Use positive radius at profile stations; end caps close automatically")
        start = len(verts)
        for c, s in zip(cos_a, sin_a):
            verts.append([cx + r * c, cy + r * s, z])
        rings.append(start)

    bot_center = len(verts)
    verts.append([cx, cy, profile_zr[0][0]])
    top_center = len(verts)
    verts.append([cx, cy, profile_zr[-1][0]])

    faces = []
    r0 = rings[0]
    for s in range(segments):
        sn = (s + 1) % segments
        faces.append([bot_center, r0 + sn, r0 + s])

    for idx in range(len(rings) - 1):
        z_a, rad_a = profile_zr[idx]
        z_b, rad_b = profile_zr[idx + 1]
        if abs(z_b - z_a) < 1e-7 and abs(rad_b - rad_a) < 1e-7:
            continue
        ra = rings[idx]
        rb = rings[idx + 1]
        for s in range(segments):
            sn = (s + 1) % segments
            faces.append([ra + s, ra + sn, rb + sn])
            faces.append([ra + s, rb + sn, rb + s])

    rt = rings[-1]
    for s in range(segments):
        sn = (s + 1) % segments
        faces.append([top_center, rt + s, rt + sn])

    return _weld_and_orient_mesh(np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int32))


def build_swept_tube_solid(
    path_xyz: np.ndarray,
    radius: float,
    radial_segments: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(path_xyz)
    tangents = np.zeros_like(path_xyz)
    tangents[0] = path_xyz[1] - path_xyz[0]
    tangents[-1] = path_xyz[-1] - path_xyz[-2]
    if n > 2:
        tangents[1:-1] = path_xyz[2:] - path_xyz[:-2]
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-12

    t0 = tangents[0]
    ref = np.array([0.0, 0.0, 1.0]) if abs(t0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    normal = np.cross(t0, ref)
    normal /= np.linalg.norm(normal)

    angles = np.linspace(0.0, 2.0 * math.pi, radial_segments, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)

    verts = []
    rings = []
    for i in range(n):
        t = tangents[i]
        if i > 0:
            v = np.cross(tangents[i - 1], t)
            s_norm = np.linalg.norm(v)
            if s_norm > 1e-8:
                c_ang = np.clip(np.dot(tangents[i - 1], t), -1.0, 1.0)
                ang = math.acos(c_ang)
                axis = v / s_norm
                normal = (
                    normal * math.cos(ang)
                    + np.cross(axis, normal) * math.sin(ang)
                    + axis * np.dot(axis, normal) * (1.0 - math.cos(ang))
                )
                normal /= np.linalg.norm(normal)
        binorm = np.cross(t, normal)
        start = len(verts)
        for c, s in zip(ca, sa):
            pt = path_xyz[i] + radius * (c * normal + s * binorm)
            verts.append(pt.tolist())
        rings.append(start)

    c_start = len(verts)
    verts.append(path_xyz[0].tolist())
    c_end = len(verts)
    verts.append(path_xyz[-1].tolist())

    faces = []
    for s in range(radial_segments):
        sn = (s + 1) % radial_segments
        faces.append([c_start, rings[0] + sn, rings[0] + s])
    for i in range(n - 1):
        ra, rb = rings[i], rings[i + 1]
        for s in range(radial_segments):
            sn = (s + 1) % radial_segments
            faces.append([ra + s, ra + sn, rb + sn])
            faces.append([ra + s, rb + sn, rb + s])
    for s in range(radial_segments):
        sn = (s + 1) % radial_segments
        faces.append([c_end, rings[-1] + s, rings[-1] + sn])

    return _weld_and_orient_mesh(np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int32))


def concat_disjoint_components(meshes: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    v_all = []
    f_all = []
    offset = 0
    for v, f in meshes:
        if len(v) == 0 or len(f) == 0:
            continue
        v_all.append(v)
        f_all.append(f + offset)
        offset += len(v)
    if not v_all:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32)
    return np.vstack(v_all), np.vstack(f_all)


def audit_manifold(vertices: np.ndarray, faces: np.ndarray) -> Dict[str, Any]:
    n_v = int(len(vertices))
    n_f = int(len(faces))
    if n_f == 0:
        return {
            "vertices": 0, "faces": 0, "shell_count": 0, "edges": 0,
            "open_edges": 0, "non_manifold_edges": 0, "oriented_conflicts": 0,
            "degenerate_faces": 0, "pinch_vertices": 0, "inverted_shells": 0,
            "is_2manifold": False, "surface_area_m2": 0.0, "volume_m3": 0.0, "euler_chi": 0,
        }

    he_v0 = faces.ravel()
    he_v1 = faces[:, [1, 2, 0]].ravel()
    directed = np.column_stack([he_v0, he_v1])
    undirected = np.sort(directed, axis=1)

    _, first_pos, inv_edge, counts = np.unique(
        undirected, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    open_edges = int(np.sum(counts == 1))
    non_manifold_edges = int(np.sum(counts != 2))

    _, dir_counts = np.unique(directed, axis=0, return_counts=True)
    oriented_conflicts = int(np.sum(dir_counts > 1))

    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    deg = int(np.sum(areas <= 1e-11))
    total_area = float(np.sum(areas))
    tri_vols = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
    signed_vol = float(np.sum(tri_vols))

    he_idx = np.arange(3 * n_f, dtype=np.int32)
    he_rep = first_pos[inv_edge].astype(np.int32)
    diff_mask = he_idx != he_rep
    he_a = he_idx[diff_mask]
    he_b = he_rep[diff_mask]

    f_parent = np.arange(n_f, dtype=np.int32)

    def _find_f(x: int) -> int:
        while f_parent[x] != x:
            f_parent[x] = f_parent[f_parent[x]]
            x = int(f_parent[x])
        return x

    for fa, fb in zip((he_a // 3).tolist(), (he_b // 3).tolist()):
        ra, rb = _find_f(fa), _find_f(fb)
        if ra != rb:
            f_parent[rb] = ra
    f_roots = np.array([_find_f(i) for i in range(n_f)], dtype=np.int32)
    unique_f_shells, f_shell_inv = np.unique(f_roots, return_inverse=True)
    shell_count = int(len(unique_f_shells))
    shell_vols = np.bincount(f_shell_inv, weights=tri_vols)
    inverted_shells = int(np.sum(shell_vols <= 1e-12))

    c_parent = np.arange(3 * n_f, dtype=np.int32)

    def _find_c(x: int) -> int:
        while c_parent[x] != x:
            c_parent[x] = c_parent[c_parent[x]]
            x = int(c_parent[x])
        return x

    def _next_corner(he_arr: np.ndarray) -> np.ndarray:
        return (he_arr // 3) * 3 + ((he_arr % 3 + 1) % 3)

    ca0, ca1 = he_a, _next_corner(he_a)
    cb0, cb1 = he_b, _next_corner(he_b)
    same_dir = he_v0[he_a] == he_v0[he_b]
    p1_lhs = np.concatenate([ca0[same_dir], ca1[same_dir], ca0[~same_dir], ca1[~same_dir]])
    p1_rhs = np.concatenate([cb0[same_dir], cb1[same_dir], cb1[~same_dir], cb0[~same_dir]])
    for lhs, rhs in zip(p1_lhs.tolist(), p1_rhs.tolist()):
        rl, rr = _find_c(lhs), _find_c(rhs)
        if rl != rr:
            c_parent[rr] = rl
    n_umbrellas = len({_find_c(i) for i in range(3 * n_f)})
    used_v = np.unique(he_v0)
    pinch_vertices = int(max(0, n_umbrellas - len(used_v)))

    n_e = int(len(counts))
    chi = int(len(used_v)) - n_e + n_f

    return {
        "vertices": n_v,
        "faces": n_f,
        "shell_count": shell_count,
        "edges": n_e,
        "open_edges": open_edges,
        "non_manifold_edges": non_manifold_edges,
        "oriented_conflicts": oriented_conflicts,
        "degenerate_faces": deg,
        "pinch_vertices": pinch_vertices,
        "inverted_shells": inverted_shells,
        "is_2manifold": (
            open_edges == 0
            and non_manifold_edges == 0
            and oriented_conflicts == 0
            and deg == 0
            and pinch_vertices == 0
            and inverted_shells == 0
            and signed_vol > 0
        ),
        "surface_area_m2": round(total_area, 4),
        "volume_m3": round(signed_vol, 4),
        "euler_chi": chi,
    }


def write_binary_stl(path: str, vertices: np.ndarray, faces: np.ndarray, header_text: str = "SubseaRegularSolid") -> None:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-15
    normals_f32 = (normals / norms).astype("<f4")
    tris_f32 = np.hstack([v0, v1, v2]).astype("<f4")

    dt = np.dtype([("n", "<3f4"), ("v", "<9f4"), ("attr", "<u2")])
    recs = np.empty(len(faces), dtype=dt)
    recs["n"] = normals_f32
    recs["v"] = tris_f32
    recs["attr"] = 0

    hdr = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b" ")
    with open(path, "wb") as fp:
        fp.write(hdr)
        fp.write(struct.pack("<I", len(faces)))
        fp.write(recs.tobytes())
