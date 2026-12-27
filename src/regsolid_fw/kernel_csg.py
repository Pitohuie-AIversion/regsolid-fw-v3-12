"""
True Single-Shell Watertight 2-Manifold CSG Kernel (`ZSlabExactCSG`),
Horizontal Multi-Band Cylinder Compiler, & Exact 3D Self-Intersection Auditor (`P1-02`, `P1-06`, `P1-08`, `P2-08`).
"""
import math
from typing import List, Tuple, Any
import numpy as np
import shapely
from shapely.geometry import Polygon, MultiPolygon, box as shp_box
from shapely.affinity import rotate as shp_rotate, translate as shp_translate
from shapely.ops import unary_union, triangulate as shp_triangulate

from .kernel_manifold import _weld_and_orient_mesh
from .collision import (
    detect_transverse_triangle_intersections,
    points_inside_closed_shell_zray,
    _adaptive_overlap_grid_probes,
    _build_inward_surface_probes,
)


def triangulate_polygon_2d_safe(poly: Polygon):
    """
    Triangulates a 2D Shapely Polygon (including interior holes) using GEOS 3.11+ / Shapely 2.1+
    `constrained_delaunay_triangles`, with a safe `shapely.ops.triangulate` + interior-point filter
    fallback for older GEOS builds (`P2-08`).
    """
    cdt_fn = getattr(shapely, "constrained_delaunay_triangles", None)
    if cdt_fn is not None:
        return cdt_fn(poly).geoms
    raw_tris = shp_triangulate(poly)
    return [t for t in raw_tris if poly.contains(t.representative_point())]


def _poly_to_list(geom) -> List[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 1e-10 else []
    if isinstance(geom, (MultiPolygon, shapely.GeometryCollection)):
        return [g for g in geom.geoms if isinstance(g, Polygon) and not g.is_empty and g.area > 1e-10]
    return []


def _split_ring_at_points(ring_coords, extra_pts_xy: List[Tuple[float, float]], tol: float = 1.5e-5) -> List[Tuple[float, float]]:
    pts = list(ring_coords)[:-1]
    n = len(pts)
    if not extra_pts_xy or n < 3:
        return pts
    arr_ex = np.array(extra_pts_xy, dtype=np.float64)
    new_ring: List[Tuple[float, float]] = []
    for i in range(n):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % n]
        if not new_ring or math.hypot(ax - new_ring[-1][0], ay - new_ring[-1][1]) > 1.5e-5:
            new_ring.append((ax, ay))
        dx, dy = bx - ax, by - ay
        seg_len2 = dx * dx + dy * dy
        if seg_len2 < 1e-14:
            continue
        t = ((arr_ex[:, 0] - ax) * dx + (arr_ex[:, 1] - ay) * dy) / seg_len2
        seg_L = math.sqrt(seg_len2)
        eps_t = 1.5e-5 / seg_L
        mask = (t > eps_t) & (t < 1.0 - eps_t)
        if np.any(mask):
            cand = arr_ex[mask]
            tc = t[mask]
            dist = np.hypot(cand[:, 0] - (ax + tc * dx), cand[:, 1] - (ay + tc * dy))
            hits = np.where(dist <= tol)[0]
            if len(hits) > 0:
                for h_idx in hits[np.argsort(tc[hits])]:
                    pt_ins = (float(cand[h_idx, 0]), float(cand[h_idx, 1]))
                    if math.hypot(pt_ins[0] - new_ring[-1][0], pt_ins[1] - new_ring[-1][1]) > 1.5e-5:
                        new_ring.append(pt_ins)
    if len(new_ring) > 1 and math.hypot(new_ring[0][0] - new_ring[-1][0], new_ring[0][1] - new_ring[-1][1]) <= 1.5e-5:
        new_ring.pop()
    return new_ring


class ZSlabExactCSG:
    def __init__(self, snap_z: float = 0.0005, grid_prec: float = 1e-4):
        self.items = []
        self.protected_zs = set()
        self.snap_z = snap_z
        self.grid_prec = grid_prec

    def add_box(self, cx: float, cy: float, cz: float, sx: float, sy: float, sz: float, yaw_deg: float = 0.0) -> None:
        b = shp_box(-0.5 * sx, -0.5 * sy, 0.5 * sx, 0.5 * sy)
        if abs(yaw_deg) > 1e-4:
            b = shp_rotate(b, yaw_deg, origin=(0.0, 0.0))
        b = shp_translate(b, xoff=cx, yoff=cy)
        self.items.append(("extrude", cz - 0.5 * sz, cz + 0.5 * sz, b))

    def add_horiz_cylinder(
        self,
        cx: float,
        cy: float,
        cz: float,
        length_m: float,
        radius_m: float,
        yaw_deg: float = 0.0,
        z_bands: int = 9,
    ) -> None:
        """
        Slices a horizontal yaw-oriented cylinder of radius `R` into `z_bands` horizontal
        midpoint-chord slabs (`w(z) = 2*sqrt(R^2 - dz^2)`), matching circular area `pi*R^2`
        approximately. The area error depends on the band count and grid precision.
        """
        nb = max(5, int(z_bands))
        z_edges = np.linspace(-radius_m, radius_m, nb + 1)
        for i in range(nb):
            za_rel, zb_rel = float(z_edges[i]), float(z_edges[i + 1])
            z_mid_rel = 0.5 * (za_rel + zb_rel)
            half_w = math.sqrt(max(1e-6, radius_m * radius_m - z_mid_rel * z_mid_rel))
            b = shp_box(-0.5 * length_m, -half_w, 0.5 * length_m, half_w)
            if abs(yaw_deg) > 1e-4:
                b = shp_rotate(b, yaw_deg, origin=(0.0, 0.0))
            b = shp_translate(b, xoff=cx, yoff=cy)
            z0, z1 = round(cz + za_rel, 6), round(cz + zb_rel, 6)
            self.protected_zs.add(z0)
            self.protected_zs.add(z1)
            self.items.append(("extrude", z0, z1, b))

    def add_polygon_prism(self, poly_2d: Polygon, z0: float, z1: float) -> None:
        if z1 - z0 > 1e-5 and not poly_2d.is_empty:
            self.items.append(("extrude", z0, z1, poly_2d))

    def add_lathe_profile(self, cx: float, cy: float, profile_zr: List[Tuple[float, float]], segments: int = 28) -> None:
        ang = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
        ca, sa = np.cos(ang), np.sin(ang)
        for (za, ra), (zb, rb) in zip(profile_zr[:-1], profile_zr[1:]):
            if zb - za <= 1e-4:
                continue
            za_f, zb_f = round(float(za), 6), round(float(zb), 6)
            # Protect explicit lathe/frustum transition stations from collapsing during Z-plane snapping (`P1-02`)
            self.protected_zs.add(za_f)
            self.protected_zs.add(zb_f)
            if abs(ra - rb) <= 1e-4:
                pts = [(cx + ra * c, cy + ra * s) for c, s in zip(ca, sa)]
                self.items.append(("extrude", za_f, zb_f, Polygon(pts)))
            else:
                self.items.append(("frustum", za_f, zb_f, float(cx), float(cy), float(ra), float(rb), int(segments)))

    def build_manifold(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.items:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32)

        # Order-independent axial subdivision of tall frustums overlapping ANY extrude or non-coaxial frustum
        expanded_items = []
        for idx_i, it in enumerate(self.items):
            if it[0] != "frustum":
                expanded_items.append(it)
                continue
            _, za, zb, cx, cy, ra, rb, segs = it
            r_max = max(ra, rb)
            ang_chk = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
            p_max = Polygon([(cx + r_max * math.cos(a), cy + r_max * math.sin(a)) for a in ang_chk])
            needs_sub = False
            if (zb - za) > 0.14:
                for idx_j, other in enumerate(self.items):
                    if idx_j == idx_i or not (zb > other[1] + 1e-4 and za < other[2] - 1e-4):
                        continue
                    if other[0] == "frustum" and math.hypot(other[3] - cx, other[4] - cy) > 1e-4:
                        if math.hypot(other[3] - cx, other[4] - cy) < r_max + max(other[5], other[6]) + 1e-3:
                            needs_sub = True
                            break
                    elif other[0] == "extrude" and p_max.intersects(other[3]):
                        needs_sub = True
                        break
            n_sub = max(1, int(math.ceil((zb - za) / 0.12))) if needs_sub else 1
            for s_i in range(n_sub):
                t0, t1 = s_i / n_sub, (s_i + 1) / n_sub
                expanded_items.append((
                    "frustum",
                    za + t0 * (zb - za), za + t1 * (zb - za),
                    cx, cy,
                    ra + t0 * (rb - ra), ra + t1 * (rb - ra),
                    segs,
                ))

        raw_zs = list(self.protected_zs)
        for it in expanded_items:
            raw_zs.extend([it[1], it[2]])
        arr_z = np.sort(np.unique(np.round(np.array(raw_zs, dtype=np.float64), 7)))
        zs = [float(arr_z[0])]
        eff_snap = min(self.snap_z, 0.002)
        for v in arr_z[1:]:
            vf = float(v)
            is_prot = any(abs(vf - pz) <= 1e-6 for pz in self.protected_zs)
            if is_prot:
                if vf - zs[-1] > 1e-5:
                    zs.append(vf)
            elif vf - zs[-1] > eff_snap:
                zs.append(vf)
        zs_arr = np.array(zs, dtype=np.float64)

        def snap_z_val(v: float) -> float:
            idx = int(np.argmin(np.abs(zs_arr - v)))
            return float(zs_arr[idx]) if abs(zs_arr[idx] - v) <= max(eff_snap * 1.05, 1e-5) else float(v)

        norm_items = []
        z_set = set()
        for it in expanded_items:
            z0 = snap_z_val(it[1])
            z1 = snap_z_val(it[2])
            if z1 - z0 <= 1e-5:
                continue
            z_set.add(z0)
            z_set.add(z1)
            norm_items.append((it[0], z0, z1, *it[3:]))
        z_levels = sorted(z_set)
        M = len(z_levels) - 1

        P_bot: List[Any] = []
        P_top: List[Any] = []
        slab_extrude_polys: List[List[Polygon]] = []
        slab_frustums: List[List[Tuple[Polygon, Polygon]]] = []

        for k in range(M):
            za, zb = z_levels[k], z_levels[k + 1]
            z_mid = 0.5 * (za + zb)
            ext_list = []
            frust_candidates = []
            for it in norm_items:
                if it[1] <= z_mid <= it[2]:
                    if it[0] == "extrude":
                        ext_list.append(it[3])
                    else:
                        _, iz0, iz1, cx, cy, r0, r1, segs = it
                        ta = (za - iz0) / (iz1 - iz0)
                        tb = (zb - iz0) / (iz1 - iz0)
                        ra = r0 + ta * (r1 - r0)
                        rb = r0 + tb * (r1 - r0)
                        ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
                        pb = Polygon([(cx + ra * math.cos(a), cy + ra * math.sin(a)) for a in ang])
                        pt = Polygon([(cx + rb * math.cos(a), cy + rb * math.sin(a)) for a in ang])
                        pm = Polygon([(cx + 0.5 * (ra + rb) * math.cos(a), cy + 0.5 * (ra + rb) * math.sin(a)) for a in ang])
                        frust_candidates.append((pb, pt, pm))

            if ext_list:
                ext_union = unary_union(ext_list)
                plist = _poly_to_list(ext_union)
                weld_pads = []
                for ia in range(len(plist)):
                    for ib in range(ia + 1, len(plist)):
                        inter_pt = plist[ia].intersection(plist[ib])
                        if not inter_pt.is_empty:
                            weld_pads.append(inter_pt.buffer(0.004, cap_style=3, join_style=2))
                if weld_pads:
                    ext_union = unary_union([ext_union] + weld_pads)
            else:
                ext_union = Polygon()

            n_fc = len(frust_candidates)
            must_fuse = [False] * n_fc
            if n_fc > 1:
                f_hulls = [unary_union([fc[0], fc[1]]) for fc in frust_candidates]
                for ia in range(n_fc):
                    for ib in range(ia + 1, n_fc):
                        if f_hulls[ia].intersects(f_hulls[ib]):
                            must_fuse[ia] = True
                            must_fuse[ib] = True

            changed_fc = True
            while changed_fc:
                changed_fc = False
                for idx_fc, (pb, pt, pm) in enumerate(frust_candidates):
                    if must_fuse[idx_fc]:
                        continue
                    if not ext_union.is_empty and (ext_union.intersects(pb) or ext_union.intersects(pt)):
                        must_fuse[idx_fc] = True
                        changed_fc = True
                if any(must_fuse):
                    fused_pms = [frust_candidates[i][2] for i in range(n_fc) if must_fuse[i]]
                    base_geoms = ([ext_union] if not ext_union.is_empty else []) + fused_pms
                    ext_union = unary_union(base_geoms)

            if not ext_union.is_empty:
                plist2 = _poly_to_list(ext_union)
                wpads2 = []
                for ia in range(len(plist2)):
                    for ib in range(ia + 1, len(plist2)):
                        ipt = plist2[ia].intersection(plist2[ib])
                        if not ipt.is_empty:
                            wpads2.append(ipt.buffer(0.004, cap_style=3, join_style=2))
                if wpads2:
                    ext_union = unary_union([ext_union] + wpads2)

            pure_frusts = [
                (frust_candidates[i][0], frust_candidates[i][1])
                for i in range(n_fc)
                if not must_fuse[i]
            ]

            slab_extrude_polys.append(_poly_to_list(ext_union))
            slab_frustums.append(pure_frusts)

            bot_all = list(_poly_to_list(ext_union)) + [pf[0] for pf in pure_frusts]
            top_all = list(_poly_to_list(ext_union)) + [pf[1] for pf in pure_frusts]
            P_bot.append(unary_union(bot_all) if bot_all else Polygon())
            P_top.append(unary_union(top_all) if top_all else Polygon())

        for _pass in range(3):
            changed_pinch = False
            for k in range(1, M):
                if slab_frustums[k - 1] or slab_frustums[k]:
                    continue
                du = P_top[k - 1].difference(P_bot[k])
                dd = P_bot[k].difference(P_top[k - 1])
                if du.is_empty or dd.is_empty:
                    continue
                pinch = du.boundary.intersection(dd.boundary)
                if pinch.is_empty:
                    continue
                ov2d = P_top[k - 1].intersection(P_bot[k])
                has_2d_ov = (not ov2d.is_empty and ov2d.area > 1e-10)
                bad_0d = pinch if not has_2d_ov else pinch.difference(ov2d.buffer(1e-5))
                if pinch.length > 1e-5 or not bad_0d.is_empty:
                    target_g = pinch if pinch.length > 1e-5 else bad_0d
                    pad2d = target_g.buffer(0.004, cap_style=3, join_style=2)
                    healed = unary_union([P_bot[k], pad2d])
                    P_bot[k] = healed
                    P_top[k] = healed
                    slab_extrude_polys[k] = _poly_to_list(healed)
                    changed_pinch = True
            if not changed_pinch:
                break

        plane_vertices = [set() for _ in range(M + 1)]
        caps_up = [[] for _ in range(M + 1)]
        caps_dn = [[] for _ in range(M + 1)]

        for k in range(M + 1):
            p_below = P_top[k - 1] if k > 0 else Polygon()
            p_above = P_bot[k] if k < M else Polygon()

            for g in _poly_to_list(p_below) + _poly_to_list(p_above):
                for c in g.exterior.coords[:-1]:
                    plane_vertices[k].add((round(c[0], 9), round(c[1], 9)))
                for r in g.interiors:
                    for c in r.coords[:-1]:
                        plane_vertices[k].add((round(c[0], 9), round(c[1], 9)))

            diff_up = p_below.difference(p_above)
            diff_dn = p_above.difference(p_below)
            caps_up[k] = _poly_to_list(diff_up)
            caps_dn[k] = _poly_to_list(diff_dn)

            for g in caps_up[k] + caps_dn[k]:
                for c in g.exterior.coords[:-1]:
                    plane_vertices[k].add((round(c[0], 9), round(c[1], 9)))
                for r in g.interiors:
                    for c in r.coords[:-1]:
                        plane_vertices[k].add((round(c[0], 9), round(c[1], 9)))

        verts: List[List[float]] = []
        faces: List[List[int]] = []

        def emit_tri(p0, p1, p2):
            b = len(verts)
            verts.extend([p0, p1, p2])
            faces.append([b, b + 1, b + 2])

        # 1. Horizontal Caps
        for k in range(M + 1):
            z = z_levels[k]
            pv_list = list(plane_vertices[k])
            for flip, cap_list in [(False, caps_up[k]), (True, caps_dn[k])]:
                for g in cap_list:
                    g_or = shapely.geometry.polygon.orient(g, sign=1.0)
                    ext = _split_ring_at_points(g_or.exterior.coords, pv_list)
                    if len(ext) < 3:
                        continue
                    holes = [h for h in (_split_ring_at_points(r.coords, pv_list) for r in g_or.interiors) if len(h) >= 3]
                    refined = Polygon(ext, holes=holes)
                    if not refined.is_valid:
                        refined = refined.buffer(0)
                    for tg in triangulate_polygon_2d_safe(refined):
                        cs = list(tg.exterior.coords)[:-1]
                        if len(cs) != 3:
                            continue
                        (ax, ay), (bx, by), (cx, cy) = cs
                        cr = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
                        if abs(cr) <= 1e-12:
                            continue
                        if cr < 0:
                            (bx, by), (cx, cy) = (cx, cy), (bx, by)
                        if flip:
                            emit_tri([ax, ay, z], [cx, cy, z], [bx, by, z])
                        else:
                            emit_tri([ax, ay, z], [bx, by, z], [cx, cy, z])

        def stitch_segment(p0_bot, p1_bot, p0_top, p1_top, za, zb, pv_bot, pv_top):
            def sub_pts(p0, p1, cands):
                dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                L2 = dx * dx + dy * dy
                out = [(0.0, p0), (1.0, p1)]
                if L2 > 1e-14 and cands:
                    arr = np.array(cands, dtype=np.float64)
                    t = ((arr[:, 0] - p0[0]) * dx + (arr[:, 1] - p0[1]) * dy) / L2
                    seg_L = math.sqrt(L2)
                    eps_t = 1.5e-5 / seg_L
                    m = (t > eps_t) & (t < 1.0 - eps_t)
                    if np.any(m):
                        cm, tm = arr[m], t[m]
                        dist = np.hypot(cm[:, 0] - (p0[0] + tm * dx), cm[:, 1] - (p0[1] + tm * dy))
                        for h in np.where(dist <= 1.5e-5)[0]:
                            out.append((float(tm[h]), (float(cm[h, 0]), float(cm[h, 1]))))
                out.sort(key=lambda x: x[0])
                dedup = [out[0]]
                for tv, xyv in out[1:]:
                    if math.hypot(xyv[0] - dedup[-1][1][0], xyv[1] - dedup[-1][1][1]) > 1.5e-5:
                        dedup.append((tv, xyv))
                return dedup

            sb = sub_pts(p0_bot, p1_bot, pv_bot)
            st = sub_pts(p0_top, p1_top, pv_top)
            ib, it_i = 0, 0
            while ib < len(sb) - 1 or it_i < len(st) - 1:
                if ib == len(sb) - 1:
                    emit_tri([sb[ib][1][0], sb[ib][1][1], za], [st[it_i + 1][1][0], st[it_i + 1][1][1], zb], [st[it_i][1][0], st[it_i][1][1], zb])
                    it_i += 1
                elif it_i == len(st) - 1:
                    emit_tri([sb[ib][1][0], sb[ib][1][1], za], [sb[ib + 1][1][0], sb[ib + 1][1][1], za], [st[it_i][1][0], st[it_i][1][1], zb])
                    ib += 1
                elif sb[ib + 1][0] <= st[it_i + 1][0]:
                    emit_tri([sb[ib][1][0], sb[ib][1][1], za], [sb[ib + 1][1][0], sb[ib + 1][1][1], za], [st[it_i][1][0], st[it_i][1][1], zb])
                    ib += 1
                else:
                    emit_tri([sb[ib][1][0], sb[ib][1][1], za], [st[it_i + 1][1][0], st[it_i + 1][1][1], zb], [st[it_i][1][0], st[it_i][1][1], zb])
                    it_i += 1

        # 2. Vertical & Frustum Side Walls
        for k in range(M):
            za, zb = z_levels[k], z_levels[k + 1]
            pv_bot = list(plane_vertices[k])
            pv_top = list(plane_vertices[k + 1])

            for g in slab_extrude_polys[k]:
                g_ccw = shapely.geometry.polygon.orient(g, sign=1.0)
                for r_coords in [g_ccw.exterior.coords] + [r.coords for r in g_ccw.interiors]:
                    base_pts = list(r_coords)[:-1]
                    nb = len(base_pts)
                    for idx_seg in range(nb):
                        p0 = base_pts[idx_seg]
                        p1 = base_pts[(idx_seg + 1) % nb]
                        stitch_segment(p0, p1, p0, p1, za, zb, pv_bot, pv_top)

            for pb, pt in slab_frustums[k]:
                cb = list(shapely.geometry.polygon.orient(pb, sign=1.0).exterior.coords)[:-1]
                ct = list(shapely.geometry.polygon.orient(pt, sign=1.0).exterior.coords)[:-1]
                ns = min(len(cb), len(ct))
                for s in range(ns):
                    sn = (s + 1) % ns
                    stitch_segment(cb[s], cb[sn], ct[s], ct[sn], za, zb, pv_bot, pv_top)

        return _weld_and_orient_mesh(np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int32), tol=2.0e-5)


def count_self_intersections(vertices: np.ndarray, faces: np.ndarray) -> int:
    """
    Exact 3D Triangle-Triangle & Multi-Shell Volumetric Overlap Checker (`P1-08`):
    1. Plane-straddle + 1D intersection-line interval clipping across all non-edge-adjacent triangle pairs
       (catches edge-edge and triangulation-diagonal intersections missed by strict `u + v < 1 - eps`,
        while keeping flush face/edge/corner external contact `0`).
    2. Adaptive 6x6x6 interior overlap-box grid + multi-point inward surface probes for multi-shell meshes
       (catches partial corner-column overlaps like `A=[0,1]^3, B=A+(15/16,-15/16,0)`, coplanar overlaps,
        and strictly nested solids).
    """
    n_f = len(faces)
    if n_f < 2:
        return 0
    tris = vertices[faces]  # (F, 3, 3)
    t_min = tris.min(axis=1) - 1e-6
    t_max = tris.max(axis=1) + 1e-6

    pair_i_chunks = []
    pair_j_chunks = []
    for i in range(n_f - 1):
        b_min = t_min[i]
        b_max = t_max[i]
        ov = (
            (t_min[i + 1:, 0] <= b_max[0]) & (t_max[i + 1:, 0] >= b_min[0])
            & (t_min[i + 1:, 1] <= b_max[1]) & (t_max[i + 1:, 1] >= b_min[1])
            & (t_min[i + 1:, 2] <= b_max[2]) & (t_max[i + 1:, 2] >= b_min[2])
        )
        if np.any(ov):
            js = np.where(ov)[0] + (i + 1)
            fi = faces[i]
            fjs = faces[js]
            shared = (
                ((fjs[:, 0] == fi[0]) | (fjs[:, 1] == fi[0]) | (fjs[:, 2] == fi[0])).astype(np.int8)
                + ((fjs[:, 0] == fi[1]) | (fjs[:, 1] == fi[1]) | (fjs[:, 2] == fi[1])).astype(np.int8)
                + ((fjs[:, 0] == fi[2]) | (fjs[:, 1] == fi[2]) | (fjs[:, 2] == fi[2])).astype(np.int8)
            )
            keep = js[shared < 2]
            if len(keep) > 0:
                pair_i_chunks.append(np.full(len(keep), i, dtype=np.int32))
                pair_j_chunks.append(keep.astype(np.int32))

    pierce_count = 0
    if pair_i_chunks:
        pi = np.concatenate(pair_i_chunks)
        pj = np.concatenate(pair_j_chunks)
        hits, _ = detect_transverse_triangle_intersections(tris[pi], tris[pj])
        pierce_count = int(np.sum(hits))

    if n_f < 8:
        return pierce_count

    vol_hits = _count_multishell_volumetric_overlaps(tris, faces)
    return pierce_count + vol_hits


def _count_multishell_volumetric_overlaps(tris: np.ndarray, faces: np.ndarray) -> int:
    n_f = len(faces)
    he_v0 = faces.ravel()
    he_v1 = faces[:, [1, 2, 0]].ravel()
    undir = np.sort(np.column_stack([he_v0, he_v1]), axis=1)
    _, first_pos, inv_e = np.unique(undir, axis=0, return_index=True, return_inverse=True)
    he_idx = np.arange(3 * n_f, dtype=np.int32)
    he_rep = first_pos[inv_e].astype(np.int32)
    dm = he_idx != he_rep
    f_par = np.arange(n_f, dtype=np.int32)

    def _ff(x: int) -> int:
        while f_par[x] != x:
            f_par[x] = f_par[f_par[x]]
            x = int(f_par[x])
        return x

    for fa, fb in zip((he_idx[dm] // 3).tolist(), (he_rep[dm] // 3).tolist()):
        ra, rb = _ff(fa), _ff(fb)
        if ra != rb:
            f_par[rb] = ra
    roots = np.array([_ff(i) for i in range(n_f)], dtype=np.int32)
    u_roots = np.unique(roots)
    if len(u_roots) <= 1:
        return 0

    shells = []
    for r in u_roots:
        st = tris[roots == r]
        smin = st.reshape(-1, 3).min(axis=0)
        smax = st.reshape(-1, 3).max(axis=0)
        pts_in = _build_inward_surface_probes(st)
        shells.append((smin, smax, st, pts_in))

    vol_hits = 0
    for i in range(len(shells)):
        min_i, max_i, st_i, pts_i = shells[i]
        for j in range(i + 1, len(shells)):
            min_j, max_j, st_j, pts_j = shells[j]
            ov_min = np.maximum(min_i, min_j)
            ov_max = np.minimum(max_i, max_j)
            if np.all(ov_max - ov_min > 2.0e-4):
                grid_pts = _adaptive_overlap_grid_probes(ov_min, ov_max, n_grid=6)
                if len(grid_pts) > 0:
                    in_both = points_inside_closed_shell_zray(grid_pts, st_i) & points_inside_closed_shell_zray(grid_pts, st_j)
                    vol_hits += int(np.sum(in_both))

                pi_box = pts_i[np.all((pts_i >= ov_min - 1e-4) & (pts_i <= ov_max + 1e-4), axis=1)]
                pj_box = pts_j[np.all((pts_j >= ov_min - 1e-4) & (pts_j <= ov_max + 1e-4), axis=1)]
                if len(pi_box) > 192:
                    pi_box = pi_box[np.linspace(0, len(pi_box) - 1, 192).astype(int)]
                if len(pj_box) > 192:
                    pj_box = pj_box[np.linspace(0, len(pj_box) - 1, 192).astype(int)]
                vol_hits += int(np.sum(points_inside_closed_shell_zray(pi_box, st_j)))
                vol_hits += int(np.sum(points_inside_closed_shell_zray(pj_box, st_i)))
    return vol_hits
