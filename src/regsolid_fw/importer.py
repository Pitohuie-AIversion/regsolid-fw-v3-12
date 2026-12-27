"""
Multi-Archetype Automated Dirty-STL Importer (`read_stl` + `import_dirty_mesh_to_spec`) (`P1-06`, `P2-07`).

Upgrades in v3.12.0:
1. Explicit `input_unit` in `{"auto", "m", "cm", "mm"}` + multi-feature unit heuristic in `"auto"` mode
   (preventing `50 m` meter-scale flowlines/corridors from being misclassified as `50 mm` micro-parts!) (`P2-07`).
2. Full 9-archetype automatic classification & optimization (`DVXT`, `HXT`, `WELLHEAD`, `MANIFOLD`, `UTA`,
   `PLEM`, `SPOOL_JUMPER`, `FLOWLINE_SPOOL`, `SEABED_CABLE_CORRIDOR`) (`P2-07`).
3. Outputs `unit_confidence`, `classification_confidence`, `ambiguous_warning`, and supports `horiz_cyl`
   primitives in fast 2D orthographic projection (`P1-06`, `P2-07`).
"""
import math
import re
import struct
from pathlib import Path
from typing import Tuple, Dict, Any
import numpy as np
from scipy import ndimage
from scipy.optimize import minimize

from .schema import AssetControlSpec
from .units import resolve_length_scale
from .presets import (
    VerticalXmasTreeAsset,
    HorizontalXmasTreeAsset,
    SubseaWellheadAsset,
    SubseaManifoldAsset,
    TerminationAssemblyAsset,
    PipelineEndManifoldAsset,
    RigidSpoolJumperAsset,
    SeabedFlowlineSpoolAsset,
    SeabedCableCorridorAsset,
)
from .registry import create_asset
from .raster2d import rasterize_triangles_2d

_VERTEX_RE = re.compile(
    r"vertex\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+"
    r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+"
    r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
)


def read_stl(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Reads either Binary STL or ASCII STL transparently and welds vertices."""
    data = Path(path).read_bytes()
    is_ascii = False
    if len(data) >= 84:
        n_tris = struct.unpack("<I", data[80:84])[0]
        expected_len = 84 + 50 * n_tris
        if expected_len != len(data):
            head = data[:2048].lstrip(b"\xef\xbb\xbf \t\r\n")
            if head.startswith(b"solid") or (b"facet" in head and b"vertex" in head):
                is_ascii = True
    else:
        is_ascii = True

    if is_ascii:
        text = data.decode("utf-8", errors="ignore")
        floats = [float(coord) for tri_match in _VERTEX_RE.findall(text) for coord in tri_match]
        if len(floats) == 0 or len(floats) % 9 != 0:
            raise ValueError(f"ASCII STL file '{path}' contains zero or malformed triangles")
        raw_v = np.array(floats, dtype=np.float64).reshape(-1, 3)
    else:
        n_tris = struct.unpack("<I", data[80:84])[0]
        max_avail = (len(data) - 84) // 50
        n_read = min(n_tris, max_avail)
        if n_read <= 0:
            raise ValueError(f"Binary STL file '{path}' contains zero triangles")
        dt = np.dtype([("n", "<3f4"), ("v", "<9f4"), ("attr", "<u2")])
        recs = np.frombuffer(data, dtype=dt, offset=84, count=n_read)
        raw_v = recs["v"].reshape(-1, 3).astype(np.float64)

    q = np.round(raw_v / 1e-5).astype(np.int64)
    _, uidx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    verts = raw_v[uidx]
    faces = inv.reshape(-1, 3).astype(np.int32)
    return verts, faces


read_binary_stl = read_stl


def _infer_stl_length_unit(raw_spans: np.ndarray, input_unit: str = "auto") -> Tuple[str, float, float, str]:
    """
    Infers STL coordinate unit `(unit_str, scale_to_m, confidence, warning_msg)` (`P2-07`):
    - Honors explicit `"m"`, `"cm"`, or `"mm"` directly (`confidence = 1.0`).
    - In `"auto"` mode, uses all 3 sorted principal spans `(s_min, s_mid, s_max)` so slender
      `50 m x 1.6 m x 0.8 m` meter-scale pipelines/berms (`s_min = 0.8, s_mid = 1.6`) are NEVER
      mistaken for `50 mm` micro-parts!
    """
    u_req = str(input_unit or "auto").strip().lower()
    if u_req != "auto":
        sc = resolve_length_scale(u_req)
        return u_req, sc, 1.0, ""

    s_min, s_mid, s_max = sorted(float(x) for x in raw_spans)
    # Typical subsea equipment in meters has s_min in [0.25, 8.0], s_mid in [0.5, 12.0], s_max in [1.0, 120.0]
    if s_max >= 550.0 and s_min >= 120.0:
        return "mm", 1.0e-3, 0.96, ""
    if 65.0 <= s_max < 550.0 and s_min >= 35.0:
        return "cm", 1.0e-2, 0.82, "Auto-detected 'cm' from intermediate span range; pass --input-unit explicitly if ambiguous."
    if s_max > 45.0 and s_min < 8.0:
        # Elongated meter-scale structure (e.g., 50 m flowline spool or cable corridor)!
        return "m", 1.0, 0.91, ""
    if s_max > 120.0 and s_mid > 45.0:
        return "mm", 1.0e-3, 0.85, "Auto-detected 'mm'; pass input_unit explicitly for non-standard scales."
    if s_max < 0.25:
        return "m", 1.0, 0.55, "Mesh span < 0.25 in raw units; verify input_unit ('m' assumed)."
    return "m", 1.0, 0.95, ""


def _voxelize_solid_robust(vertices: np.ndarray, faces: np.ndarray, pitch: float = 0.035) -> Tuple[np.ndarray, np.ndarray]:
    mins = vertices.min(axis=0) - 2.0 * pitch
    maxs = vertices.max(axis=0) + 2.0 * pitch
    dims = np.ceil((maxs - mins) / pitch).astype(int) + 1
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
    xs = mins[0] + (np.arange(nx) + 0.5) * pitch
    ys = mins[1] + (np.arange(ny) + 0.5) * pitch
    winding = np.zeros((nx, ny, nz + 1), dtype=np.int16)
    surface_vox = np.zeros((nx, ny, nz), dtype=bool)

    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    nz_c = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]

    ix0_a = np.clip(np.floor((np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0]) - mins[0]) / pitch - 0.5).astype(int), 0, nx - 1)
    ix1_a = np.clip(np.ceil((np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0]) - mins[0]) / pitch - 0.5).astype(int), 0, nx - 1)
    iy0_a = np.clip(np.floor((np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1]) - mins[1]) / pitch - 0.5).astype(int), 0, ny - 1)
    iy1_a = np.clip(np.ceil((np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1]) - mins[1]) / pitch - 0.5).astype(int), 0, ny - 1)

    for idx in range(len(v0)):
        area2 = nz_c[idx]
        if abs(area2) <= 1e-10:
            continue
        ix0, ix1, iy0, iy1 = ix0_a[idx], ix1_a[idx], iy0_a[idx], iy1_a[idx]
        if ix1 < ix0 or iy1 < iy0:
            continue
        ax, ay, az = v0[idx]
        bx, by, bz = v1[idx]
        cx, cy, cz = v2[idx]
        px = xs[ix0:ix1 + 1][:, None] + 1.37e-7
        py = ys[iy0:iy1 + 1][None, :] + 2.19e-7
        w0 = (bx - px) * (cy - py) - (by - py) * (cx - px)
        w1 = (cx - px) * (ay - py) - (cy - py) * (ax - px)
        w2 = (ax - px) * (by - py) - (ay - py) * (bx - px)
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0) if area2 > 0 else (w0 <= 0) & (w1 <= 0) & (w2 <= 0)
        if not np.any(inside):
            continue
        li, lj = np.where(inside)
        z_hit = (w0[inside] * az + w1[inside] * bz + w2[inside] * cz) / area2
        iz = np.clip(np.round((z_hit - mins[2]) / pitch).astype(int), 0, nz)
        iz_s = np.clip(iz, 0, nz - 1)
        surface_vox[ix0 + li, iy0 + lj, iz_s] = True
        np.add.at(winding, (ix0 + li, iy0 + lj, iz), -1 if area2 > 0 else 1)

    cum = np.cumsum(winding[:, :, :-1], axis=2)
    solid = np.abs(cum) > 0
    if int(np.sum(solid)) < 80:
        solid = surface_vox
    return solid, mins


def _ir_to_2d_projected_tris(ir, axis: str) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 2D orthographic projection of analytic CSG primitives (`box`, `horiz_cyl`, `lathe`)."""
    verts_2d = []
    faces_2d = []

    def add_quad(u0a: float, u1a: float, za: float, u0b: float, u1b: float, zb: float) -> None:
        b = len(verts_2d)
        verts_2d.extend([[u0a, za], [u1a, za], [u1b, zb], [u0b, zb]])
        faces_2d.extend([[b, b + 1, b + 2], [b, b + 2, b + 3]])

    for p in ir.primitives:
        prm = p.params
        if p.kind == "box":
            yaw = math.radians(float(prm.get("yaw_deg", 0.0)))
            ca, sa = abs(math.cos(yaw)), abs(math.sin(yaw))
            if axis == "x":
                hu = 0.5 * prm["sx"] * sa + 0.5 * prm["sy"] * ca
                cu = prm["cy"]
            else:
                hu = 0.5 * prm["sx"] * ca + 0.5 * prm["sy"] * sa
                cu = prm["cx"]
            z0, z1 = prm["cz"] - 0.5 * prm["sz"], prm["cz"] + 0.5 * prm["sz"]
            add_quad(cu - hu, cu + hu, z0, cu - hu, cu + hu, z1)
        elif p.kind == "horiz_cyl":
            yaw = math.radians(float(prm.get("yaw_deg", 0.0)))
            ca, sa = abs(math.cos(yaw)), abs(math.sin(yaw))
            L, R = float(prm["length_m"]), float(prm["radius_m"])
            if axis == "x":
                hu = 0.5 * L * sa + R * ca
                cu = prm["cy"]
            else:
                hu = 0.5 * L * ca + R * sa
                cu = prm["cx"]
            z0, z1 = prm["cz"] - R, prm["cz"] + R
            add_quad(cu - hu, cu + hu, z0, cu - hu, cu + hu, z1)
        elif p.kind == "lathe":
            cu = prm["cy"] if axis == "x" else prm["cx"]
            prof = prm["profile_zr"]
            for (za, ra), (zb, rb) in zip(prof[:-1], prof[1:]):
                if zb - za > 1e-5:
                    add_quad(cu - ra, cu + ra, za, cu - rb, cu + rb, zb)
    return np.array(verts_2d, dtype=np.float64), np.array(faces_2d, dtype=np.int32)


def _fast_silhouette_iou(v_a, f_a, v_b, f_b, axis: str, res: int = 200) -> Tuple[float, float]:
    u_i, v_i = (1, 2) if axis == "x" else (0, 2)
    u_min = min(float(v_a[:, u_i].min()), float(v_b[:, u_i].min())) - 0.1
    u_max = max(float(v_a[:, u_i].max()), float(v_b[:, u_i].max())) + 0.1
    v_min = min(float(v_a[:, v_i].min()), float(v_b[:, v_i].min())) - 0.05
    v_max = max(float(v_a[:, v_i].max()), float(v_b[:, v_i].max())) + 0.1
    bounds = (u_min, u_max, v_min, v_max)
    ma, _ = rasterize_triangles_2d(v_a[:, [u_i, v_i]], f_a, bounds, res=res)
    mb, _ = rasterize_triangles_2d(v_b[:, [u_i, v_i]], f_b, bounds, res=res)
    inter = int(np.sum(ma & mb))
    uni = max(1, int(np.sum(ma | mb)))
    na, nb = max(1, int(np.sum(ma))), int(np.sum(mb))
    return inter / uni, abs(nb - na) / na * 100.0


def _classify_equipment_family(pts: np.ndarray, v_shifted: np.ndarray) -> Tuple[str, float]:
    """Classifies input mesh across ALL 9 registered subsea equipment archetypes (`P2-07`)."""
    z_max = max(0.35, float(v_shifted[:, 2].max()))
    tot_wx = float(np.percentile(v_shifted[:, 0], 99.5) - np.percentile(v_shifted[:, 0], 0.5))
    tot_wy = float(np.percentile(v_shifted[:, 1], 99.5) - np.percentile(v_shifted[:, 1], 0.5))

    # 1. Long low-profile seabed structures: SEABED_CABLE_CORRIDOR vs FLOWLINE_SPOOL
    if tot_wx >= 5.0 and z_max <= 1.35 and tot_wx >= 3.2 * max(0.3, tot_wy):
        # FLOWLINE_SPOOL sits on discrete sleepers (open seabed gap between sleepers!), whereas CABLE_CORRIDOR is continuous
        low_ground = v_shifted[v_shifted[:, 2] <= 0.10]
        if len(low_ground) >= 6:
            xs_bins = np.histogram(low_ground[:, 0], bins=12)[0]
            empty_frac = float(np.mean(xs_bins == 0))
            if empty_frac >= 0.30 or tot_wy <= 1.25:
                return "FLOWLINE_SPOOL", 0.89
        return "SEABED_CABLE_CORRIDOR", 0.92

    # 2. Overhead U-arch bridge: SPOOL_JUMPER
    mid_span = v_shifted[np.abs(v_shifted[:, 0]) < 0.25 * tot_wx]
    if tot_wx >= 5.2 and z_max >= 1.6 and len(mid_span) >= 4:
        if float(np.percentile(mid_span[:, 2], 5.0)) > 0.45 * z_max:
            return "SPOOL_JUMPER", 0.95

    low = v_shifted[v_shifted[:, 2] <= min(0.24, 0.14 * z_max)]
    if len(low) >= 8:
        low_wx = float(np.percentile(low[:, 0], 99.0) - np.percentile(low[:, 0], 1.0))
        low_wy = float(np.percentile(low[:, 1], 99.0) - np.percentile(low[:, 1], 1.0))
    else:
        low_wx, low_wy = tot_wx, tot_wy

    # 3. Conductor-mounted structures without wide base mudmat: DVXT vs WELLHEAD
    if low_wx < 0.52 * tot_wx:
        if z_max >= 2.35:
            return "DVXT", 0.94
        if abs(tot_wx - tot_wy) <= 0.35 and z_max <= 2.25:
            return "WELLHEAD", 0.90

    # 4. Mudmat-mounted equipment: HXT vs MANIFOLD vs PLEM vs UTA
    top = v_shifted[v_shifted[:, 2] >= 0.90 * z_max]
    if len(top) >= 6:
        top_wx = float(np.percentile(top[:, 0], 98.0) - np.percentile(top[:, 0], 2.0))
        top_wy = float(np.percentile(top[:, 1], 98.0) - np.percentile(top[:, 1], 2.0))
        if top_wx < 0.42 * tot_wx and top_wy < 0.42 * tot_wy and abs(tot_wx - tot_wy) <= 0.65:
            return "HXT", 0.88

    if tot_wx >= 4.35 or tot_wy >= 2.85:
        return "MANIFOLD", 0.91

    # Distinguish PLEM (roofed frame + central top actuator + ~2.45 m width) from open-top UTA (~2.20 m width, no roof)
    if 3.2 <= tot_wx <= 4.3 and tot_wy >= 2.35:
        high_band = pts[pts[:, 2] >= 0.78 * z_max]
        if len(high_band) >= 6:
            hx_mid = float(np.mean(np.abs(high_band[:, 0]) < 0.18 * tot_wx))
            if hx_mid > 0.32:
                return "PLEM", 0.84
    return "UTA", 0.86


def import_dirty_mesh_to_spec(
    v_input: np.ndarray,
    f_raw: np.ndarray,
    asset_id: str = None,
    asset_kind: str = "auto",
    input_unit: str = "auto",
) -> Dict[str, Any]:
    raw_spans = v_input.max(axis=0) - v_input.min(axis=0)
    detected_unit, s_to_m, unit_conf, unit_warn = _infer_stl_length_unit(raw_spans, input_unit=input_unit)
    v_metric = v_input.astype(np.float64) * s_to_m

    z_min_orig = float(v_metric[:, 2].min())
    v_shifted = v_metric.copy()
    v_shifted[:, 2] -= z_min_orig
    z_span = max(0.5, float(v_shifted[:, 2].max()))
    low_pts = v_shifted[v_shifted[:, 2] <= 0.16 * z_span]
    if len(low_pts) >= 4:
        cx_orig = 0.5 * float(low_pts[:, 0].min() + low_pts[:, 0].max())
        cy_orig = 0.5 * float(low_pts[:, 1].min() + low_pts[:, 1].max())
    else:
        cx_orig = 0.5 * float(v_shifted[:, 0].min() + v_shifted[:, 0].max())
        cy_orig = 0.5 * float(v_shifted[:, 1].min() + v_shifted[:, 1].max())
    v_shifted[:, 0] -= cx_orig
    v_shifted[:, 1] -= cy_orig

    tot_wx0 = float(np.percentile(v_shifted[:, 0], 99.5) - np.percentile(v_shifted[:, 0], 0.5))
    tot_wy0 = float(np.percentile(v_shifted[:, 1], 99.5) - np.percentile(v_shifted[:, 1], 0.5))
    wg_band0 = v_shifted[(v_shifted[:, 2] > 0.24 * z_span) & (v_shifted[:, 2] <= 0.49 * z_span)]
    if len(wg_band0) >= 8:
        wg_wx0 = float(np.percentile(wg_band0[:, 0], 99.2) - np.percentile(wg_band0[:, 0], 0.8))
        wg_wy0 = float(np.percentile(wg_band0[:, 1], 99.2) - np.percentile(wg_band0[:, 1], 0.8))
    else:
        wg_wx0, wg_wy0 = tot_wx0, tot_wy0
    low_b0 = v_shifted[v_shifted[:, 2] <= min(0.24, 0.14 * z_span)]
    low_min_w = min(
        float(np.percentile(low_b0[:, 0], 99.0) - np.percentile(low_b0[:, 0], 1.0)),
        float(np.percentile(low_b0[:, 1], 99.0) - np.percentile(low_b0[:, 1], 1.0)),
    ) if len(low_b0) >= 8 else min(tot_wx0, tot_wy0)
    is_elev_tree = (low_min_w < 0.52 * max(tot_wx0, tot_wy0) and z_span >= 2.35)

    detected_vendor_yaw_deg = 0.0
    if (is_elev_tree and wg_wy0 > 1.12 * wg_wx0) or ((not is_elev_tree) and tot_wy0 > 1.08 * tot_wx0):
        detected_vendor_yaw_deg = 90.0
        v_rot = v_shifted.copy()
        v_rot[:, 0] = v_shifted[:, 1]
        v_rot[:, 1] = -v_shifted[:, 0]
        v_shifted = v_rot

    pitch = max(0.032, float(np.max(v_shifted.max(axis=0) - v_shifted.min(axis=0))) / 260.0)
    solid, mins = _voxelize_solid_robust(v_shifted, f_raw, pitch=pitch)
    opened = ndimage.binary_opening(solid, structure=ndimage.generate_binary_structure(3, 1))
    if np.sum(opened) < 100:
        opened = solid
    pts = mins + (np.argwhere(opened) + 0.5) * pitch
    if len(pts) < 8:
        pts = v_shifted

    if asset_kind.lower() == "auto":
        kind_pre, cls_conf = _classify_equipment_family(pts, v_shifted)
    else:
        kind_pre, cls_conf = asset_kind.upper(), 1.0

    flip_180 = False
    if kind_pre == "UTA":
        neg_pts = pts[pts[:, 0] < -0.08 * max(1.0, tot_wx0)]
        pos_pts = pts[pts[:, 0] > 0.08 * max(1.0, tot_wx0)]
        if len(neg_pts) >= 5 and len(pos_pts) >= 5:
            if float(np.percentile(pos_pts[:, 2], 98.0)) > float(np.percentile(neg_pts[:, 2], 98.0)) + 0.12:
                flip_180 = True
    elif kind_pre == "MANIFOLD":
        ny_pts = pts[pts[:, 1] < -0.10]
        py_pts = pts[pts[:, 1] > 0.10]
        if len(ny_pts) >= 5 and len(py_pts) >= 5:
            if float(np.percentile(ny_pts[:, 2], 97.0)) > float(np.percentile(py_pts[:, 2], 97.0)) + 0.10:
                flip_180 = True
    elif kind_pre == "DVXT":
        wg_p = pts[(pts[:, 2] > 0.22 * z_span) & (pts[:, 2] <= 0.49 * z_span)]
        neg_w = wg_p[wg_p[:, 0] < -0.78]
        pos_w = wg_p[wg_p[:, 0] > 0.78]
        if len(neg_w) >= 5 and len(pos_w) >= 5:
            if float(np.percentile(pos_w[:, 2], 98.0)) > float(np.percentile(neg_w[:, 2], 98.0)) + 0.14:
                flip_180 = True
        elif len(pos_w) >= 5 and len(neg_w) < 5:
            up_v = v_shifted[(v_shifted[:, 2] > 0.55 * z_span) & (v_shifted[:, 2] < 0.88 * z_span)]
            rov_pos = (
                len(up_v) >= 4
                and float(up_v[:, 0].max()) > float(-up_v[:, 0].min()) + 0.05
            )
            wg_v_pos = v_shifted[(v_shifted[:, 2] > 0.20 * z_span) & (v_shifted[:, 2] <= 0.50 * z_span) & (v_shifted[:, 0] > 0.78)]
            wing_zh = float(wg_v_pos[:, 2].max() - wg_v_pos[:, 2].min()) if len(wg_v_pos) >= 4 else 0.0
            if rov_pos or wing_zh > 0.70:
                flip_180 = True

    if flip_180:
        detected_vendor_yaw_deg = (detected_vendor_yaw_deg + 180.0) % 360.0
        v_shifted[:, 0] = -v_shifted[:, 0]
        v_shifted[:, 1] = -v_shifted[:, 1]
        pts[:, 0] = -pts[:, 0]
        pts[:, 1] = -pts[:, 1]

    if asset_kind.lower() == "auto":
        kind, cls_conf = _classify_equipment_family(pts, v_shifted)
    else:
        kind, cls_conf = asset_kind.upper(), 1.0

    aid = asset_id or f"IMPORTED_{kind}_01"
    z_max = max(0.5, float(v_shifted[:, 2].max()))

    def _stamp_meta(sp: AssetControlSpec) -> AssetControlSpec:
        sp.custom_params["detected_vendor_origin_offset_xyz_m"] = [
            round(cx_orig, 4), round(cy_orig, 4), round(z_min_orig, 4)
        ]
        sp.custom_params["detected_input_unit"] = detected_unit
        sp.custom_params["detected_vendor_yaw_deg"] = detected_vendor_yaw_deg
        return sp

    if kind == "DVXT":
        up = pts[(pts[:, 2] > 0.53 * z_max) & (pts[:, 2] < 0.88 * z_max)]
        if len(up) < 8:
            up = pts
        w0 = float(np.percentile(up[:, 0], 98.5) - np.percentile(up[:, 0], 1.5))
        d0 = float(np.percentile(up[:, 1], 99.0) - np.percentile(up[:, 1], 1.0))
        zb0 = float(np.percentile(up[:, 2], 1.5))
        zt0 = float(np.percentile(up[:, 2], 98.5))

        wg = pts[(pts[:, 2] > 0.24 * z_max) & (pts[:, 2] <= 0.49 * z_max)]
        if len(wg) < 8:
            wg = pts
        ext_neg_x = float(-np.percentile(wg[:, 0], 0.8))
        ext_pos_x = float(np.percentile(wg[:, 0], 99.2))
        has_left_wing = ext_neg_x > 0.62
        has_right_wing = ext_pos_x > 0.62
        if not has_left_wing and not has_right_wing:
            wing0 = 1.15
        elif has_left_wing and not has_right_wing:
            wing0 = ext_neg_x - 0.19
        elif has_right_wing and not has_left_wing:
            wing0 = ext_pos_x - 0.19
        else:
            wing0 = max(ext_neg_x, ext_pos_x) - 0.19

        def vec_to_spec(vec: np.ndarray) -> AssetControlSpec:
            sp = VerticalXmasTreeAsset.default_spec(aid)
            sp.envelope.span_x = round(float(np.clip(vec[0], 1.60, 2.85)), 4)
            sp.envelope.span_y = round(float(np.clip(vec[1], 1.35, 2.40)), 4)
            sp.envelope.frame_elevation_z = round(float(np.clip(zb0, 1.75, 1.95)), 4)
            sp.envelope.frame_height_z = round(float(np.clip(zt0 - zb0, 1.12, 1.35)), 4)
            sp.core.mandrel_protrusion_z = round(
                max(0.18, z_max - (sp.envelope.frame_elevation_z + sp.envelope.frame_height_z)), 4
            )
            sp.core.core_blockage_ratio = round(float(np.clip(vec[3], 0.28, 0.58)), 4)
            w_reach = round(float(np.clip(vec[2], 0.78, 1.55)), 4)
            left_w, right_w = sp.wings[0], sp.wings[1]
            left_w.reach_m = w_reach
            right_w.reach_m = round(0.96 * w_reach, 4)
            if has_left_wing and not has_right_wing:
                sp.wings = [left_w]
            elif has_right_wing and not has_left_wing:
                right_w.reach_m = w_reach
                sp.wings = [right_w]
            elif not has_left_wing and not has_right_wing:
                sp.wings = []
            else:
                sp.wings = [left_w, right_w]
            return _stamp_meta(sp)

        x_init = np.array([w0, d0, wing0, 0.43], dtype=np.float64)
    elif kind == "SPOOL_JUMPER":
        hub_z_est = round(z_min_orig + 0.18, 4) if (0.35 <= z_min_orig <= 2.60) else 1.15
        z_lift = hub_z_est - 0.18
        v_shifted[:, 2] += z_lift
        z_min_orig = round(z_min_orig - z_lift, 4)
        tot_x = float(v_shifted[:, 0].max() - v_shifted[:, 0].min())
        tot_y = float(v_shifted[:, 1].max() - v_shifted[:, 1].min())
        z_top_j = float(v_shifted[:, 2].max())
        pd0 = 0.24
        n_pipes_est = 3 if tot_y > 0.95 else (2 if tot_y > 0.52 else 1)
        span0 = max(4.0, tot_x - 1.5 * pd0)
        deck0 = max(hub_z_est + 0.80, z_top_j - 0.66 * pd0)

        def vec_to_spec(vec: np.ndarray) -> AssetControlSpec:
            s_m = round(float(np.clip(vec[0], 3.50, 32.0)), 4)
            d_z = round(float(np.clip(vec[1], hub_z_est + 0.50, 9.50)), 4)
            p_d = round(float(np.clip(vec[2], 0.12, 0.46)), 4)
            sp = RigidSpoolJumperAsset.default_spec(aid, span_m=s_m)
            sp.envelope.span_y = round(max(0.60, tot_y), 4)
            sp.custom_params["jumper_span_m"] = s_m
            sp.custom_params["hub_anchor_z_m"] = hub_z_est
            sp.custom_params["bridge_elevation_z_m"] = d_z
            sp.custom_params["pipe_diameter_m"] = p_d
            sp.custom_params["pipe_count"] = n_pipes_est
            sp.policy.seabed_patch_size_m = round(s_m + 2.5, 2)
            return _stamp_meta(sp)

        x_init = np.array([span0, deck0, pd0], dtype=np.float64)
    elif kind == "SEABED_CABLE_CORRIDOR":
        tot_x = float(v_shifted[:, 0].max() - v_shifted[:, 0].min())
        tot_y = float(v_shifted[:, 1].max() - v_shifted[:, 1].min())
        z_top_c = float(v_shifted[:, 2].max())

        def vec_to_spec(vec: np.ndarray) -> AssetControlSpec:
            lx = round(float(np.clip(vec[0], 3.00, 65.0)), 4)
            wy = round(float(np.clip(vec[1], 0.80, 4.50)), 4)
            bh = round(float(np.clip(vec[2], 0.25, 1.20)), 4)
            pr = round(float(np.clip(vec[3], 0.10, 0.45)), 4)
            sp = SeabedCableCorridorAsset.default_spec(aid, length_m=lx)
            sp.envelope.span_y = wy
            sp.custom_params["berm_height_m"] = bh
            sp.custom_params["pipe_radius_m"] = pr
            sp.policy.seabed_patch_size_m = round(max(lx, wy) + 2.5, 2)
            return _stamp_meta(sp)

        x_init = np.array([tot_x, tot_y, 0.71 * z_top_c, 0.22], dtype=np.float64)
    elif kind == "FLOWLINE_SPOOL":
        tot_x = float(v_shifted[:, 0].max() - v_shifted[:, 0].min())
        tot_y = float(v_shifted[:, 1].max() - v_shifted[:, 1].min())
        z_top_f = float(v_shifted[:, 2].max())

        def vec_to_spec(vec: np.ndarray) -> AssetControlSpec:
            lx = round(float(np.clip(vec[0], 2.50, 65.0)), 4)
            pd_f = round(float(np.clip(vec[1], 0.12, 0.48)), 4)
            cz_f = round(float(np.clip(vec[2], 0.5 * pd_f + 0.08, 1.40)), 4)
            sp = SeabedFlowlineSpoolAsset.default_spec(aid, length_m=lx)
            sp.envelope.span_y = round(max(0.80, tot_y), 4)
            sp.custom_params["spool_length_m"] = lx
            sp.custom_params["pipe_diameter_m"] = pd_f
            sp.custom_params["centerline_z_m"] = cz_f
            sp.policy.seabed_patch_size_m = round(lx + 3.0, 2)
            return _stamp_meta(sp)

        x_init = np.array([tot_x, 0.26, max(0.30, z_top_f - 0.18)], dtype=np.float64)
    elif kind == "WELLHEAD":
        tot_x = float(v_shifted[:, 0].max() - v_shifted[:, 0].min())
        tot_y = float(v_shifted[:, 1].max() - v_shifted[:, 1].min())

        def vec_to_spec(vec: np.ndarray) -> AssetControlSpec:
            sx = round(float(np.clip(vec[0], 1.25, 2.80)), 4)
            sy = round(float(np.clip(vec[1], 1.25, 2.80)), 4)
            ph = round(float(np.clip(vec[2], 0.70, 2.10)), 4)
            sp = SubseaWellheadAsset.default_spec(aid)
            sp.envelope.span_x = sx
            sp.envelope.span_y = sy
            sp.envelope.frame_height_z = ph
            sp.custom_params["guide_post_height_m"] = ph
            sp.core.flanges[0].cz_m = round(min(sp.core.flanges[0].cz_m, z_max - 0.08), 4)
            sp.policy.seabed_patch_size_m = round(max(sx, sy) + 2.5, 2)
            return _stamp_meta(sp)

        x_init = np.array([tot_x, tot_y, max(0.90, z_max - 0.50)], dtype=np.float64)
    else:
        factory = {
            "HXT": HorizontalXmasTreeAsset.default_spec,
            "MANIFOLD": SubseaManifoldAsset.default_spec,
            "UTA": TerminationAssemblyAsset.default_spec,
            "PLEM": PipelineEndManifoldAsset.default_spec,
        }[kind]
        proto = factory(aid)
        w0 = float(np.percentile(v_shifted[:, 0], 99.5) - np.percentile(v_shifted[:, 0], 0.5)) - 2.0 * proto.mudmat.margin_x
        d0 = float(np.percentile(v_shifted[:, 1], 99.5) - np.percentile(v_shifted[:, 1], 0.5)) - 2.0 * proto.mudmat.margin_y
        if kind == "HXT":
            h0 = max(1.2, z_max - proto.envelope.frame_elevation_z - proto.core.mandrel_protrusion_z)
        else:
            h0 = max(1.2, z_max - proto.envelope.frame_elevation_z)

        def vec_to_spec(vec: np.ndarray) -> AssetControlSpec:
            sp = factory(aid)
            sp.envelope.span_x = round(float(np.clip(vec[0], 1.60, 7.50)), 4)
            sp.envelope.span_y = round(float(np.clip(vec[1], 1.40, 5.20)), 4)
            sp.envelope.frame_height_z = round(float(np.clip(vec[2], 1.10, 3.60)), 4)
            sp.core.core_blockage_ratio = round(float(np.clip(vec[3], 0.28, 0.68)), 4)
            if kind == "HXT":
                sp.core.mandrel_protrusion_z = round(
                    max(0.15, z_max - sp.envelope.frame_elevation_z - sp.envelope.frame_height_z), 4
                )
            elif kind == "PLEM" and sp.core.flanges:
                # Re-align export/tie-in flanges to fitted span_x / span_y
                for fl in sp.core.flanges:
                    if fl.name == "export_east_flange":
                        fl.cx_m = round(0.5 * sp.envelope.span_x - 0.5 * fl.ring_thickness_m, 5)
                    elif fl.name == "export_west_flange":
                        fl.cx_m = round(-0.5 * sp.envelope.span_x + 0.5 * fl.ring_thickness_m, 5)
                    elif fl.name == "tiein_south_flange":
                        fl.cy_m = round(-0.5 * sp.envelope.span_y + 0.5 * fl.ring_thickness_m, 5)
            req_p = max(
                sp.envelope.span_x + 2.0 * sp.mudmat.margin_x,
                sp.envelope.span_y + 2.0 * sp.mudmat.margin_y,
            ) + 1.2
            sp.policy.seabed_patch_size_m = max(sp.policy.seabed_patch_size_m, round(req_p, 2))
            return _stamp_meta(sp)

        x_init = np.array([w0, d0, h0, proto.core.core_blockage_ratio], dtype=np.float64)

    opt_res = 260
    bx_fixed = (
        float(v_shifted[:, 1].min()) - 0.22, float(v_shifted[:, 1].max()) + 0.22,
        -0.06, float(v_shifted[:, 2].max()) + 0.15,
    )
    by_fixed = (
        float(v_shifted[:, 0].min()) - 0.22, float(v_shifted[:, 0].max()) + 0.22,
        -0.06, float(v_shifted[:, 2].max()) + 0.15,
    )
    ma_x_ref, _ = rasterize_triangles_2d(v_shifted[:, [1, 2]], f_raw, bx_fixed, res=opt_res)
    ma_y_ref, _ = rasterize_triangles_2d(v_shifted[:, [0, 2]], f_raw, by_fixed, res=opt_res)
    na_x_ref = max(1, int(np.sum(ma_x_ref)))
    na_y_ref = max(1, int(np.sum(ma_y_ref)))

    def obj(vec: np.ndarray) -> float:
        sp_try = vec_to_spec(vec)
        ir_try = create_asset(sp_try).compile_ir()
        vx_2d, fx_2d = _ir_to_2d_projected_tris(ir_try, "x")
        vy_2d, fy_2d = _ir_to_2d_projected_tris(ir_try, "y")
        mb_x, _ = rasterize_triangles_2d(vx_2d, fx_2d, bx_fixed, res=opt_res)
        mb_y, _ = rasterize_triangles_2d(vy_2d, fy_2d, by_fixed, res=opt_res)
        iou_x = int(np.sum(ma_x_ref & mb_x)) / max(1, int(np.sum(ma_x_ref | mb_x)))
        iou_y = int(np.sum(ma_y_ref & mb_y)) / max(1, int(np.sum(ma_y_ref | mb_y)))
        err_x = abs(int(np.sum(mb_x)) - na_x_ref) / na_x_ref * 100.0
        err_y = abs(int(np.sum(mb_y)) - na_y_ref) / na_y_ref * 100.0
        return 3.0 * (2.0 - iou_x - iou_y) * 100.0 + 1.4 * (err_x + err_y)

    opt = minimize(obj, x_init, method="Powell", options={"maxiter": 20, "ftol": 2e-3, "xtol": 6e-3})
    best_spec = vec_to_spec(opt.x)
    vf, ff, _ = create_asset(best_spec).compile_manifold_mesh()
    iou_x, err_x = _fast_silhouette_iou(v_shifted, f_raw, vf, ff, "x", res=320)
    iou_y, err_y = _fast_silhouette_iou(v_shifted, f_raw, vf, ff, "y", res=320)

    mean_iou = 0.5 * (iou_x + iou_y)
    ambiguous = bool(mean_iou < 0.78 or unit_conf < 0.80)
    warn_out = unit_warn
    if mean_iou < 0.78:
        warn_out = (warn_out + " " if warn_out else "") + f"Low silhouette IoU ({mean_iou:.3f}); inspect fitted archetype '{kind}'."

    return {
        "spec": best_spec,
        "detected_asset_kind": best_spec.asset_kind,
        "detected_input_unit": detected_unit,
        "unit_confidence": round(unit_conf, 3),
        "classification_confidence": round(cls_conf * min(1.0, mean_iou / 0.85), 3),
        "is_ambiguous": ambiguous,
        "warning": warn_out,
        "detected_vendor_yaw_deg": detected_vendor_yaw_deg,
        "origin_offset_xyz_m": [round(cx_orig, 4), round(cy_orig, 4), round(z_min_orig, 4)],
        "detected_wing_count": len(best_spec.wings),
        "x_iou": round(iou_x, 4),
        "x_net_area_err_pct": round(err_x, 3),
        "y_iou": round(iou_y, 4),
        "y_net_area_err_pct": round(err_y, 3),
        "compiled_faces": int(len(ff)),
    }
