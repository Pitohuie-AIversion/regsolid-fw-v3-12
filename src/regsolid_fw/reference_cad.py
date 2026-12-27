"""
Self-Contained High-Detail Subsea Reference CAD Synthesizer & Orthographic
Overlap/Removed/Added Silhouette Auditor (Zero External SDK Path Dependency).
"""
from typing import Dict, Tuple, Any
import math
import numpy as np

from .schema import AssetControlSpec
from .presets import VerticalXmasTreeAsset
from .kernel_manifold import (
    ExactOrthoUnion,
    build_lathe_solid,
    build_swept_tube_solid,
    concat_disjoint_components,
)
from .raster2d import rasterize_triangles_2d


def synthesize_detailed_dvxt_reference(spec: AssetControlSpec = None) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Builds a 52k+ triangle raw detailed DVXT CAD reference assembly matching `spec`
    macro dimensions, complete with discrete internal valve bodies (real inter-valve
    gaps), 28 exterior thin hydraulic control tubes, 6 bolted flanges (72 bolt heads),
    and 4 corner lifting padeyes.
    """
    sp = spec or VerticalXmasTreeAsset.default_spec()
    W, D = sp.envelope.span_x, sp.envelope.span_y
    dz = sp.envelope.datum_z
    z0 = dz + sp.envelope.frame_elevation_z
    H = sp.envelope.frame_height_z
    z1 = z0 + H
    b = sp.frame.beam_width
    wl = sp.wings[0].reach_m if sp.wings else 1.15
    eps = sp.policy.union_overlap_m

    ortho = ExactOrthoUnion()
    xh, yh = 0.5 * W - 0.5 * b, 0.5 * D - 0.5 * b
    for tag, zb in [("bot", z0 + 0.5 * b), ("top", z1 - 0.5 * b)]:
        ortho.add_box(f"b_{tag}_f", 0.0, yh, zb, W, b, b, eps)
        ortho.add_box(f"b_{tag}_b", 0.0, -yh, zb, W, b, b, eps)
        ortho.add_box(f"b_{tag}_l", -xh, 0.0, zb, b, D, b, eps)
        ortho.add_box(f"b_{tag}_r", xh, 0.0, zb, b, D, b, eps)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            ortho.add_box(f"c_{sx}_{sy}", sx * xh, sy * yh, z0 + 0.5 * H, b, b, H, eps)
    ortho.add_box("m_f1", -0.14 * W, yh, z0 + 0.5 * H, 0.85 * b, b, H, eps)
    ortho.add_box("m_f2", 0.20 * W, yh, z0 + 0.5 * H, 0.85 * b, b, H, eps)
    ortho.add_box("m_bm", 0.04 * W, -yh, z0 + 0.5 * H, 0.85 * b, b, H, eps)
    ortho.add_box("fb1", -0.14 * W, 0.0, z0 + 0.5 * b, 0.85 * b, D, b, eps)
    ortho.add_box("fb2", 0.20 * W, 0.0, z0 + 0.5 * b, 0.85 * b, D, b, eps)
    ortho.add_box("roof1", 0.12 * W, 0.0, z1 - 0.024, 0.76 * W, D, 0.048, eps)
    ortho.add_box("roof2", -0.36 * W, 0.22 * D, z1 - 0.024, 0.28 * W, 0.56 * D, 0.048, eps)
    ortho.add_box("sh_r", xh - 0.008, -0.04 * D, z0 + 0.5 * H, 0.048, 0.76 * D, 0.88 * H, eps)
    ortho.add_box("sh_b", -0.14 * W, -yh + 0.008, z0 + 0.5 * H, 0.52 * W, 0.048, 0.82 * H, eps)
    ortho.add_box("rov_p", -xh - 0.14, 0.26 * D, z0 + 0.55 * H, 0.048, 0.44 * D, 0.62 * H, eps)
    ortho.add_box("rov_bt", -xh - 0.07, 0.16 * D, z0 + 0.74 * H, 0.16, 0.07, 0.07, eps)
    ortho.add_box("rov_bb", -xh - 0.07, 0.16 * D, z0 + 0.36 * H, 0.16, 0.07, 0.07, eps)
    ortho.add_box("low_mb", 0.0, 0.0, dz + 1.22, 0.64, 0.64, 0.56, eps)

    ortho.add_box("l_arm", -0.5 * (wl + 0.28), 0.14, dz + 1.10, wl - 0.22, 0.20, 0.13, eps)
    ortho.add_box("l_sad", -0.56 * wl, 0.14, dz + 1.20, 0.24, 0.26, 0.22, eps)
    ortho.add_box("l_str", -0.56 * wl, -0.07, dz + 1.48, 0.11, 0.11, 0.78, eps)
    xr = 0.96 * wl
    ortho.add_box("r_al", 0.5 * (xr + 0.24), 0.06, dz + 1.06, xr - 0.16, 0.16, 0.12, eps)
    ortho.add_box("r_ah", 0.5 * (0.72 * xr + 0.24), -0.06, dz + 1.36, 0.72 * xr - 0.16, 0.14, 0.11, eps)
    ortho.add_box("r_hs", 0.56 * xr, -0.03, dz + 1.48, 0.11, 0.11, 0.78, eps)
    ortho.add_box("r_pm1", xr - 0.06, 0.06, dz + 1.16, 0.22, 0.44, 0.38, eps)
    ortho.add_box("r_pm2", xr + 0.11, 0.06, dz + 1.18, 0.13, 0.38, 0.34, eps)
    ortho.add_box("r_pt", xr - 0.04, 0.06, dz + 1.42, 0.25, 0.30, 0.22, eps)

    v_frame, f_frame = ortho.build_manifold_mesh()
    parts = [(v_frame, f_frame)]
    subparts = 32

    r_wh, r_gc = sp.core.wellhead_radius, sp.core.guide_cone_radius
    z_top = z1 + sp.core.mandrel_protrusion_z
    parts.append(build_lathe_solid(0.0, 0.0, [
        (dz + 0.00, r_wh), (dz + 0.565, r_wh), (dz + 0.57, r_gc * 1.01), (dz + 0.605, r_gc),
        (dz + 0.82, 0.275), (z0 + 0.04, 0.275), (z0 + 0.05, 0.195), (z_top, 0.195),
    ], segments=72))
    parts.append(build_lathe_solid(-wl, 0.14, [
        (dz + 0.88, 0.055), (dz + 1.02, 0.195), (dz + 1.48, 0.195), (dz + 1.485, 0.232),
        (dz + 1.555, 0.232), (dz + 1.56, 0.135), (dz + 1.82, 0.135), (dz + 1.825, 0.095), (dz + 1.98, 0.095),
    ], segments=64))

    cf = sp.core.core_blockage_ratio
    for ix in (-0.28, 0.0, 0.28):
        for iy in (-0.26, 0.04, 0.26):
            vx = (0.03 + ix * cf) * W
            vy = (-0.04 + iy * (cf + 0.08)) * D
            parts.append(build_lathe_solid(vx, vy, [
                (z0 + 0.12 * H, 0.115 * W),
                (z0 + 0.44 * H, 0.135 * W),
                (z0 + 0.74 * H, 0.105 * W),
            ], segments=48))
            subparts += 1

    for vx, vy, vr in [(-0.21 * W, -0.12 * D, 0.11 * W), (0.22 * W, 0.14 * D, 0.095 * W)]:
        parts.append(build_lathe_solid(vx, vy, [(z0 + 0.14 * H, vr), (z0 + 0.58 * H, vr)], segments=44))
        subparts += 1

    for k in range(20):
        ang0 = (k / 20.0) * 2.0 * math.pi
        r_loop = 0.47 * W + 0.04 * ((k % 2) - 0.3)
        z_b = z0 + 0.10 * H + (k % 5) * 0.17 * H
        t = np.linspace(0.0, 1.0, 28)
        pts = np.column_stack([
            r_loop * np.cos(ang0 + 0.45 * t) + 0.03 * np.sin(2 * math.pi * t),
            0.48 * D * np.sin(ang0 + 0.45 * t) + 0.03 * np.cos(2 * math.pi * t),
            z_b + 0.18 * np.sin(math.pi * t),
        ])
        parts.append(build_swept_tube_solid(pts, radius=0.011, radial_segments=26))
        subparts += 1

    for side in (-1.0, 1.0):
        for m in range(4):
            t = np.linspace(0.0, 1.0, 24)
            pts = np.column_stack([
                side * (0.30 + t * (wl - 0.28)),
                np.full_like(t, 0.08 + 0.05 * (m - 1.5)),
                dz + 1.04 + 0.045 * m + 0.035 * np.sin(2 * math.pi * t),
            ])
            parts.append(build_swept_tube_solid(pts, radius=0.010, radial_segments=24))
            subparts += 1

    flange_sites = [
        (0.0, 0.0, dz + 0.96, 0.32), (0.0, 0.0, dz + 1.62, 0.315), (0.0, 0.0, z_top - 0.11, 0.215),
        (-wl, 0.14, dz + 1.12, 0.218), (-wl, 0.14, dz + 1.74, 0.152), (-wl, 0.14, dz + 2.01, 0.055),
    ]
    for fx, fy, fz, fr in flange_sites:
        prof = [(fz - 0.028, fr * 0.88), (fz - 0.022, fr), (fz + 0.022, fr), (fz + 0.028, fr * 0.88)]
        parts.append(build_lathe_solid(fx, fy, prof, segments=64))
        subparts += 1
        for b_idx in range(12):
            ba = (b_idx / 12.0) * 2.0 * math.pi
            bx, by = fx + (fr - 0.016) * math.cos(ba), fy + (fr - 0.016) * math.sin(ba)
            parts.append(build_lathe_solid(bx, by, [(fz - 0.038, 0.011), (fz + 0.038, 0.011)], segments=16))
            subparts += 1

    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            parts.append(build_lathe_solid(sx * (0.5 * W + 0.012), sy * (0.5 * D - 0.08),
                                           [(z1 + 0.005, 0.026), (z1 + 0.055, 0.014)], segments=24))
            subparts += 1

    v_det, f_det = concat_disjoint_components(parts)
    return v_det, f_det, subparts


def compare_orthographic_silhouettes(
    v_ref: np.ndarray,
    f_ref: np.ndarray,
    v_reg: np.ndarray,
    f_reg: np.ndarray,
    axis: str = "x",
    window_z: Tuple[float, float] = None,
    window_span_u: Tuple[float, float] = None,
    res: int = 360,
) -> Dict[str, Any]:
    all_v = np.vstack([v_ref, v_reg])
    u_idx, v_idx = (1, 2) if axis == "x" else ((0, 2) if axis == "y" else (0, 1))
    u_min, u_max = float(all_v[:, u_idx].min() - 0.14), float(all_v[:, u_idx].max() + 0.14)
    v_min, v_max = float(all_v[:, v_idx].min() - 0.04), float(all_v[:, v_idx].max() + 0.14)
    bounds = (u_min, u_max, v_min, v_max)

    m_ref, px_area = rasterize_triangles_2d(v_ref[:, [u_idx, v_idx]], f_ref, bounds, res=res)
    m_reg, _ = rasterize_triangles_2d(v_reg[:, [u_idx, v_idx]], f_reg, bounds, res=res)

    overlap = m_ref & m_reg
    removed = m_ref & ~m_reg
    added = ~m_ref & m_reg
    union = m_ref | m_reg

    area_ref = float(np.sum(m_ref) * px_area)
    area_reg = float(np.sum(m_reg) * px_area)
    iou = float(np.sum(overlap) / max(1, np.sum(union)))
    net_err_pct = abs(area_reg - area_ref) / max(1e-6, area_ref) * 100.0

    out: Dict[str, Any] = {
        "axis": axis,
        "bounds": bounds,
        "area_ref_m2": round(area_ref, 4),
        "area_reg_m2": round(area_reg, 4),
        "iou": round(iou, 4),
        "net_area_error_pct": round(net_err_pct, 3),
        "masks": {"overlap": overlap, "removed": removed, "added": added},
    }
    if window_z is not None and window_span_u is not None and axis in ("x", "y"):
        us = np.linspace(u_min, u_max, res)
        zs = np.linspace(v_max, v_min, res)
        UU, ZZ = np.meshgrid(us, zs)
        win = (UU >= window_span_u[0]) & (UU <= window_span_u[1]) & (ZZ >= window_z[0]) & (ZZ <= window_z[1])
        wpx = max(1, int(np.sum(win)))
        por_ref = float(np.sum(win & ~m_ref) / wpx * 100.0)
        por_reg = float(np.sum(win & ~m_reg) / wpx * 100.0)
        out["window_porosity_ref_pct"] = round(por_ref, 2)
        out["window_porosity_reg_pct"] = round(por_reg, 2)
        out["window_porosity_error_pct"] = round(abs(por_reg - por_ref), 3)
    return out
