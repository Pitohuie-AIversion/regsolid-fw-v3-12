"""
Analytical Parameter-Coupled Anisotropic Forchheimer Tensor Calibrator (Singularity-Free).

Derives `C2 = [C2_x, C2_y, C2_z]` [1/m] for LOD-3 porous momentum-sink domains
directly from the compiled above-seabed LOD-1 solid's orthographic projected solidities
(sigma_x, sigma_y, sigma_z), characteristic stream lengths (L_x, L_y, L_z), and
volumetric fill fraction, clamping packed-bed porosity singularities on continuous
solid rock-berms while preserving exact multi-row truss/valve drag on hollow cages.
"""
from typing import Dict, List, Optional
import numpy as np
from .raster2d import rasterize_triangles_2d


def _axis_solidity(vertices: np.ndarray, faces: np.ndarray, axis: str, res: int = 220) -> float:
    u_idx, v_idx = (1, 2) if axis == "x" else ((0, 2) if axis == "y" else (0, 1))
    u_min, u_max = float(vertices[:, u_idx].min()), float(vertices[:, u_idx].max())
    v_min, v_max = float(vertices[:, v_idx].min()), float(vertices[:, v_idx].max())
    mask, _ = rasterize_triangles_2d(vertices[:, [u_idx, v_idx]], faces, (u_min, u_max, v_min, v_max), res=res)
    return float(np.clip(np.mean(mask), 0.05, 0.94))


def calibrate_forchheimer_c2(
    vertices_lod1: np.ndarray,
    faces_lod1: np.ndarray,
    solid_volume_m3: float,
    form_drag_coeff: float = 1.18,
    surface_area_m2: Optional[float] = None,
) -> Dict[str, object]:
    mins = vertices_lod1.min(axis=0)
    maxs = vertices_lod1.max(axis=0)
    spans = np.maximum(maxs - mins, 0.25)  # [Lx, Ly, Lz]
    env_vol = float(spans[0] * spans[1] * spans[2])
    vol_porosity = float(np.clip(1.0 - solid_volume_m3 / max(1e-4, env_vol), 0.12, 0.96))

    sx = _axis_solidity(vertices_lod1, faces_lod1, "x")
    sy = _axis_solidity(vertices_lod1, faces_lod1, "y")
    sz = _axis_solidity(vertices_lod1, faces_lod1, "z")

    # Clamp effective tube-bank porosity floor at 0.70 so open multi-bay subsea cages
    # (vol_porosity ~ 0.72..0.93) retain exact Ergun-Idelchik multi-row sensitivity to
    # internal valve blockage while continuous solid berms (vol_porosity ~ 0.35) never
    # hit the 1 / eps^2 packed-sand-bed pole!
    eff_por = max(0.70, vol_porosity)
    phi_eff = 1.0 - eff_por
    internal_bank_factor = 1.0 + 1.85 * (phi_eff / (eff_por ** 2))

    c2_list: List[float] = []
    for sigma, length in zip([sx, sy, sz], spans):
        local_vel_ratio_sq = 1.0 / (max(0.66, 1.0 - 0.45 * sigma) ** 2)
        vena_factor = (1.0 + 0.65 * (sigma ** 1.5)) * internal_bank_factor * local_vel_ratio_sq
        eff_len = max(float(length), 1.35)
        c2_val = (form_drag_coeff * sigma * vena_factor) / eff_len
        c2_list.append(round(float(c2_val), 4))

    return {
        "c2_inv_m": c2_list,
        "projected_solidity_xyz": [round(sx, 4), round(sy, 4), round(sz, 4)],
        "envelope_spans_m": [round(float(s), 4) for s in spans],
        "volumetric_porosity": round(vol_porosity, 4),
    }
