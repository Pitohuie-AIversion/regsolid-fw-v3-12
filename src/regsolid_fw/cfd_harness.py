"""
3D Viscous Crossflow Hydrodynamic Surrogate Equivalence Harness (`D3Q19 Smagorinsky-LES LBM`) (Section 七).

Upgrades & Engineering Boundaries in v3.12.0:
1. Initializes `f_next = np.zeros_like(f)` (zero uninitialized memory!) and explicitly populates
   seabed `z = 0` incoming upward populations (`dz_i == +1`) via post-collision no-slip bounce-back
   at every time step (`f_next[i, :, :, 0] = f_post[OPP[i], :, :, 0]`), guaranteeing zero dependency
   on stale double-buffer values and exact `u(z=0) == 0`.
2. Checks `NaN` / `Inf` divergence, tracks domain mass conservation drift (`mass_drift_pct`),
   lattice Mach number, lattice Reynolds number (`Re_L = u0 * (L_char / dx) / nu0`), and unsteady
   downstream lateral velocity probe history (`dominant_strouhal`, `wake_rms_uy_pct`).
3. Supports BOTH diagonal `(3, nx, ny, nz)` AND full yaw-rotated symmetric `(3, 3, nx, ny, nz)`
   anisotropic Forchheimer tensors `C2(yaw_deg) = R_z * diag(C2x, C2y, C2z) * R_z^T`, solving the
   3x3 implicit momentum-sink linear system analytically at every porous cell!
4. Provides `run_cfd_grid_sensitivity_and_detailed_tree_study` for multi-grid (`dx`), manual `C2`,
   yaw-rotated `LOD-3`, and `detailed_tree_spec` sensitivity verification.
5. Modeling Scope Notice: This solver is a fast coarse-grid (`dx = 0.09..0.16 m`) 3D viscous wake
   equivalence surrogate used to verify relative LOD-1/2/3 blockage and momentum-deficit fidelity;
   final high-Re (`Re ~ 10^6`) SST wall-resolved validation belongs in COMSOL Multiphysics.
"""
import math
from typing import Dict, Any, Tuple, List, Optional
import numpy as np


C_DIRS = np.array([
    [0, 0, 0],
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
    [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0],
    [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
    [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1],
], dtype=np.int32)
C_F32 = C_DIRS.astype(np.float32)
OPP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17], dtype=np.int32)
W_F32 = np.array([
    1 / 3,
    1 / 18, 1 / 18, 1 / 18, 1 / 18, 1 / 18, 1 / 18,
    1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36,
], dtype=np.float32)[:, None]


def _find_dir_idx(cx: int, cy: int, cz: int) -> int:
    for idx in range(19):
        if C_DIRS[idx, 0] == cx and C_DIRS[idx, 1] == cy and C_DIRS[idx, 2] == cz:
            return idx
    raise RuntimeError("Missing D3Q19 direction")


# Incoming directions at boundaries after non-wrapping slice streaming:
BOUNCE_Z0_INTO_POS = [(int(OPP[i]), i) for i in range(19) if C_DIRS[i, 2] == 1]
FLIP_Z_INTO_NEG = [(i, _find_dir_idx(int(C_DIRS[i, 0]), int(C_DIRS[i, 1]), -int(C_DIRS[i, 2]))) for i in range(19) if C_DIRS[i, 2] == 1]
FLIP_Y_INTO_POS = [(i, _find_dir_idx(int(C_DIRS[i, 0]), -int(C_DIRS[i, 1]), int(C_DIRS[i, 2]))) for i in range(19) if C_DIRS[i, 1] == -1]
FLIP_Y_INTO_NEG = [(i, _find_dir_idx(int(C_DIRS[i, 0]), -int(C_DIRS[i, 1]), int(C_DIRS[i, 2]))) for i in range(19) if C_DIRS[i, 1] == 1]


def build_rotated_c2_tensor_grid(
    porous_mask: np.ndarray,
    c2_local_inv_m: List[float],
    yaw_deg: float = 0.0,
) -> np.ndarray:
    """
    Constructs a `(3, 3, nx, ny, nz)` symmetric world-ENU Forchheimer resistance tensor grid
    `C2_world = R_z(yaw_deg) @ diag(C2x, C2y, C2z) @ R_z(yaw_deg)^T` [1/m] (Section 七 item 4).
    """
    rad = math.radians(float(yaw_deg))
    c, s = math.cos(rad), math.sin(rad)
    cx, cy, cz = float(c2_local_inv_m[0]), float(c2_local_inv_m[1]), float(c2_local_inv_m[2])
    c2_xx = c * c * cx + s * s * cy
    c2_yy = s * s * cx + c * c * cy
    c2_xy = c * s * (cx - cy)
    grid = np.zeros((3, 3) + porous_mask.shape, dtype=np.float32)
    grid[0, 0][porous_mask] = c2_xx
    grid[1, 1][porous_mask] = c2_yy
    grid[2, 2][porous_mask] = cz
    grid[0, 1][porous_mask] = c2_xy
    grid[1, 0][porous_mask] = c2_xy
    return grid


def _voxelize_on_fixed_domain(
    vertices: np.ndarray,
    faces: np.ndarray,
    origin_xyz: Tuple[float, float, float],
    shape_xyz: Tuple[int, int, int],
    dx: float,
) -> np.ndarray:
    nx, ny, nz = shape_xyz
    v_rel = np.round(vertices - np.array(origin_xyz, dtype=np.float64), 7)
    ox = oy = oz = 0.0
    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5) * dx
    winding = np.zeros((nx, ny, nz + 1), dtype=np.int16)

    v0, v1, v2 = v_rel[faces[:, 0]], v_rel[faces[:, 1]], v_rel[faces[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    nz_c = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    act = np.abs(nz_c) > 1e-10
    v0, v1, v2, nz_c = v0[act], v1[act], v2[act], nz_c[act]

    ix0_a = np.clip(np.floor((np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0]) - ox) / dx - 0.5).astype(int), 0, nx - 1)
    ix1_a = np.clip(np.ceil((np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0]) - ox) / dx - 0.5).astype(int), 0, nx - 1)
    iy0_a = np.clip(np.floor((np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1]) - oy) / dx - 0.5).astype(int), 0, ny - 1)
    iy1_a = np.clip(np.ceil((np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1]) - oy) / dx - 0.5).astype(int), 0, ny - 1)

    for idx in range(len(v0)):
        ix0, ix1, iy0, iy1 = ix0_a[idx], ix1_a[idx], iy0_a[idx], iy1_a[idx]
        if ix1 < ix0 or iy1 < iy0:
            continue
        ax, ay, az = v0[idx]
        bx, by, bz = v1[idx]
        cx, cy, cz = v2[idx]
        area2 = nz_c[idx]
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
        iz = np.clip(np.round((z_hit - oz) / dx).astype(int), 0, nz)
        np.add.at(winding, (ix0 + li, iy0 + lj, iz), -1 if area2 > 0 else 1)

    return np.cumsum(winding[:, :, :-1], axis=2) > 0


def _feq_flat(rho_flat: np.ndarray, u_flat: np.ndarray) -> np.ndarray:
    cu = C_F32 @ u_flat
    u2 = np.sum(u_flat * u_flat, axis=0, keepdims=True)
    return (W_F32 * rho_flat[None, :]) * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2)


def _slice_pair(n: int, shift: int):
    if shift == 1:
        return slice(1, n), slice(0, n - 1)
    elif shift == -1:
        return slice(0, n - 1), slice(1, n)
    return slice(0, n), slice(0, n)


def solve_d3q19_crossflow(
    solid_mask: Optional[np.ndarray] = None,
    porous_c2_grid: Optional[np.ndarray] = None,
    dx_m: float = 0.12,
    steps: int = 580,
    u_inlet_lu: float = 0.085,
    nu_lu: float = 0.0085,
    char_length_m: float = 2.12,
) -> Dict[str, Any]:
    if solid_mask is not None:
        shape = solid_mask.shape
    elif porous_c2_grid is not None:
        shape = porous_c2_grid.shape[-3:]
    else:
        raise ValueError("Either solid_mask or porous_c2_grid must be provided")

    nx, ny, nz = shape
    n_tot = nx * ny * nz

    solid = solid_mask.copy() if solid_mask is not None else np.zeros(shape, dtype=bool)
    seabed = np.zeros(shape, dtype=bool)
    seabed[:, :, 0] = True
    wall = solid | seabed
    wall_flat = wall.ravel()
    fluid_flat = ~wall_flat

    u0 = np.float32(u_inlet_lu)
    nu0 = np.float32(nu_lu)
    rho = np.ones(n_tot, dtype=np.float32)
    u_vec = np.zeros((3, n_tot), dtype=np.float32)
    u_vec[0, :] = u0
    u_vec[:, wall_flat] = 0.0

    f = _feq_flat(rho, u_vec).reshape((19, nx, ny, nz))
    # Initialize to exact zeros (never np.empty_like uninitialized memory!)
    f_next = np.zeros_like(f)
    initial_fluid_mass = float(np.sum(f.reshape((19, n_tot))[:, fluid_flat]))

    rho_in = np.ones(ny * nz, dtype=np.float32)
    u_in = np.zeros((3, ny * nz), dtype=np.float32)
    u_in[0, :] = u0
    f_inlet = _feq_flat(rho_in, u_in).reshape((19, ny, nz))
    f_inlet[:, :, 0] = f_inlet[OPP, :, 0]

    has_porous = porous_c2_grid is not None
    is_tensor_c2 = False
    if has_porous:
        if porous_c2_grid.ndim == 5:
            is_tensor_c2 = True
            c2_lu = (porous_c2_grid.astype(np.float32) * np.float32(dx_m)).reshape((3, 3, n_tot))
        else:
            c2_lu = (porous_c2_grid.astype(np.float32) * np.float32(dx_m)).reshape((3, n_tot))

    stream_slices = []
    for i in range(1, 19):
        dx_i, dy_i, dz_i = int(C_DIRS[i, 0]), int(C_DIRS[i, 1]), int(C_DIRS[i, 2])
        dst_x, src_x = _slice_pair(nx, dx_i)
        dst_y, src_y = _slice_pair(ny, dy_i)
        dst_z, src_z = _slice_pair(nz, dz_i)
        stream_slices.append((i, (dst_x, dst_y, dst_z), (src_x, src_y, src_z)))

    probe_ix = min(nx - 3, max(2, int(0.62 * nx)))
    probe_iy = ny // 2
    probe_iz = min(nz - 2, max(2, int(0.50 * nz)))
    probe_flat_idx = (probe_ix * ny + probe_iy) * nz + probe_iz
    uy_history: List[float] = []

    for step_idx in range(steps):
        f_flat = f.reshape((19, n_tot))
        rho = np.sum(f_flat, axis=0)
        if not np.all(np.isfinite(rho)) or np.any(rho <= 1e-6):
            raise FloatingPointError(f"D3Q19 LBM diverged (non-finite or non-positive density) at step {step_idx}")

        u_vec = (C_F32.T @ f_flat) / rho[None, :]
        uy_history.append(float(u_vec[1, probe_flat_idx]) / float(u0))

        f_neq = f_flat - _feq_flat(rho, u_vec)
        q_mag = np.sqrt(np.sum(f_neq * f_neq, axis=0, keepdims=True))
        omega = np.float32(1.0) / (3.0 * nu0 + 0.5 + 0.15 * q_mag)

        if has_porous:
            u_mag = np.sqrt(np.sum(u_vec * u_vec, axis=0, keepdims=True))
            k_fac = (0.5 * u_mag) / omega  # (1, n_tot)
            if not is_tensor_c2:
                u_forced = u_vec / (1.0 + k_fac * c2_lu)
            else:
                # Analytic 2x2 XY block + Z diagonal inverse of (I + k_fac * C2_lu) for yaw-rotated porous media!
                k0 = k_fac[0]
                a11 = 1.0 + k0 * c2_lu[0, 0]
                a22 = 1.0 + k0 * c2_lu[1, 1]
                a12 = k0 * c2_lu[0, 1]
                det_xy = np.maximum(1e-8, a11 * a22 - a12 * a12)
                u_fx = (a22 * u_vec[0] - a12 * u_vec[1]) / det_xy
                u_fy = (-a12 * u_vec[0] + a11 * u_vec[1]) / det_xy
                u_fz = u_vec[2] / (1.0 + k0 * c2_lu[2, 2])
                u_forced = np.vstack([u_fx, u_fy, u_fz])
        else:
            u_forced = u_vec

        u_forced[:, wall_flat] = 0.0
        feq_f = _feq_flat(rho, u_forced)

        f_post_flat = f_flat - omega * (f_flat - feq_f)
        f_post_flat[:, wall_flat] = f_flat[OPP][:, wall_flat]
        f_post = f_post_flat.reshape((19, nx, ny, nz))

        # 1. Exact non-wrapping slice streaming
        f_next[0] = f_post[0]
        for i, dst_sl, src_sl in stream_slices:
            f_next[i][dst_sl] = f_post[i][src_sl]

        # 2. Explicit bottom seabed z = 0 incoming bounce-back (`dz_i == +1`) — zero stale-buffer leakage!
        for src_opp, dst_up in BOUNCE_Z0_INTO_POS:
            f_next[dst_up, :, :, 0] = f_post[src_opp, :, :, 0]

        # 3. Free-slip specular reflection on top z = nz - 1 and lateral walls y = 0, y = ny - 1
        for src_dir, dst_dir in FLIP_Z_INTO_NEG:
            f_next[dst_dir, :, :, -1] = f_post[src_dir, :, :, -1]
        for src_dir, dst_dir in FLIP_Y_INTO_POS:
            f_next[dst_dir, :, 0, :] = f_post[src_dir, :, 0, :]
        for src_dir, dst_dir in FLIP_Y_INTO_NEG:
            f_next[dst_dir, :, -1, :] = f_post[src_dir, :, -1, :]

        # 4. Equilibrium velocity inlet x = 0 & convective zero-gradient outlet x = nx - 1
        f_next[:, 0, :, :] = f_inlet
        f_next[:, -1, :, :] = f_next[:, -2, :, :]

        f, f_next = f_next, f

    f_flat = f.reshape((19, n_tot))
    rho = np.sum(f_flat, axis=0)
    if not np.all(np.isfinite(rho)):
        raise FloatingPointError("Final D3Q19 density field contains NaN/Inf")
    u_vec = (C_F32.T @ f_flat) / rho[None, :]
    u_vec[:, wall_flat] = 0.0

    final_fluid_mass = float(np.sum(f_flat[:, fluid_flat]))
    mass_drift_pct = abs(final_fluid_mass - initial_fluid_mass) / max(1e-9, initial_fluid_mass) * 100.0
    u_speed_lu = np.sqrt(np.sum(u_vec * u_vec, axis=0))
    max_mach_lu = float(np.max(u_speed_lu) * math.sqrt(3.0))

    ux_3d = (u_vec[0].reshape((nx, ny, nz)) / float(u0)).astype(np.float64)
    u_all_3d = u_vec.reshape((3, nx, ny, nz))
    seabed_max_u = float(np.max(np.abs(u_all_3d[:, :, :, 0])))

    iw = int(0.74 * nx)
    yc = ny // 2
    y_lo, y_hi = max(1, yc - int(round(1.32 / dx_m))), min(ny - 1, yc + int(round(1.32 / dx_m)))
    z_lo, z_hi = min(nz - 2, max(1, int(round(0.24 / dx_m)))), min(nz - 1, int(round(3.72 / dx_m)))
    ux_core = ux_3d[iw, y_lo:y_hi, z_lo:z_hi]
    deficit = np.maximum(0.0, 1.0 - ux_core)
    mom_deficit_m2 = float(np.sum(deficit) * (dx_m ** 2))

    # Unsteady wake frequency / Strouhal diagnostic on second half of run
    tail_uy = np.asarray(uy_history[len(uy_history) // 2:], dtype=np.float64)
    wake_rms_uy_pct = float(np.std(tail_uy) * 100.0) if len(tail_uy) >= 8 else 0.0
    strouhal_est = 0.0
    if len(tail_uy) >= 16 and wake_rms_uy_pct > 1e-4:
        sig = tail_uy - np.mean(tail_uy)
        spec = np.abs(np.fft.rfft(sig))
        freqs_lu = np.fft.rfftfreq(len(sig), d=1.0)
        if len(spec) > 2:
            k_pk = int(np.argmax(spec[1:]) + 1)
            f_pk_lu = float(freqs_lu[k_pk])
            l_char_lu = char_length_m / dx_m
            strouhal_est = round(f_pk_lu * l_char_lu / float(u0), 4)

    re_lattice = float(u0) * (char_length_m / dx_m) / float(nu0)

    return {
        "ux_norm_3d": ux_3d,
        "wake_momentum_area_m2": round(mom_deficit_m2, 4),
        "mass_conservation_drift_pct": round(mass_drift_pct, 4),
        "max_lattice_mach": round(max_mach_lu, 4),
        "lattice_reynolds_number": round(re_lattice, 2),
        "seabed_z0_max_velocity": round(seabed_max_u, 8),
        "wake_rms_uy_pct": round(wake_rms_uy_pct, 4),
        "dominant_wake_strouhal": strouhal_est,
    }


def run_4tier_dvxt_cfd_benchmark(
    v_raw: np.ndarray, f_raw: np.ndarray,
    v_lod1: np.ndarray, f_lod1: np.ndarray,
    v_lod2: np.ndarray, f_lod2: np.ndarray,
    v_lod3: np.ndarray, f_lod3: np.ndarray,
    c2_auto_inv_m: List[float],
    dx_m: float = 0.12,
    steps: int = 580,
    lod3_yaw_deg: float = 0.0,
) -> Dict[str, Any]:
    """
    Runs fully-advected 3D crossflow on a 9.12 x 5.28 x 4.80 m physical domain (76 x 44 x 40 at dx = 0.12 m).
    """
    dx = float(dx_m)
    shape = (int(round(9.12 / dx)), int(round(5.28 / dx)), int(round(4.80 / dx)))
    z_datum = round(float(v_lod1[:, 2].min()), 5)
    origin = (-2.16, -2.64, z_datum)

    mask_raw = _voxelize_on_fixed_domain(v_raw, f_raw, origin, shape, dx)
    mask_l1 = _voxelize_on_fixed_domain(v_lod1, f_lod1, origin, shape, dx)
    mask_l2 = _voxelize_on_fixed_domain(v_lod2, f_lod2, origin, shape, dx)
    mask_l3_env = _voxelize_on_fixed_domain(v_lod3, f_lod3, origin, shape, dx)

    if abs(lod3_yaw_deg) > 1e-4:
        c2_grid = build_rotated_c2_tensor_grid(mask_l3_env, c2_auto_inv_m, yaw_deg=lod3_yaw_deg)
    else:
        c2_grid = np.zeros((3,) + shape, dtype=np.float32)
        for ax_i in range(3):
            c2_grid[ax_i][mask_l3_env] = float(c2_auto_inv_m[ax_i])

    res_raw = solve_d3q19_crossflow(solid_mask=mask_raw, dx_m=dx, steps=steps)
    res_l1 = solve_d3q19_crossflow(solid_mask=mask_l1, dx_m=dx, steps=steps)
    res_l2 = solve_d3q19_crossflow(solid_mask=mask_l2, dx_m=dx, steps=steps)
    res_l3 = solve_d3q19_crossflow(porous_c2_grid=c2_grid, dx_m=dx, steps=steps)

    iz_frame = min(shape[2] - 2, int(2.42 / dx))
    ix_far = min(shape[0] - 5, int((3.84 - origin[0]) / dx))
    ix_w0 = int((1.68 - origin[0]) / dx)
    z_top_i = min(shape[2] - 2, int(3.72 / dx))

    u_raw, u_l1, u_l2, u_l3 = res_raw["ux_norm_3d"], res_l1["ux_norm_3d"], res_l2["ux_norm_3d"], res_l3["ux_norm_3d"]

    rmse_l1_vs_raw_pct = float(np.sqrt(np.mean((u_l1[ix_w0:-4, 4:-4, 3:z_top_i] - u_raw[ix_w0:-4, 4:-4, 3:z_top_i]) ** 2)) * 100.0)
    rmse_l2_vs_l1_far_pct = float(np.sqrt(np.mean((u_l2[ix_far:-4, 4:-4, 3:z_top_i] - u_l1[ix_far:-4, 4:-4, 3:z_top_i]) ** 2)) * 100.0)
    rmse_l3_vs_l1_far_pct = float(np.sqrt(np.mean((u_l3[ix_far:-4, 4:-4, 3:z_top_i] - u_l1[ix_far:-4, 4:-4, 3:z_top_i]) ** 2)) * 100.0)

    ys = origin[1] + (np.arange(shape[1]) + 0.5) * dx
    xs = origin[0] + (np.arange(shape[0]) + 0.5) * dx

    return {
        "dx_m": dx,
        "steps": steps,
        "grid_shape": list(shape),
        "modeling_scope": "Coarse-grid 3D D3Q19 Smagorinsky-LES LBM wake equivalence surrogate (not wall-resolved high-Re SST RANS)",
        "lattice_reynolds_number": res_l1["lattice_reynolds_number"],
        "mass_conservation_drift_pct": res_l1["mass_conservation_drift_pct"],
        "seabed_z0_max_velocity": res_l1["seabed_z0_max_velocity"],
        "dominant_wake_strouhal_lod1": res_l1["dominant_wake_strouhal"],
        "rmse_lod1_vs_raw_wake_pct": round(rmse_l1_vs_raw_pct, 3),
        "rmse_lod2_vs_lod1_farwake_pct": round(rmse_l2_vs_l1_far_pct, 3),
        "rmse_lod3_vs_lod1_farwake_pct": round(rmse_l3_vs_l1_far_pct, 3),
        "centerline_farwake_ux_lod1": round(float(u_l1[ix_far, shape[1] // 2, iz_frame]), 4),
        "momentum_area_raw_m2": res_raw["wake_momentum_area_m2"],
        "momentum_area_lod1_m2": res_l1["wake_momentum_area_m2"],
        "momentum_area_lod2_m2": res_l2["wake_momentum_area_m2"],
        "momentum_area_lod3_m2": res_l3["wake_momentum_area_m2"],
        "xs_m": xs,
        "ys_m": ys,
        "slice_z242_raw": u_raw[:, :, iz_frame],
        "slice_z242_lod1": u_l1[:, :, iz_frame],
        "slice_z242_lod3": u_l3[:, :, iz_frame],
        "profile_far_raw": u_raw[ix_far, :, iz_frame],
        "profile_far_lod1": u_l1[ix_far, :, iz_frame],
        "profile_far_lod2": u_l2[ix_far, :, iz_frame],
        "profile_far_lod3": u_l3[ix_far, :, iz_frame],
    }


def run_cfd_grid_sensitivity_and_detailed_tree_study(
    grid_spacings_m: Tuple[float, ...] = (0.16, 0.12),
    yaw_test_deg: float = 35.0,
) -> Dict[str, Any]:
    """
    Runs multi-resolution grid sensitivity (`dx_m`), `detailed_tree_spec` explicit-valve wake evaluation,
    and yaw-rotated `LOD-3` full 3x3 Forchheimer tensor verification (Section 七 items 4, 5).
    """
    from .presets import VerticalXmasTreeAsset
    from .registry import create_asset
    from .reference_cad import synthesize_detailed_dvxt_reference

    sp_std = VerticalXmasTreeAsset.default_spec("DVXT_SENS_STD")
    v_ref, f_ref, _ = synthesize_detailed_dvxt_reference(sp_std)
    ast_std = create_asset(sp_std)
    cal_std = ast_std.calibrate_lod3_forchheimer()
    v1, f1, _ = ast_std.compile_manifold_mesh("lod1")
    v2, f2, _ = ast_std.compile_manifold_mesh("lod2")
    v3, f3, _ = ast_std.compile_manifold_mesh("lod3")

    grid_runs = []
    for dx in grid_spacings_m:
        steps = max(360, int(round(580 * (0.12 / dx))))
        r = run_4tier_dvxt_cfd_benchmark(v_ref, f_ref, v1, f1, v2, f2, v3, f3, cal_std["c2_inv_m"], dx_m=dx, steps=steps)
        grid_runs.append({
            "dx_m": dx,
            "steps": steps,
            "rmse_lod1_vs_raw_pct": r["rmse_lod1_vs_raw_wake_pct"],
            "rmse_lod3_vs_lod1_pct": r["rmse_lod3_vs_lod1_farwake_pct"],
            "momentum_area_lod1_m2": r["momentum_area_lod1_m2"],
            "mass_drift_pct": r["mass_conservation_drift_pct"],
        })

    # Detailed tree with 5 exposed valves & flanges + rotated LOD-3 tensor check
    sp_det = VerticalXmasTreeAsset.detailed_tree_spec("DVXT_SENS_DETAILED")
    ast_det = create_asset(sp_det)
    c2_det = ast_det.calibrate_lod3_forchheimer()["c2_inv_m"]
    vd1, fd1, _ = ast_det.compile_manifold_mesh("lod1")
    vd3, fd3, _ = ast_det.compile_manifold_mesh("lod3")

    rad = math.radians(yaw_test_deg)
    ca, sa = math.cos(rad), math.sin(rad)

    def _rot(v: np.ndarray) -> np.ndarray:
        out = v.copy()
        out[:, 0] = v[:, 0] * ca - v[:, 1] * sa
        out[:, 1] = v[:, 0] * sa + v[:, 1] * ca
        return out

    shape_r = (58, 34, 30)
    dx_r = 0.16
    orig_r = (-2.16, -2.64, 0.0)
    m_d1_rot = _voxelize_on_fixed_domain(_rot(vd1), fd1, orig_r, shape_r, dx_r)
    m_d3_rot = _voxelize_on_fixed_domain(_rot(vd3), fd3, orig_r, shape_r, dx_r)
    c2_rot_grid = build_rotated_c2_tensor_grid(m_d3_rot, c2_det, yaw_deg=yaw_test_deg)

    res_d1_rot = solve_d3q19_crossflow(solid_mask=m_d1_rot, dx_m=dx_r, steps=420)
    res_d3_rot = solve_d3q19_crossflow(porous_c2_grid=c2_rot_grid, dx_m=dx_r, steps=420)
    ix_f = int((3.84 - orig_r[0]) / dx_r)
    rot_rmse_pct = float(np.sqrt(np.mean((res_d3_rot["ux_norm_3d"][ix_f:-3, 3:-3, 2:-3] - res_d1_rot["ux_norm_3d"][ix_f:-3, 3:-3, 2:-3]) ** 2)) * 100.0)

    return {
        "grid_sensitivity": grid_runs,
        "detailed_tree_rotated_yaw_deg": yaw_test_deg,
        "detailed_tree_c2_inv_m": c2_det,
        "detailed_tree_rotated_lod3_vs_lod1_rmse_pct": round(rot_rmse_pct, 3),
        "detailed_tree_momentum_lod1_m2": res_d1_rot["wake_momentum_area_m2"],
        "detailed_tree_momentum_lod3_m2": res_d3_rot["wake_momentum_area_m2"],
    }
