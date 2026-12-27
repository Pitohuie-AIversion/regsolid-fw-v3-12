"""
Reusable Parametric Structural Building Blocks (Component Library) (`P0-01`, `P1-03`, `P1-06`).

Upgrades in v3.12.0:
1. Automatically suppresses legacy `lower_master_valve_spool` and redundant internal bluff step boxes
   when explicit `core.valves` are configured (`suppress_legacy_bluff_when_valves_present=True`),
   to improve exposure of Lower Master Valve (LMV), Upper Master Valve (UMV), Swab Valve (SV), and
   Production/Annulus Wing Valves (PWV/AWV) and their bore flanges (`P1-06`).
2. Distinct exposed 3D regular-solid silhouettes for `gate` (slab block + bonnet neck),
   `ball` (5-station spherical-stepped barrel + trunnion bosses), and `choke` (stepped right-angle
   body + offset vertical trim cartridge tower) (`P1-06`).
3. Horizontal flanges and horizontal hydraulic actuators use `ir.add_horiz_cylinder` (exact analytic
   horizontal Cylinder in STEP/COMSOL and 9-band midpoint-chord cylinder in STL) with flush outer
   mating faces (`apply_axial_overlap=False`) to align the port definitions with STL/STEP/COMSOL
   geometry within the backend discretization limits (`P0-01`, `P1-03`, `P1-06`).
"""
import math
import numpy as np
from .schema import (
    EnvelopeParams,
    FlangeSpec,
    ValveSpec,
    FrameTopologyParams,
    AxialCoreParams,
    WingSlotSpec,
    MudmatParams,
    CompilePolicyParams,
)
from .ir import CSGSceneIR


def emit_mudmat_component(ir: CSGSceneIR, env: EnvelopeParams, mud: MudmatParams) -> None:
    if not mud.enable_mudmat:
        return
    sx = env.span_x + 2.0 * mud.margin_x
    sy = env.span_y + 2.0 * mud.margin_y
    emb = max(0.0, env.embed_depth_m)
    sz = mud.thickness_z + emb + ir.overlap_margin_m
    z_mid = (env.datum_z - emb) + 0.5 * sz
    ir.add_box("mudmat_base_plate", "mudmat", 0.0, 0.0, z_mid, sx, sy, sz, apply_overlap=False)
    ir.add_seabed_rect_cutout(0.0, 0.0, sx, sy)
    ir.register_anchor("mudmat_top", (0.0, 0.0, env.datum_z + mud.thickness_z))


def horizontal_flange_outer_face_xyz(env: EnvelopeParams, flg: FlangeSpec) -> tuple:
    """Computes the exact outer mating face center `(x, y, z)` of a FlangeSpec."""
    z_c = env.datum_z + flg.cz_m
    if flg.orientation == "vertical":
        return (round(flg.cx_m, 6), round(flg.cy_m, 6), round(z_c + 0.5 * flg.ring_thickness_m, 6))
    rad = math.radians(float(flg.yaw_deg))
    ux, uy = math.cos(rad), math.sin(rad)
    return (
        round(flg.cx_m + 0.5 * flg.ring_thickness_m * ux, 6),
        round(flg.cy_m + 0.5 * flg.ring_thickness_m * uy, 6),
        round(z_c, 6),
    )


def emit_flange_component(
    ir: CSGSceneIR,
    env: EnvelopeParams,
    flg: FlangeSpec,
    pol: CompilePolicyParams,
    lod: str,
) -> None:
    """
    Emits a parametric vertical coaxial or horizontal cylindrical flange collar in LOD-1/LOD-2
    with flush outer mating face at the nominal `horizontal_flange_outer_face_xyz`.
    """
    z_c = env.datum_z + flg.cz_m
    face_xyz = horizontal_flange_outer_face_xyz(env, flg)
    ir.register_anchor(f"flange_center_{flg.name}", (flg.cx_m, flg.cy_m, z_c))
    ir.register_anchor(f"port_flange_{flg.name}", face_xyz)
    if lod not in ("lod1", "lod2"):
        return

    segs = max(20, pol.radial_segments) if lod == "lod1" else 16
    if flg.orientation == "vertical":
        t_r = flg.ring_thickness_m
        h_h = flg.hub_length_m
        ov = ir.overlap_margin_m
        z_r0 = z_c - 0.5 * t_r
        z_r1 = z_c + 0.5 * t_r
        if lod == "lod1" and h_h > 0.005:
            r_shoulder = min(flg.outer_radius_m, flg.neck_radius_m + 0.35 * (flg.outer_radius_m - flg.neck_radius_m))
            prof = [
                (z_r0 - 0.5 * h_h - ov, flg.neck_radius_m),
                (z_r0, r_shoulder),
                (z_r0, flg.outer_radius_m),
                (z_r1, flg.outer_radius_m),
                (z_r1, r_shoulder),
                (z_r1 + 0.5 * h_h, flg.neck_radius_m),
            ]
        else:
            prof = [
                (z_r0 - ov, flg.outer_radius_m),
                (z_r1, flg.outer_radius_m),
            ]
        ir.add_lathe(f"flange_{flg.name}", "core", flg.cx_m, flg.cy_m, prof, segments=segs)
    else:
        rad = math.radians(float(flg.yaw_deg))
        ux, uy = math.cos(rad), math.sin(rad)
        zb = 9 if lod == "lod1" else 5
        # Flush outer face at `flg.cx_m + 0.5 * ring_thickness_m * u`, inward weld overlap into hub!
        ir.add_horiz_cylinder(
            f"flange_{flg.name}_ring", "wing",
            flg.cx_m, flg.cy_m, z_c,
            length_m=flg.ring_thickness_m,
            radius_m=flg.outer_radius_m,
            yaw_deg=flg.yaw_deg,
            z_bands=zb,
            apply_axial_overlap=False,
        )
        if flg.hub_length_m > 0.005:
            neck_len = flg.hub_length_m + 0.5 * flg.ring_thickness_m + ir.overlap_margin_m
            shift_in = 0.5 * flg.ring_thickness_m - 0.5 * flg.ring_thickness_m + 0.5 * neck_len - 0.25 * flg.ring_thickness_m
            ir.add_horiz_cylinder(
                f"flange_{flg.name}_neck", "wing",
                flg.cx_m - ux * shift_in, flg.cy_m - uy * shift_in, z_c,
                length_m=neck_len,
                radius_m=flg.neck_radius_m,
                yaw_deg=flg.yaw_deg,
                z_bands=max(5, zb - 2),
                apply_axial_overlap=False,
            )


def emit_valve_assembly_component(
    ir: CSGSceneIR,
    env: EnvelopeParams,
    vlv: ValveSpec,
    pol: CompilePolicyParams,
    lod: str,
    connect_to_central_axis: bool = False,
) -> None:
    """
    Emits a parametric subsea valve body + hydraulic actuator + flange collars across LOD-1 and LOD-2
    with distinct exposed 3D silhouettes for `gate`, `ball`, and `choke` (`P1-06`).
    """
    z_c = env.datum_z + vlv.cz_m
    ir.register_anchor(f"valve_{vlv.name}", (vlv.cx_m, vlv.cy_m, z_c))
    if lod not in ("lod1", "lod2"):
        return

    bw = vlv.body_width_m
    bh = vlv.body_height_m
    segs = max(20, pol.radial_segments - 4) if lod == "lod1" else 16

    r_off = math.hypot(vlv.cx_m, vlv.cy_m)
    if connect_to_central_axis and r_off > 0.22 * bw:
        tie_yaw = math.degrees(math.atan2(vlv.cy_m, vlv.cx_m))
        tie_w = max(pol.min_feature_m * 2.0, 0.48 * bw)
        ir.add_box(
            f"valve_{vlv.name}_bore_tie", "core",
            0.5 * vlv.cx_m, 0.5 * vlv.cy_m, z_c,
            r_off + 0.35 * bw, tie_w, min(bh * 0.68, tie_w),
            yaw_deg=tie_yaw,
        )

    if lod == "lod1" and vlv.valve_kind == "ball":
        # Distinct 5-station spherical-stepped ball valve barrel + trunnion bosses (`P1-06`)
        ir.add_lathe(
            f"valve_{vlv.name}_ball_body", "core",
            vlv.cx_m, vlv.cy_m,
            [
                (z_c - 0.50 * bh, 0.38 * bw),
                (z_c - 0.34 * bh, 0.54 * bw),
                (z_c - 0.14 * bh, 0.60 * bw),
                (z_c + 0.14 * bh, 0.60 * bw),
                (z_c + 0.34 * bh, 0.54 * bw),
                (z_c + 0.50 * bh, 0.38 * bw),
            ],
            segments=segs,
        )
    elif lod == "lod1" and vlv.valve_kind == "choke":
        # Distinct right-angle stepped choke body + offset vertical trim cartridge tower (`P1-06`)
        ir.add_box(f"valve_{vlv.name}_choke_inlet_block", "core", vlv.cx_m, vlv.cy_m, z_c - 0.08 * bh, 0.92 * bw, 0.86 * bw, 0.72 * bh)
        ir.add_lathe(
            f"valve_{vlv.name}_choke_trim_tower", "core",
            vlv.cx_m, vlv.cy_m,
            [
                (z_c - 0.45 * bh, 0.46 * bw),
                (z_c + 0.22 * bh, 0.46 * bw),
                (z_c + 0.26 * bh, 0.54 * bw),
                (z_c + 0.38 * bh, 0.54 * bw),
                (z_c + 0.42 * bh, 0.34 * bw),
                (z_c + 0.78 * bh, 0.34 * bw),
            ],
            segments=segs,
        )
    else:
        # Gate valve: rectangular bolted slab block (`bw x 0.88*bw x bh`)
        ir.add_box(f"valve_{vlv.name}_gate_body", "core", vlv.cx_m, vlv.cy_m, z_c, bw, 0.88 * bw, bh)

    # Coaxial bore end flanges in LOD-1 (exposed above/below valve body!)
    if lod == "lod1" and vlv.flange_outer_radius_m > 0.48 * bw and vlv.flange_thickness_m >= pol.min_feature_m:
        ft = vlv.flange_thickness_m
        fr = vlv.flange_outer_radius_m
        ov = ir.overlap_margin_m
        ir.add_lathe(
            f"valve_{vlv.name}_bot_flange", "core",
            vlv.cx_m, vlv.cy_m,
            [(z_c - 0.5 * bh - ft, fr), (z_c - 0.5 * bh + ov, fr)],
            segments=segs,
        )
        ir.add_lathe(
            f"valve_{vlv.name}_top_flange", "core",
            vlv.cx_m, vlv.cy_m,
            [(z_c + 0.5 * bh - ov, fr), (z_c + 0.5 * bh + ft, fr)],
            segments=segs,
        )

    adir = vlv.actuator_dir
    if adir == "none":
        return
    alen = vlv.actuator_length_m
    arad = vlv.actuator_radius_m
    if adir == "+z":
        if lod == "lod1":
            z0_a = z_c + 0.35 * bh
            z1_a = z_c + 0.5 * bh + alen
            ir.add_lathe(
                f"valve_{vlv.name}_actuator_z", "core",
                vlv.cx_m, vlv.cy_m,
                [
                    (z0_a, 0.72 * arad),
                    (z0_a + 0.22 * alen, 0.72 * arad),
                    (z0_a + 0.25 * alen, arad),
                    (z1_a - 0.14 * alen, arad),
                    (z1_a, 0.55 * arad),
                ],
                segments=segs,
            )
        else:
            ir.add_box(
                f"valve_{vlv.name}_actuator_z_l2", "core",
                vlv.cx_m, vlv.cy_m, z_c + 0.5 * bh + 0.45 * alen,
                1.85 * arad, 1.85 * arad, alen + 0.15 * bh,
            )
        ir.register_anchor(f"actuator_tip_{vlv.name}", (vlv.cx_m, vlv.cy_m, z_c + 0.5 * bh + alen))
    else:
        dir_map = {"+x": (1.0, 0.0, 0.0), "-x": (-1.0, 0.0, 180.0), "+y": (0.0, 1.0, 90.0), "-y": (0.0, -1.0, 270.0)}
        dx, dy, ayaw = dir_map[adir]
        r_start = 0.22 * bw
        tot_ext = (0.5 * bw + alen) - r_start
        cx_a = vlv.cx_m + dx * (r_start + 0.5 * tot_ext)
        cy_a = vlv.cy_m + dy * (r_start + 0.5 * tot_ext)
        if lod == "lod1":
            neck_l = max(pol.min_feature_m, 0.30 * alen + 0.28 * bw)
            ir.add_horiz_cylinder(
                f"valve_{vlv.name}_bonnet", "core",
                vlv.cx_m + dx * (r_start + 0.5 * neck_l),
                vlv.cy_m + dy * (r_start + 0.5 * neck_l),
                z_c,
                length_m=neck_l, radius_m=0.76 * arad, yaw_deg=ayaw, z_bands=7, apply_axial_overlap=True,
            )
            cyl_l = max(pol.min_feature_m, 0.74 * alen)
            cyl_mid = 0.5 * bw + alen - 0.5 * cyl_l
            ir.add_horiz_cylinder(
                f"valve_{vlv.name}_actuator", "core",
                vlv.cx_m + dx * cyl_mid,
                vlv.cy_m + dy * cyl_mid,
                z_c,
                length_m=cyl_l, radius_m=arad, yaw_deg=ayaw, z_bands=9, apply_axial_overlap=False,
            )
            fl_t = max(pol.min_feature_m, min(0.075, 0.22 * alen))
            fl_mid = 0.5 * bw + 0.28 * alen
            ir.add_horiz_cylinder(
                f"valve_{vlv.name}_act_flange", "core",
                vlv.cx_m + dx * fl_mid,
                vlv.cy_m + dy * fl_mid,
                z_c,
                length_m=fl_t, radius_m=1.16 * arad, yaw_deg=ayaw, z_bands=9, apply_axial_overlap=True,
            )
        else:
            ir.add_horiz_cylinder(
                f"valve_{vlv.name}_actuator_l2", "core",
                cx_a, cy_a, z_c,
                length_m=tot_ext, radius_m=0.95 * arad, yaw_deg=ayaw, z_bands=5, apply_axial_overlap=False,
            )
        ir.register_anchor(
            f"actuator_tip_{vlv.name}",
            (vlv.cx_m + dx * (0.5 * bw + alen), vlv.cy_m + dy * (0.5 * bw + alen), z_c),
        )


def emit_hollow_cage_component(
    ir: CSGSceneIR,
    env: EnvelopeParams,
    frm: FrameTopologyParams,
    lod: str,
    has_axial_column: bool = True,
    mudmat: MudmatParams = None,
) -> None:
    if not frm.enable_frame:
        return
    W, D = env.span_x, env.span_y
    z0 = env.datum_z + env.frame_elevation_z
    H = env.frame_height_z
    z1 = z0 + H
    b = frm.beam_width
    pt = frm.panel_thickness

    xh = 0.5 * W - 0.5 * b
    yh = 0.5 * D - 0.5 * b

    z_levels = [("top", z1 - 0.5 * b)]
    if env.frame_elevation_z > 0.22:
        z_levels.insert(0, ("bot", z0 + 0.5 * b))

    for tag, zb in z_levels:
        ir.add_box(f"cage_beam_{tag}_front", "frame", 0.0, yh, zb, W, b, b)
        ir.add_box(f"cage_beam_{tag}_back", "frame", 0.0, -yh, zb, W, b, b)
        ir.add_box(f"cage_beam_{tag}_left", "frame", -xh, 0.0, zb, b, D, b)
        ir.add_box(f"cage_beam_{tag}_right", "frame", xh, 0.0, zb, b, D, b)

    nx_cols = max(2, frm.bays_x + 1 if lod == "lod1" else min(3, frm.bays_x + 1))
    ny_cols = max(2, frm.bays_y + 1 if lod == "lod1" else 2)

    xs_grid = np.linspace(-xh, xh, nx_cols)
    ys_grid = np.linspace(-yh, yh, ny_cols)

    for ix, xp in enumerate(xs_grid):
        ir.add_box(f"cage_col_front_{ix}", "frame", float(xp), yh, z0 + 0.5 * H, b, b, H)
        # Do not extend a south porch column through the nominal mating plane.
        ir.add_box(f"cage_col_back_{ix}", "frame", float(xp), -yh, z0 + 0.5 * H, b, b, H,
                   pad_y=0.0 if ir.asset_kind.upper() in ("MANIFOLD", "PLEM") else None)
        if lod == "lod1" and frm.floor_cross_bearers and 0 < ix < nx_cols - 1 and env.frame_elevation_z > 0.22:
            ir.add_box(f"cage_floor_bearer_{ix}", "frame", float(xp), 0.0, z0 + 0.5 * b, 0.88 * b, D, b)
        if lod == "lod1" and 0 < ix < nx_cols - 1:
            ir.add_box(f"cage_roof_rib_{ix}", "frame", float(xp), 0.0, z1 - 0.5 * b, 0.88 * b, D, b)

    for iy, yp in enumerate(ys_grid[1:-1], start=1):
        pad_x = 0.0 if ir.asset_kind.upper() in ("HXT", "MANIFOLD", "PLEM", "UTA") else None
        ir.add_box(f"cage_col_left_{iy}", "frame", -xh, float(yp), z0 + 0.5 * H, b, b, H, pad_x=pad_x)
        ir.add_box(f"cage_col_right_{iy}", "frame", xh, float(yp), z0 + 0.5 * H, b, b, H, pad_x=pad_x)

    if not has_axial_column:
        has_mud = bool(mudmat is not None and mudmat.enable_mudmat)
        z_sup = (env.datum_z + mudmat.thickness_z) if has_mud else (env.datum_z - max(0.0, env.embed_depth_m))
        if z0 > z_sup + 0.005:
            leg_h = (z0 + 0.04) - z_sup
            cz_leg = z_sup + 0.5 * leg_h
            for li, (lx, ly) in enumerate([(-xh, -yh), (-xh, yh), (xh, -yh), (xh, yh)]):
                ir.add_box(f"cage_support_leg_{li}", "frame", lx, ly, cz_leg, b, b, leg_h)
                if not has_mud:
                    ir.add_seabed_rect_cutout(lx, ly, b, b)
            ir.add_box("cage_deck_cross_x", "frame", 0.0, 0.0, z0 + 0.5 * b, W, max(b, 0.22), b)
            ir.add_box("cage_deck_cross_y", "frame", 0.0, 0.0, z0 + 0.5 * b, max(b, 0.22), D, b)

    cov = max(0.0, min(1.0, frm.roof_coverage))
    if cov > 0.05:
        zr = z1 - 0.5 * pt
        notch = frm.roof_notch
        if notch == "center_slot":
            half_band = 0.5 * cov * 0.82 * D
            ir.add_box("roof_deck_north", "frame", 0.0, 0.5 * D - 0.5 * half_band, zr, 0.94 * W, half_band, pt)
            ir.add_box("roof_deck_south", "frame", 0.0, -0.5 * D + 0.5 * half_band, zr, 0.94 * W, half_band, pt)
        elif notch in ("BL", "BR", "FL", "FR"):
            sx_sign = 1.0 if "L" in notch else -1.0
            sy_sign = 1.0 if "B" in notch else -1.0
            ir.add_box("roof_deck_main", "frame", sx_sign * 0.12 * W, 0.0, zr, 0.76 * W * cov / 0.88, D, pt)
            ir.add_box("roof_deck_wing", "frame", -sx_sign * 0.36 * W, sy_sign * 0.22 * D, zr, 0.28 * W, 0.56 * D, pt)
        else:
            ir.add_box("roof_deck_full", "frame", 0.0, 0.0, zr, cov * W, cov * D, pt)

    for face_key, ratio in frm.side_shields.items():
        r = max(0.0, min(1.0, float(ratio)))
        if r <= 0.04:
            continue
        if face_key == "+x":
            ir.add_box("shield_pos_x", "frame", xh - 0.008, -0.04 * D, z0 + 0.5 * H, pt, r * D, H - 0.5 * b)
        elif face_key == "-x":
            ir.add_box("shield_neg_x", "frame", -xh + 0.008, 0.0, z0 + 0.5 * H, pt, r * D, H - 0.5 * b)
        elif face_key == "+y":
            ir.add_box("shield_pos_y", "frame", 0.0, yh - 0.008, z0 + 0.5 * H, r * W, pt, H - 0.5 * b)
        elif face_key == "-y":
            ir.add_box("shield_neg_y", "frame", -0.14 * W, -yh + 0.008, z0 + 0.5 * H, r * W, pt, H - 0.5 * b)

    if lod == "lod1":
        for idx, cp in enumerate(frm.cantilever_panels):
            off = cp.outward_offset_m
            zc = z0 + (0.5 + cp.shift_vertical) * H
            ph = cp.height_ratio * H
            stanchion_w = max(0.075, 0.82 * b)
            z_ov_lo = max(z0 + 0.035, zc - 0.5 * ph + 0.035)
            z_ov_hi = min(z1 - 0.035, zc + 0.5 * ph - 0.035)
            if z_ov_lo > z_ov_hi:
                z_ov_lo = z_ov_hi = float(np.clip(zc, z0 + 0.035, z1 - 0.035))
            if cp.face in ("-x", "+x"):
                sgn = -1.0 if cp.face == "-x" else 1.0
                pw = cp.width_ratio * D
                yc = cp.shift_along_face * D
                y_ov_lo = max(-yh + 0.5 * b, yc - 0.5 * pw + 0.035)
                y_ov_hi = min(yh - 0.5 * b, yc + 0.5 * pw - 0.035)
                y_brk = float(np.clip(yc - 0.18 * pw, min(y_ov_lo, y_ov_hi), max(y_ov_lo, y_ov_hi)))
                xp = sgn * (xh + off)
                ir.add_box(f"cantilever_post_{idx}", "frame", sgn * xh, y_brk, z0 + 0.5 * H, stanchion_w, stanchion_w, H)
                ir.add_box(f"cantilever_panel_{idx}", "frame", xp, yc, zc, pt, pw, ph)
                for bi in range(max(1, cp.bracket_count)):
                    frac = -0.28 + 0.56 * (bi / max(1, cp.bracket_count - 1)) if cp.bracket_count > 1 else 0.0
                    z_b = float(np.clip(zc + frac * ph, z_ov_lo, z_ov_hi))
                    ir.add_box(
                        f"cantilever_brk_{idx}_{bi}", "frame",
                        sgn * (xh + 0.5 * off), y_brk, z_b,
                        off + 0.5 * stanchion_w, 0.075, 0.075,
                    )
            else:
                sgn = -1.0 if cp.face == "-y" else 1.0
                pw = cp.width_ratio * W
                xc = cp.shift_along_face * W
                x_ov_lo = max(-xh + 0.5 * b, xc - 0.5 * pw + 0.035)
                x_ov_hi = min(xh - 0.5 * b, xc + 0.5 * pw - 0.035)
                x_brk = float(np.clip(xc - 0.18 * pw, min(x_ov_lo, x_ov_hi), max(x_ov_lo, x_ov_hi)))
                yp = sgn * (yh + off)
                ir.add_box(f"cantilever_post_{idx}", "frame", x_brk, sgn * yh, z0 + 0.5 * H, stanchion_w, stanchion_w, H)
                ir.add_box(f"cantilever_panel_{idx}", "frame", xc, yp, zc, pw, pt, ph)
                for bi in range(max(1, cp.bracket_count)):
                    frac = -0.28 + 0.56 * (bi / max(1, cp.bracket_count - 1)) if cp.bracket_count > 1 else 0.0
                    z_b = float(np.clip(zc + frac * ph, z_ov_lo, z_ov_hi))
                    ir.add_box(
                        f"cantilever_brk_{idx}_{bi}", "frame",
                        x_brk, sgn * (yh + 0.5 * off), z_b,
                        0.075, off + 0.5 * stanchion_w, 0.075,
                    )

    ir.register_anchor("frame_bottom_center", (0.0, 0.0, z0))
    ir.register_anchor("frame_top_center", (0.0, 0.0, z1))


def emit_axial_core_and_bluff_blocks(
    ir: CSGSceneIR,
    env: EnvelopeParams,
    cor: AxialCoreParams,
    pol: CompilePolicyParams,
    lod: str,
) -> None:
    W, D = env.span_x, env.span_y
    z0 = env.datum_z + env.frame_elevation_z
    H = env.frame_height_z
    z1 = z0 + H
    segs = pol.radial_segments if lod == "lod1" else max(18, pol.radial_segments // 2)
    has_explicit_valves = bool(cor.valves) and bool(cor.suppress_legacy_bluff_when_valves_present)

    if cor.enable_axial_column:
        z_wh_top = env.datum_z + cor.wellhead_height
        z_gc_top = z_wh_top + cor.guide_cone_height
        z_neck_top = max(z_gc_top + 0.15, z0 + 0.04)
        z_top = z1 + cor.mandrel_protrusion_z

        prof = [
            (env.datum_z - max(0.0, env.embed_depth_m), cor.wellhead_radius),
            (z_wh_top, cor.wellhead_radius),
            (z_wh_top, cor.guide_cone_radius),
            (z_wh_top + 0.040, cor.guide_cone_radius),
            (z_gc_top, cor.neck_radius),
            (z_neck_top, cor.neck_radius),
            (z_neck_top, cor.mandrel_radius),
            (z_top, cor.mandrel_radius),
        ]
        ir.add_lathe("central_coaxial_column", "core", 0.0, 0.0, prof, segments=segs)
        ir.add_seabed_circle_cutout(0.0, 0.0, cor.wellhead_radius)
        ir.register_anchor("riser_top", (0.0, 0.0, z_top))

        # Suppress legacy `lower_master_valve_spool` placeholder box whenever explicit `core.valves` are configured (`P1-06`)!
        if env.frame_elevation_z > 1.10 and cor.lower_spool_box_width > 0.1 and not has_explicit_valves:
            z_spool = 0.5 * (z_gc_top + min(z0, z_gc_top + 0.80))
            ir.add_box(
                "lower_master_valve_spool", "core",
                0.0, 0.0, z_spool,
                cor.lower_spool_box_width, cor.lower_spool_box_width, cor.lower_spool_box_height,
            )

    cf = max(0.0, min(0.82, cor.core_blockage_ratio))
    if cf > 0.05 and cor.core_step_tiers >= 1:
        # When explicit valves are present, shrink inner manifold block so explicit valves/flanges/actuators remain exposed!
        eff_cf = (0.68 * cf) if has_explicit_valves else cf
        if cor.enable_axial_column:
            cz_p, sz_p = z0 + 0.36 * H, (0.42 * H if has_explicit_valves else 0.64 * H)
            cz_l, sz_l = z0 + 0.36 * H, 0.48 * H
            cz_r, sz_r = z0 + 0.34 * H, 0.44 * H
        else:
            sz_p = 0.68 * H
            cz_p = z0 + 0.5 * sz_p
            sz_l = 0.52 * H
            cz_l = z0 + 0.5 * sz_l
            sz_r = 0.48 * H
            cz_r = z0 + 0.5 * sz_r

        ir.add_box(
            "bluff_core_primary", "core",
            0.03 * W, -0.04 * D, cz_p,
            eff_cf * W, min(0.82, eff_cf + 0.08) * D, sz_p,
        )
        if lod == "lod1" and not has_explicit_valves and cor.core_step_tiers >= 2:
            x_left = -min(0.21 * W, 0.5 * cf * W + 0.06 * W)
            ir.add_box(
                "bluff_core_step_left", "core",
                x_left, -0.10 * D, cz_l,
                0.28 * W, 0.36 * D, sz_l,
            )
        if lod == "lod1" and not has_explicit_valves and cor.core_step_tiers >= 3:
            x_right = min(0.22 * W, 0.5 * cf * W + 0.08 * W)
            ir.add_box(
                "bluff_core_step_right", "core",
                x_right, 0.12 * D, cz_r,
                0.24 * W, 0.30 * D, sz_r,
            )

    for vlv in cor.valves:
        emit_valve_assembly_component(ir, env, vlv, pol, lod, connect_to_central_axis=cor.enable_axial_column)
    for flg in cor.flanges:
        emit_flange_component(ir, env, flg, pol, lod)


def wing_outer_port_face_xyz(env: EnvelopeParams, slot: WingSlotSpec) -> tuple:
    """Computes the exact physical outer port face center `(x, y, z)` for a `WingSlotSpec` across LODs (`P1-03`)."""
    dz = env.datum_z
    z_anc = dz + slot.anchor_z
    rad = math.radians(float(slot.azimuth_deg))
    ux, uy = math.cos(rad), math.sin(rad)
    tx, ty = -uy, ux
    out_face_r = slot.reach_m + 0.5 * slot.payload_size_m + (slot.flange_thickness_m if slot.include_end_flange else 0.0)
    return (
        round(ux * out_face_r + tx * slot.lateral_offset_m, 6),
        round(uy * out_face_r + ty * slot.lateral_offset_m, 6),
        round(z_anc, 6),
    )


def emit_cantilever_wing_component(
    ir: CSGSceneIR,
    env: EnvelopeParams,
    slot: WingSlotSpec,
    pol: CompilePolicyParams,
    lod: str,
    wing_index: int = 0,
) -> None:
    """
    Mounts a cantilevered wing arm + vertical hanger strut + end valve/connector payload
    at ANY continuous azimuth angle [0, 360) deg, terminating flush at `wing_outer_port_face_xyz`
    across BOTH LOD-1 and LOD-2 (`P1-03`).
    """
    dz = env.datum_z
    z_frame_bot = dz + env.frame_elevation_z
    z_anc = dz + slot.anchor_z
    az = float(slot.azimuth_deg)
    rad = math.radians(az)
    ux, uy = math.cos(rad), math.sin(rad)
    tx, ty = -uy, ux

    reach = slot.reach_m
    lat = slot.lateral_offset_m
    end_x = ux * reach + tx * lat
    end_y = uy * reach + ty * lat

    out_face_r = reach + 0.5 * slot.payload_size_m + (slot.flange_thickness_m if slot.include_end_flange else 0.0)

    if lod == "lod2":
        # Align LOD-2 wing bluff arm outer face flush at `out_face_r` and lateral `lat` so port_wing_{idx} sits on the exact boundary!
        arm_in2 = 0.08
        len_l2 = max(0.30, out_face_r - arm_in2)
        mid_r = arm_in2 + 0.5 * len_l2
        bx = ux * mid_r + tx * lat
        by = uy * mid_r + ty * lat
        ir.add_box(
            f"{slot.name}_lod2_bluff", "wing",
            bx, by, z_anc + 0.10,
            len_l2, max(0.40, slot.payload_size_m), 0.52,
            yaw_deg=az, pad_x=0.0,
        )
        if slot.arm_topology in ("single_with_hanger", "dual_truss") and z_frame_bot > z_anc + 0.25:
            h_st2 = (z_frame_bot + 0.055) - z_anc
            r_h2 = 0.56 * reach
            hx2 = ux * r_h2 + tx * lat
            hy2 = uy * r_h2 + ty * lat
            ir.add_box(
                f"{slot.name}_lod2_hanger", "wing",
                hx2, hy2, z_anc + 0.5 * h_st2, 0.16, 0.16, h_st2, yaw_deg=az,
            )
            tie_len = math.hypot(hx2, hy2) + 0.16
            tie_yaw = math.degrees(math.atan2(hy2, hx2))
            ir.add_box(
                f"{slot.name}_lod2_deck_tie", "wing",
                0.5 * hx2, 0.5 * hy2, z_frame_bot + 0.045, tie_len, 0.18, 0.10, yaw_deg=tie_yaw,
            )
        return

    arm_inner = 0.06
    arm_len = max(0.24, reach - arm_inner)
    arm_mid = arm_inner + 0.5 * arm_len
    ax = ux * arm_mid + tx * lat
    ay = uy * arm_mid + ty * lat
    ir.add_box(f"{slot.name}_arm_low", "wing", ax, ay, z_anc, arm_len, 0.20, 0.14, yaw_deg=az)

    if slot.arm_topology == "dual_truss":
        len2 = 0.88 * arm_len
        mid2 = arm_inner + 0.5 * len2
        ax2 = ux * mid2 + tx * (0.35 * lat)
        ay2 = uy * mid2 + ty * (0.35 * lat)
        ir.add_box(f"{slot.name}_arm_high", "wing", ax2, ay2, z_anc + 0.30, len2, 0.15, 0.12, yaw_deg=az)

    if slot.arm_topology in ("single_with_hanger", "dual_truss") and z_frame_bot > z_anc + 0.25:
        h_strut = (z_frame_bot + 0.045) - z_anc
        r_hng = 0.56 * reach
        hx = ux * r_hng + tx * lat
        hy = uy * r_hng + ty * lat
        ir.add_box(f"{slot.name}_hanger_strut", "wing", hx, hy, z_anc + 0.5 * h_strut, 0.12, 0.12, h_strut, yaw_deg=az)
        ir.add_box(f"{slot.name}_saddle", "wing", hx, hy, z_anc + 0.10, 0.26, 0.26, 0.22, yaw_deg=az)

    r_pod = 0.5 * slot.payload_size_m
    h_pod = slot.payload_height_m
    z_pod_bot = max(dz + 0.05, z_anc - 0.22)

    if slot.payload_kind == "choke_cylinder":
        prof = [
            (z_pod_bot, 0.28 * r_pod),
            (z_pod_bot + 0.13 * h_pod, r_pod),
            (z_pod_bot + 0.55 * h_pod, r_pod),
            (z_pod_bot + 0.55 * h_pod, 1.18 * r_pod),
            (z_pod_bot + 0.62 * h_pod, 1.18 * r_pod),
            (z_pod_bot + 0.62 * h_pod, 0.70 * r_pod),
            (z_pod_bot + 0.86 * h_pod, 0.70 * r_pod),
            (z_pod_bot + 0.86 * h_pod, 0.48 * r_pod),
            (z_pod_bot + h_pod, 0.48 * r_pod),
        ]
        ir.add_lathe(f"{slot.name}_choke_pod", "wing", end_x, end_y, prof, segments=max(20, pol.radial_segments - 4))
    elif slot.payload_kind == "tiein_hub":
        prof = [
            (z_pod_bot, r_pod),
            (z_pod_bot + 0.75 * h_pod, r_pod),
            (z_pod_bot + h_pod, 0.68 * r_pod),
        ]
        ir.add_lathe(f"{slot.name}_tiein_hub", "wing", end_x, end_y, prof, segments=24)
    else:
        w_box = slot.payload_size_m
        # Keep outer radial face flush (`pad_x=0.0` when no end flange) so port_wing_{idx} sits on the exact outer wall!
        px_pod = 2.0 * ir.overlap_margin_m if slot.include_end_flange else 0.0
        ir.add_box(
            f"{slot.name}_pod_main", "wing",
            end_x, end_y, z_anc + 0.10,
            w_box, 1.16 * w_box, 0.56 * h_pod,
            yaw_deg=az, pad_x=px_pod,
        )
        ir.add_box(
            f"{slot.name}_pod_top", "wing",
            end_x - 0.04 * ux, end_y - 0.04 * uy, z_anc + 0.36 * h_pod,
            0.74 * w_box, 0.82 * w_box, 0.32 * h_pod,
            yaw_deg=az,
        )

    if not slot.include_end_flange and slot.payload_kind in ("choke_cylinder", "tiein_hub"):
        # A tangent to a vertical cylinder cannot serve as a planar pipe end.
        # Place a short, plain outlet inside the existing radial envelope.
        r_mid = reach + 0.5 * r_pod
        ir.add_horiz_cylinder(
            f"{slot.name}_plain_outlet", "wing",
            ux * r_mid + tx * lat, uy * r_mid + ty * lat, z_anc,
            length_m=r_pod, radius_m=0.68 * r_pod,
            yaw_deg=az, z_bands=7, apply_axial_overlap=False,
        )

    if slot.include_end_flange:
        fl_r = slot.flange_radius_m
        fl_t = slot.flange_thickness_m
        neck_l = 0.08 + 0.30 * slot.payload_size_m + 0.5 * fl_t
        r_neck_mid = reach + 0.5 * slot.payload_size_m + 0.25 * fl_t - 0.5 * neck_l
        ir.add_horiz_cylinder(
            f"{slot.name}_outlet_neck", "wing",
            ux * r_neck_mid + tx * lat, uy * r_neck_mid + ty * lat, z_anc,
            length_m=neck_l, radius_m=0.68 * fl_r,
            yaw_deg=az, z_bands=7, apply_axial_overlap=False,
        )
        r_fl_mid = reach + 0.5 * slot.payload_size_m + 0.5 * fl_t
        # Exact flush outer face at `out_face_r = reach + 0.5*payload_size_m + fl_t`!
        ir.add_horiz_cylinder(
            f"{slot.name}_outlet_flange", "wing",
            ux * r_fl_mid + tx * lat, uy * r_fl_mid + ty * lat, z_anc,
            length_m=fl_t, radius_m=fl_r,
            yaw_deg=az, z_bands=9, apply_axial_overlap=False,
        )
