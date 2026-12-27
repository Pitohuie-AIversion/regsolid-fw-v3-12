"""
Built-in Modular Subsea Xmas Tree Scene Equipment Presets (9 Registered Archetypes) (`P0-01`, `P1-02`, `P1-03`, `P1-06`, `P1-07`):
1. DVXT                  : Dual/Single-Wing Vertical Subsea Xmas Tree (supports exposed explicit valves & flanges)
2. HXT                   : Low-Profile Mudmat-Mounted Horizontal Subsea Xmas Tree
3. WELLHEAD              : Subsea Conductor, High-Pressure Wellhead Housing & 4-Post Guide Base
4. MANIFOLD              : Multi-Slot Subsea Production Manifold (flush tie-in & header flanges aligned to ports)
5. UTA                   : Umbilical / Flying-Lead Termination Assembly (flush stab & drum nozzles)
6. PLEM                  : Pipeline End Manifold / Suction-Foundation Skid (flush export & tie-in flanges aligned to ports)
7. SPOOL_JUMPER          : Multi-Pipe Rigid Spool Jumper Bridge (supports physical port-to-port transition nozzles + collector headers)
8. FLOWLINE_SPOOL        : Seabed-Supported Flanged Tie-In Flowline Spool (multi-pipe 1..4, functional flange toggle, unequal-Z goosenecks)
9. SEABED_CABLE_CORRIDOR : Semi-Buried Subsea Umbilical / Cable Rock-Berm Corridor
"""
import math
import numpy as np
from .schema import (
    AssetControlSpec,
    EnvelopeParams,
    CantileverPanelSpec,
    FlangeSpec,
    ValveSpec,
    FrameTopologyParams,
    AxialCoreParams,
    WingSlotSpec,
    MudmatParams,
    CompilePolicyParams,
)
from .ir import CSGSceneIR, SemanticPortSpec
from .registry import ParametricAssetBase, register_asset
from .components import (
    emit_mudmat_component,
    emit_flange_component,
    horizontal_flange_outer_face_xyz,
    emit_valve_assembly_component,
    emit_hollow_cage_component,
    emit_axial_core_and_bluff_blocks,
    emit_cantilever_wing_component,
)


def _tiein_normal(cp, side: str, x_end: float, target, default: tuple) -> tuple:
    """Infer the horizontal end axis when callers omit a normal."""
    if target is None:
        return default
    dx, dy = float(target[0]) - x_end, float(target[1])
    length = math.hypot(dx, dy)
    if length <= 1e-4:
        raise ValueError(f"{side} tie-in needs a horizontal run to form an outlet")
    # Keep an explicitly declared axis for comparison to the compiled face.
    return tuple(cp.get(f"tiein_outward_normal_{side}_xyz", (dx / length, dy / length, 0.0)))


def _emit_tiein_transition_segment(
    ir: CSGSceneIR,
    tag: str,
    subsystem: str,
    p_trunk: tuple,
    p_port: tuple,
    pipe_d: float,
    host_flange_r: float,
    flange_t: float,
    enable_flange: bool,
    lod: str,
) -> None:
    """
    Emits a watertight single-shell 3D transition nozzle + elbow + flush mating flange connecting
    a pipeline's standoff trunk/collector `(x0, y0, z0)` to the exact target equipment port face
    `(x1, y1, z1)` along arbitrary horizontal orientation (`P0-01`).
    """
    x0, y0, z0 = float(p_trunk[0]), float(p_trunk[1]), float(p_trunk[2])
    x1, y1, z1 = float(p_port[0]), float(p_port[1]), float(p_port[2])

    # Optional vertical step at trunk end `(x0, y0, z0 -> z1)` if elevations differ
    if abs(z1 - z0) > 0.005:
        za, zb = min(z0, z1) - 0.5 * pipe_d, max(z0, z1) + 0.5 * pipe_d
        if lod == "lod3":
            ir.add_box(f"{tag}_z_riser_porous", "porous_domain", x0, y0, 0.5 * (za + zb), 1.45 * pipe_d, 1.45 * pipe_d, zb - za)
        else:
            ir.add_lathe(f"{tag}_z_riser", subsystem, x0, y0, [(za, 0.58 * pipe_d), (zb, 0.58 * pipe_d)], segments=20 if lod == "lod1" else 14)

    dx, dy = x1 - x0, y1 - y0
    dist_xy = math.hypot(dx, dy)
    if dist_xy <= 1e-4:
        raise ValueError(f"{tag} cannot form a horizontal mating face")
    ux, uy = dx / dist_xy, dy / dist_xy
    yaw = math.degrees(math.atan2(dy, dx))

    if lod == "lod3":
        # Porous tie-in stub reaching flush to `p_port` (`pad_x=0.0`, inward overlap at trunk end)
        ov_in = 0.25 * pipe_d
        L_p = dist_xy + ov_in
        cx_p = x1 - ux * (0.5 * L_p)
        cy_p = y1 - uy * (0.5 * L_p)
        w_p = max(1.45 * pipe_d, 2.0 * host_flange_r)
        ir.add_box(
            f"{tag}_tiein_porous", "porous_domain",
            cx_p, cy_p, z1,
            L_p, w_p, w_p,
            apply_overlap=False, yaw_deg=yaw,
        )
        return

    # Elbow weld boss at `(x0, y0, z1)`
    ir.add_lathe(
        f"{tag}_elbow_boss", subsystem, x0, y0,
        [(z1 - 0.58 * pipe_d, 0.62 * pipe_d), (z1 + 0.58 * pipe_d, 0.62 * pipe_d)],
        segments=20 if lod == "lod1" else 14,
    )

    fl_thk = max(0.045, flange_t) if enable_flange else 0.0
    nozzle_len = max(0.05, dist_xy - (0.5 * fl_thk if enable_flange else 0.0)) + 0.20 * pipe_d
    # Nozzle runs from slightly inside `(x0, y0)` out to `(x1 - 0.5*fl_thk*u)` (or flush to `x1` if un-flanged)
    end_nozzle_x = x1 - (0.5 * fl_thk * ux if enable_flange else 0.0)
    end_nozzle_y = y1 - (0.5 * fl_thk * uy if enable_flange else 0.0)
    cx_n = end_nozzle_x - 0.5 * nozzle_len * ux
    cy_n = end_nozzle_y - 0.5 * nozzle_len * uy
    ir.add_horiz_cylinder(
        f"{tag}_tiein_nozzle", subsystem,
        cx_n, cy_n, z1,
        length_m=nozzle_len,
        radius_m=0.52 * pipe_d,
        yaw_deg=yaw,
        z_bands=9 if lod == "lod1" else 5,
        apply_axial_overlap=False,
    )

    if enable_flange:
        # Mating flange collar targeting `(x1, y1, z1)`
        cx_f = x1 - 0.5 * fl_thk * ux
        cy_f = y1 - 0.5 * fl_thk * uy
        ir.add_horiz_cylinder(
            f"{tag}_mating_flange", subsystem,
            cx_f, cy_f, z1,
            length_m=fl_thk,
            radius_m=max(host_flange_r, 0.72 * pipe_d),
            yaw_deg=yaw,
            z_bands=9 if lod == "lod1" else 5,
            apply_axial_overlap=False,
        )


@register_asset("DVXT")
class VerticalXmasTreeAsset(ParametricAssetBase):
    """Vertical Subsea Xmas Tree driven by `AssetControlSpec` (standard or explicit exposed valves/flanges)."""

    def assemble_lod1_or_lod2(self, ir: CSGSceneIR, lod: str) -> None:
        s = self.spec
        emit_mudmat_component(ir, s.envelope, s.mudmat)
        emit_hollow_cage_component(ir, s.envelope, s.frame, lod, has_axial_column=s.core.enable_axial_column, mudmat=s.mudmat)
        emit_axial_core_and_bluff_blocks(ir, s.envelope, s.core, s.policy, lod)
        for idx, slot in enumerate(s.wings):
            emit_cantilever_wing_component(ir, s.envelope, slot, s.policy, lod, wing_index=idx)

    @staticmethod
    def default_spec(asset_id: str = "DVXT_STD_01") -> AssetControlSpec:
        return AssetControlSpec(
            asset_kind="DVXT",
            asset_id=asset_id,
            envelope=EnvelopeParams(span_x=2.12, span_y=1.76, frame_elevation_z=1.84, frame_height_z=1.22),
            frame=FrameTopologyParams(
                beam_width=0.095,
                bays_x=3,
                bays_y=1,
                roof_coverage=0.88,
                roof_notch="BL",
                side_shields={"+x": 0.76, "-x": 0.0, "+y": 0.0, "-y": 0.52},
                cantilever_panels=[CantileverPanelSpec(face="-x", outward_offset_m=0.14, width_ratio=0.44, height_ratio=0.62)],
            ),
            core=AxialCoreParams(
                enable_axial_column=True,
                wellhead_radius=0.24,
                guide_cone_radius=0.48,
                mandrel_radius=0.195,
                mandrel_protrusion_z=0.427,
                core_blockage_ratio=0.43,
                core_step_tiers=3,
            ),
            wings=[
                WingSlotSpec(
                    name="left_choke_wing",
                    azimuth_deg=180.0,
                    anchor_z=1.10,
                    lateral_offset_m=0.14,
                    reach_m=1.15,
                    arm_topology="single_with_hanger",
                    payload_kind="choke_cylinder",
                    payload_size_m=0.39,
                    payload_height_m=1.10,
                ),
                WingSlotSpec(
                    name="right_connector_wing",
                    azimuth_deg=0.0,
                    anchor_z=1.06,
                    lateral_offset_m=-0.06,
                    reach_m=1.104,
                    arm_topology="dual_truss",
                    payload_kind="connector_box",
                    payload_size_m=0.38,
                    payload_height_m=0.68,
                ),
            ],
            policy=CompilePolicyParams(lod="lod1", seabed_patch_size_m=6.0),
        )

    @staticmethod
    def detailed_tree_spec(asset_id: str = "DVXT_DETAILED_01") -> AssetControlSpec:
        """
        High-detail parametric Vertical Xmas Tree equipped with exposed API 6BX wellhead/tree-cap
        flanges, Lower/Upper Master Valves (LMV/UMV), Swab Valve (SV), Production Ball Wing Valve (PWV),
        and Annulus Choke/Gate Wing Valve (AWV) with hydraulic actuators and flanged wing outlets (`P1-06`).
        """
        sp = VerticalXmasTreeAsset.default_spec(asset_id)
        sp.core.core_blockage_ratio = 0.24
        sp.core.core_step_tiers = 1
        sp.core.suppress_legacy_bluff_when_valves_present = True
        sp.core.valves = [
            ValveSpec(
                name="lower_master_valve",
                valve_kind="gate",
                cx_m=0.0, cy_m=0.0, cz_m=1.18,
                body_width_m=0.48, body_height_m=0.34,
                actuator_dir="+y", actuator_length_m=0.42, actuator_radius_m=0.135,
                flange_outer_radius_m=0.28, flange_thickness_m=0.055,
            ),
            ValveSpec(
                name="upper_master_valve",
                valve_kind="gate",
                cx_m=0.0, cy_m=0.0, cz_m=1.62,
                body_width_m=0.46, body_height_m=0.32,
                actuator_dir="-y", actuator_length_m=0.40, actuator_radius_m=0.13,
                flange_outer_radius_m=0.27, flange_thickness_m=0.052,
            ),
            ValveSpec(
                name="swab_valve",
                valve_kind="gate",
                cx_m=0.0, cy_m=0.0, cz_m=2.62,
                body_width_m=0.40, body_height_m=0.30,
                actuator_dir="+y", actuator_length_m=0.36, actuator_radius_m=0.115,
                flange_outer_radius_m=0.24, flange_thickness_m=0.050,
            ),
            ValveSpec(
                name="production_wing_valve",
                valve_kind="ball",
                cx_m=0.56, cy_m=-0.06, cz_m=2.22,
                body_width_m=0.38, body_height_m=0.34,
                actuator_dir="+z", actuator_length_m=0.40, actuator_radius_m=0.115,
                flange_outer_radius_m=0.22, flange_thickness_m=0.048,
            ),
            ValveSpec(
                name="annulus_wing_valve",
                valve_kind="choke",
                cx_m=-0.54, cy_m=0.12, cz_m=2.22,
                body_width_m=0.36, body_height_m=0.32,
                actuator_dir="+z", actuator_length_m=0.36, actuator_radius_m=0.105,
                flange_outer_radius_m=0.21, flange_thickness_m=0.048,
            ),
        ]
        sp.core.flanges = [
            FlangeSpec(
                name="wellhead_lockdown_flange",
                orientation="vertical",
                cx_m=0.0, cy_m=0.0, cz_m=0.44,
                outer_radius_m=0.36, neck_radius_m=0.24,
                ring_thickness_m=0.085, hub_length_m=0.090,
            ),
            FlangeSpec(
                name="tree_cap_hub_flange",
                orientation="vertical",
                cx_m=0.0, cy_m=0.0, cz_m=3.32,
                outer_radius_m=0.29, neck_radius_m=0.195,
                ring_thickness_m=0.075, hub_length_m=0.070,
            ),
        ]
        for w in sp.wings:
            w.include_end_flange = True
            w.flange_radius_m = 0.22
            w.flange_thickness_m = 0.060
        return sp


@register_asset("HXT")
class HorizontalXmasTreeAsset(ParametricAssetBase):
    """Low-Profile Mudmat-Seated Horizontal Subsea Xmas Tree with lateral tie-in flange ports."""

    def register_semantic_ports(self, ir: CSGSceneIR) -> None:
        super().register_semantic_ports(ir)
        s = self.spec
        env = s.envelope
        zm = env.datum_z + (s.mudmat.thickness_z if s.mudmat.enable_mudmat else 0.16)
        if not s.wings:
            is_lod3 = ir.lod == "lod3"
            lod_off = (s.mudmat.margin_x if (is_lod3 and s.mudmat.enable_mudmat) else 0.0)
            for pid, sgn in [("port_lateral_west", -1.0), ("port_lateral_east", 1.0)]:
                ir.register_port(SemanticPortSpec(
                    port_id=pid,
                    owner_unit_id=s.asset_id,
                    face_center_xyz_m=(sgn * 0.5 * env.span_x, 0.0, zm + 0.44 * env.frame_height_z),
                    outward_normal_xyz=(sgn, 0.0, 0.0),
                    axis_dir_xyz=(sgn, 0.0, 0.0),
                    nominal_bore_m=0.22,
                    flange_outer_radius_m=0.22,
                    port_kind="wing_hub",
                    compatible_kinds=["pipeline_end", "manifold_tiein", "plem_tiein", "wing_hub"],
                    is_virtual_lod_proxy=is_lod3,
                    lod_boundary_offset_m=lod_off,
                    applicable_lod_note="LOD3 porous envelope includes mudmat margin_x" if is_lod3 else "Lateral outlet face",
                ))

    def assemble_lod1_or_lod2(self, ir: CSGSceneIR, lod: str) -> None:
        s = self.spec
        emit_mudmat_component(ir, s.envelope, s.mudmat)
        emit_hollow_cage_component(ir, s.envelope, s.frame, lod, has_axial_column=s.core.enable_axial_column, mudmat=s.mudmat)
        emit_axial_core_and_bluff_blocks(ir, s.envelope, s.core, s.policy, lod)
        for idx, slot in enumerate(s.wings):
            emit_cantilever_wing_component(ir, s.envelope, slot, s.policy, lod, wing_index=idx)
        if not s.wings:
            # The cage shield sits inside the equipment envelope. Give the two
            # lateral ports actual planar end faces even when the shield is off.
            env = s.envelope
            zm = env.datum_z + (s.mudmat.thickness_z if s.mudmat.enable_mudmat else 0.16)
            z = zm + 0.44 * env.frame_height_z
            bands = 9 if lod == "lod1" else 5
            ir.add_horiz_cylinder("lateral_header", "core", 0.0, 0.0, z,
                                  length_m=env.span_x, radius_m=0.13, z_bands=bands)
            for side, sgn in (("west", -1.0), ("east", 1.0)):
                ir.add_horiz_cylinder(
                    f"lateral_flange_{side}", "wing", sgn * (0.5 * env.span_x - 0.03), 0.0, z,
                    length_m=0.06, radius_m=0.22, yaw_deg=180.0 if sgn < 0 else 0.0, z_bands=bands,
                )

    @staticmethod
    def default_spec(asset_id: str = "HXT_COMPACT_01") -> AssetControlSpec:
        return AssetControlSpec(
            asset_kind="HXT",
            asset_id=asset_id,
            envelope=EnvelopeParams(span_x=2.65, span_y=2.30, frame_elevation_z=0.16, frame_height_z=2.05),
            frame=FrameTopologyParams(
                beam_width=0.11,
                bays_x=2,
                bays_y=2,
                floor_cross_bearers=False,
                roof_coverage=0.74,
                roof_notch="center_slot",
                side_shields={"+x": 0.65, "-x": 0.65, "+y": 0.0, "-y": 0.45},
                cantilever_panels=[CantileverPanelSpec(face="+y", outward_offset_m=0.12, width_ratio=0.48, height_ratio=0.52, shift_along_face=0.0)],
            ),
            core=AxialCoreParams(
                enable_axial_column=True,
                wellhead_radius=0.26,
                wellhead_height=0.20,
                guide_cone_radius=0.46,
                guide_cone_height=0.22,
                neck_radius=0.34,
                lower_spool_box_width=0.0,
                mandrel_radius=0.24,
                mandrel_protrusion_z=0.32,
                core_blockage_ratio=0.52,
                core_step_tiers=2,
            ),
            mudmat=MudmatParams(enable_mudmat=True, thickness_z=0.16, margin_x=0.12, margin_y=0.12),
            policy=CompilePolicyParams(lod="lod1", seabed_patch_size_m=6.5, forchheimer_c2_inv_m=[0.90, 0.88, 1.18]),
        )


@register_asset("WELLHEAD")
class SubseaWellheadAsset(ParametricAssetBase):
    """Standalone Parametric Subsea Conductor, High-Pressure Wellhead Housing & 4-Post Permanent Guide Base (PGB)."""

    def register_semantic_ports(self, ir: CSGSceneIR) -> None:
        super().register_semantic_ports(ir)
        dz = self.spec.envelope.datum_z
        z_top = dz + self.spec.envelope.frame_elevation_z + self.spec.envelope.frame_height_z + self.spec.core.mandrel_protrusion_z
        ir.register_port(SemanticPortSpec(
            port_id="port_wellhead_top",
            owner_unit_id=self.spec.asset_id,
            face_center_xyz_m=(0.0, 0.0, z_top),
            outward_normal_xyz=(0.0, 0.0, 1.0),
            axis_dir_xyz=(0.0, 0.0, 1.0),
            nominal_bore_m=round(1.5 * self.spec.core.mandrel_radius, 4),
            flange_outer_radius_m=0.36,
            port_kind="wellhead_top",
            compatible_kinds=["wellhead_base", "vertical_mandrel_hub", "api_flange_hub"],
            is_virtual_lod_proxy=(ir.lod == "lod3"),
        ))

    def assemble_lod1_or_lod2(self, ir: CSGSceneIR, lod: str) -> None:
        s = self.spec
        env = s.envelope
        dz = env.datum_z
        emb = max(0.0, env.embed_depth_m)
        cp = s.custom_params
        segs = s.policy.radial_segments if lod == "lod1" else 16

        emit_mudmat_component(ir, env, s.mudmat)

        r_cond = s.core.wellhead_radius
        r_hp = s.core.neck_radius
        r_hub = s.core.mandrel_radius
        z_top = dz + env.frame_elevation_z + env.frame_height_z + s.core.mandrel_protrusion_z

        prof = [
            (dz - emb, r_cond),
            (dz + s.core.wellhead_height, r_cond),
            (dz + s.core.wellhead_height, s.core.guide_cone_radius),
            (dz + s.core.wellhead_height + 0.05, s.core.guide_cone_radius),
            (dz + s.core.wellhead_height + s.core.guide_cone_height, r_hp),
            (z_top - 0.22, r_hp),
            (z_top - 0.16, r_hub),
            (z_top, r_hub),
        ]
        ir.add_lathe("wellhead_hp_conductor_column", "core", 0.0, 0.0, prof, segments=segs)
        if not s.mudmat.enable_mudmat:
            ir.add_seabed_circle_cutout(0.0, 0.0, r_cond)

        pgb_span_x = env.span_x
        pgb_span_y = env.span_y
        pgb_deck_z = dz + max(0.24, env.frame_elevation_z)
        beam_h = 0.14
        post_r = float(cp.get("guide_post_radius_m", 0.09))
        post_h = float(cp.get("guide_post_height_m", env.frame_height_z))

        ir.add_box("pgb_cross_beam_x", "frame", 0.0, 0.0, pgb_deck_z, pgb_span_x, 2.4 * post_r, beam_h)
        ir.add_box("pgb_cross_beam_y", "frame", 0.0, 0.0, pgb_deck_z, 2.4 * post_r, pgb_span_y, beam_h)
        ring_w = 2.0 * post_r
        px_h = 0.5 * pgb_span_x - post_r
        py_h = 0.5 * pgb_span_y - post_r
        ir.add_box("pgb_ring_n", "frame", 0.0, py_h, pgb_deck_z, pgb_span_x, ring_w, beam_h)
        ir.add_box("pgb_ring_s", "frame", 0.0, -py_h, pgb_deck_z, pgb_span_x, ring_w, beam_h)
        ir.add_box("pgb_ring_e", "frame", px_h, 0.0, pgb_deck_z, ring_w, pgb_span_y, beam_h)
        ir.add_box("pgb_ring_w", "frame", -px_h, 0.0, pgb_deck_z, ring_w, pgb_span_y, beam_h)

        for idx, (gx, gy) in enumerate([(-px_h, -py_h), (-px_h, py_h), (px_h, -py_h), (px_h, py_h)]):
            if lod == "lod1":
                z_p0 = pgb_deck_z - 0.5 * beam_h
                z_p1 = pgb_deck_z + post_h
                ir.add_lathe(
                    f"pgb_guide_post_{idx}", "frame", gx, gy,
                    [
                        (z_p0, post_r),
                        (z_p1 - 0.16, post_r),
                        (z_p1 - 0.12, 1.35 * post_r),
                        (z_p1, 0.45 * post_r),
                    ],
                    segments=18,
                )
            else:
                ir.add_box(
                    f"pgb_guide_post_l2_{idx}", "frame",
                    gx, gy, pgb_deck_z + 0.5 * post_h,
                    1.85 * post_r, 1.85 * post_r, post_h + beam_h,
                )

        for flg in s.core.flanges:
            emit_flange_component(ir, env, flg, s.policy, lod)
        for vlv in s.core.valves:
            emit_valve_assembly_component(ir, env, vlv, s.policy, lod, connect_to_central_axis=True)

    @staticmethod
    def default_spec(asset_id: str = "WELLHEAD_PGB_01") -> AssetControlSpec:
        return AssetControlSpec(
            asset_kind="WELLHEAD",
            asset_id=asset_id,
            envelope=EnvelopeParams(span_x=1.86, span_y=1.86, frame_elevation_z=0.28, frame_height_z=1.18),
            frame=FrameTopologyParams(enable_frame=False),
            core=AxialCoreParams(
                enable_axial_column=True,
                wellhead_radius=0.26,
                wellhead_height=0.48,
                guide_cone_radius=0.46,
                guide_cone_height=0.22,
                neck_radius=0.27,
                lower_spool_box_width=0.0,
                mandrel_radius=0.24,
                mandrel_protrusion_z=0.22,
                core_blockage_ratio=0.0,
                core_step_tiers=0,
                flanges=[
                    FlangeSpec(
                        name="api_6bx_wellhead_top",
                        orientation="vertical",
                        cx_m=0.0, cy_m=0.0, cz_m=1.56,
                        outer_radius_m=0.36, neck_radius_m=0.24,
                        ring_thickness_m=0.090, hub_length_m=0.080,
                    )
                ],
            ),
            mudmat=MudmatParams(enable_mudmat=False),
            policy=CompilePolicyParams(lod="lod1", seabed_patch_size_m=5.0, forchheimer_c2_inv_m=[0.62, 0.62, 0.88]),
            custom_params={"guide_post_radius_m": 0.09, "guide_post_height_m": 1.18},
        )


@register_asset("MANIFOLD")
class SubseaManifoldAsset(ParametricAssetBase):
    """
    Multi-Bay Subsea Production Manifold with Physical Horizontal Tie-In Branch Nozzles &
    West/East Export Header Flanges extending flush to the outer manifold porch (`P1-03`).
    """

    def register_semantic_ports(self, ir: CSGSceneIR) -> None:
        super().register_semantic_ports(ir)
        s = self.spec
        env = s.envelope
        zm = env.datum_z + (s.mudmat.thickness_z if s.mudmat.enable_mudmat else 0.16)
        H = env.frame_height_z
        n_bays = max(2, s.frame.bays_x)
        is_lod3 = ir.lod == "lod3"
        for bi, bx in enumerate(np.linspace(-0.34 * env.span_x, 0.34 * env.span_x, n_bays)):
            ir.register_port(SemanticPortSpec(
                port_id=f"port_tiein_{bi}",
                owner_unit_id=s.asset_id,
                face_center_xyz_m=(float(bx), -0.5 * env.span_y, zm + 0.48 * H),
                outward_normal_xyz=(0.0, -1.0, 0.0),
                axis_dir_xyz=(0.0, -1.0, 0.0),
                nominal_bore_m=0.22,
                flange_outer_radius_m=0.21,
                port_kind="manifold_tiein",
                compatible_kinds=["pipeline_end", "wing_hub", "manifold_tiein", "plem_tiein"],
                is_virtual_lod_proxy=is_lod3,
                lod_boundary_offset_m=0.0,
                applicable_lod_note="Flush lateral porch tie-in nozzle/flange across LOD1/2/3",
            ))
        for pid, sgn in [("port_header_west", -1.0), ("port_header_east", 1.0)]:
            ir.register_port(SemanticPortSpec(
                port_id=pid,
                owner_unit_id=s.asset_id,
                face_center_xyz_m=(sgn * 0.5 * env.span_x, 0.0, zm + 0.34 * H),
                outward_normal_xyz=(sgn, 0.0, 0.0),
                axis_dir_xyz=(sgn, 0.0, 0.0),
                nominal_bore_m=0.26,
                flange_outer_radius_m=0.25,
                port_kind="header_export",
                compatible_kinds=["pipeline_end", "header_export", "plem_tiein"],
                is_virtual_lod_proxy=is_lod3,
                lod_boundary_offset_m=0.0,
                applicable_lod_note="Flush export header flange face across LOD1/2/3",
            ))

    def assemble_lod1_or_lod2(self, ir: CSGSceneIR, lod: str) -> None:
        s = self.spec
        env = s.envelope
        zm = env.datum_z + (s.mudmat.thickness_z if s.mudmat.enable_mudmat else 0.16)
        H = env.frame_height_z
        emit_mudmat_component(ir, env, s.mudmat)
        emit_hollow_cage_component(ir, env, s.frame, lod, has_axial_column=s.core.enable_axial_column, mudmat=s.mudmat)
        emit_axial_core_and_bluff_blocks(ir, env, s.core, s.policy, lod)

        n_bays = max(2, s.frame.bays_x)
        z_tie = zm + 0.48 * H
        z_hdr = zm + 0.34 * H
        zb = 9 if lod == "lod1" else 5
        fl_t = 0.065

        # Physical tie-in porch branch nozzles + flush mating flanges at y = -0.5 * span_y in BOTH LOD-1 and LOD-2 (`P1-03`)!
        y_inner = -0.06 * env.span_y
        y_outer = -0.5 * env.span_y
        noz_len = abs(y_outer - y_inner) - 0.5 * fl_t
        # The outer branches are beyond the core width, and LOD2 omits
        # stanchions. Carry every branch back into one supported cross-header.
        ir.add_horiz_cylinder(
            "tiein_branch_header", "core", 0.0, y_inner, z_tie,
            length_m=0.68 * env.span_x + 0.26, radius_m=0.15, z_bands=zb,
        )
        for bi, bx in enumerate(np.linspace(-0.34 * env.span_x, 0.34 * env.span_x, n_bays)):
            xv = float(bx)
            if lod == "lod1":
                bay_h = 0.62 * H
                ir.add_box(
                    f"branch_valve_bay_{bi}", "core",
                    xv, 0.25 * env.span_y, zm + 0.5 * bay_h,
                    0.55 * env.span_x / n_bays, 0.26 * env.span_y, bay_h,
                )
                ir.add_lathe(
                    f"tiein_porch_stanchion_{bi}", "wing",
                    xv, -0.34 * env.span_y,
                    [(zm - 0.005, 0.15), (z_tie, 0.15)],
                    segments=20,
                )
            ir.add_horiz_cylinder(
                f"tiein_branch_nozzle_{bi}", "wing",
                xv, y_inner - 0.5 * noz_len, z_tie,
                length_m=noz_len, radius_m=0.13, yaw_deg=270.0, z_bands=zb, apply_axial_overlap=False,
            )
            ir.add_horiz_cylinder(
                f"tiein_porch_flange_{bi}", "wing",
                xv, y_outer + 0.5 * fl_t, z_tie,
                length_m=fl_t, radius_m=0.21, yaw_deg=270.0, z_bands=zb, apply_axial_overlap=False,
            )

        # Physical West & East export header nozzles + flush mating flanges at x = +-0.5 * span_x!
        hdr_len = 0.32 * env.span_x
        for side_nm, sgn, ayaw in [("west", -1.0, 180.0), ("east", 1.0, 0.0)]:
            x_face = sgn * 0.5 * env.span_x
            ir.add_horiz_cylinder(
                f"header_nozzle_{side_nm}", "core",
                x_face - sgn * (0.5 * hdr_len + 0.5 * fl_t), 0.0, z_hdr,
                length_m=hdr_len, radius_m=0.16, yaw_deg=ayaw, z_bands=zb, apply_axial_overlap=False,
            )
            ir.add_horiz_cylinder(
                f"header_flange_{side_nm}", "wing",
                x_face - sgn * 0.5 * fl_t, 0.0, z_hdr,
                length_m=fl_t, radius_m=0.25, yaw_deg=ayaw, z_bands=zb, apply_axial_overlap=False,
            )

    @staticmethod
    def default_spec(asset_id: str = "MANIFOLD_4S_01", bays: int = 4) -> AssetControlSpec:
        return AssetControlSpec(
            asset_kind="MANIFOLD",
            asset_id=asset_id,
            envelope=EnvelopeParams(span_x=5.20, span_y=3.40, frame_elevation_z=0.16, frame_height_z=2.49),
            frame=FrameTopologyParams(
                beam_width=0.14,
                bays_x=bays,
                bays_y=1,
                floor_cross_bearers=False,
                panel_thickness=0.06,
                roof_coverage=0.84,
                roof_notch="center_slot",
                side_shields={"+x": 0.55, "-x": 0.55, "+y": 0.0, "-y": 0.0},
            ),
            core=AxialCoreParams(
                enable_axial_column=False,
                core_blockage_ratio=0.52,
                core_step_tiers=1,
            ),
            mudmat=MudmatParams(enable_mudmat=True, thickness_z=0.16, margin_x=0.0, margin_y=0.0),
            policy=CompilePolicyParams(lod="lod1", seabed_patch_size_m=9.0, forchheimer_c2_inv_m=[0.76, 0.92, 1.24]),
        )


@register_asset("UTA")
class TerminationAssemblyAsset(ParametricAssetBase):
    """Umbilical / Flying-Lead Termination Assembly with Bend Drum & Flush Stab Nozzles."""

    def register_semantic_ports(self, ir: CSGSceneIR) -> None:
        super().register_semantic_ports(ir)
        s = self.spec
        env = s.envelope
        zm = env.datum_z + (s.mudmat.thickness_z if s.mudmat.enable_mudmat else 0.14)
        H = env.frame_height_z
        is_lod3 = ir.lod == "lod3"
        ir.register_port(SemanticPortSpec(
            port_id="port_umbilical_drum",
            owner_unit_id=s.asset_id,
            face_center_xyz_m=(-0.5 * env.span_x, 0.0, zm + 0.55 * H),
            outward_normal_xyz=(-1.0, 0.0, 0.0),
            axis_dir_xyz=(-1.0, 0.0, 0.0),
            nominal_bore_m=0.20,
            flange_outer_radius_m=0.20,
            port_kind="umbilical_stab",
            compatible_kinds=["umbilical_stab", "pipeline_end", "cable_corridor_end"],
            is_virtual_lod_proxy=is_lod3,
        ))
        ir.register_port(SemanticPortSpec(
            port_id="port_stab_bank",
            owner_unit_id=s.asset_id,
            face_center_xyz_m=(0.5 * env.span_x, 0.0, zm + 0.32 * H),
            outward_normal_xyz=(1.0, 0.0, 0.0),
            axis_dir_xyz=(1.0, 0.0, 0.0),
            nominal_bore_m=0.18,
            flange_outer_radius_m=0.18,
            port_kind="umbilical_stab",
            compatible_kinds=["umbilical_stab", "pipeline_end", "manifold_tiein", "wing_hub"],
            is_virtual_lod_proxy=is_lod3,
        ))

    def assemble_lod1_or_lod2(self, ir: CSGSceneIR, lod: str) -> None:
        s = self.spec
        env = s.envelope
        zm = env.datum_z + (s.mudmat.thickness_z if s.mudmat.enable_mudmat else 0.14)
        H = env.frame_height_z
        emit_mudmat_component(ir, env, s.mudmat)
        emit_hollow_cage_component(ir, env, s.frame, lod, has_axial_column=s.core.enable_axial_column, mudmat=s.mudmat)
        emit_axial_core_and_bluff_blocks(ir, env, s.core, s.policy, lod)

        zb = 7 if lod == "lod1" else 5
        ir.add_horiz_cylinder(
            "umbilical_west_bellmouth", "wing",
            -0.34 * env.span_x, 0.0, zm + 0.55 * H,
            length_m=0.32 * env.span_x, radius_m=0.18, yaw_deg=180.0, z_bands=zb, apply_axial_overlap=False,
        )
        ir.add_horiz_cylinder(
            "stab_east_coupler", "wing",
            0.36 * env.span_x, 0.0, zm + 0.32 * H,
            length_m=0.28 * env.span_x, radius_m=0.16, yaw_deg=0.0, z_bands=zb, apply_axial_overlap=False,
        )

        if lod == "lod1":
            drum_r = float(s.custom_params.get("drum_radius_m", 0.34))
            ir.add_lathe(
                "umbilical_gooseneck_drum", "core",
                -0.26 * env.span_x, 0.0,
                [(zm - 0.005, drum_r), (zm + 0.62 * H, drum_r), (zm + 0.78 * H, 0.55 * drum_r)],
                segments=28,
            )
            stab_h = 0.52 * H
            ir.add_box(
                "stab_receptacle_bank", "core",
                0.34 * env.span_x, 0.0, zm + 0.5 * stab_h,
                0.16 * env.span_x, 0.60 * env.span_y, stab_h,
            )

    @staticmethod
    def default_spec(asset_id: str = "UTA_PLET_01") -> AssetControlSpec:
        return AssetControlSpec(
            asset_kind="UTA",
            asset_id=asset_id,
            envelope=EnvelopeParams(span_x=3.80, span_y=2.20, frame_elevation_z=0.14, frame_height_z=1.96),
            frame=FrameTopologyParams(
                beam_width=0.10,
                bays_x=1,
                bays_y=1,
                floor_cross_bearers=False,
                roof_coverage=0.0,
                roof_notch="none",
                side_shields={"+x": 0.0, "-x": 0.0, "+y": 0.0, "-y": 0.0},
            ),
            core=AxialCoreParams(
                enable_axial_column=False,
                core_blockage_ratio=0.46,
                core_step_tiers=1,
            ),
            mudmat=MudmatParams(enable_mudmat=True, thickness_z=0.14),
            policy=CompilePolicyParams(lod="lod1", seabed_patch_size_m=6.5, forchheimer_c2_inv_m=[0.68, 0.81, 1.08]),
            custom_params={"drum_radius_m": 0.34},
        )


@register_asset("PLEM")
class PipelineEndManifoldAsset(ParametricAssetBase):
    """
    Pipeline End Manifold / Suction-Foundation Skid with Exact Flush Export Header Flanges
    (`port_export_west`, `port_export_east`) and Lateral Tie-In Flange (`port_tiein_0`) (`P1-03`).
    """

    def _plem_outlets(self):
        """Use the same named faces for the routing aliases and the IR rings."""
        env = self.spec.envelope
        dz = env.datum_z
        by_name = {f.name: f for f in self.spec.core.flanges}
        for port_id, name, point, yaw, radius, bore in (
            ("port_tiein_0", "tiein_south_flange", (0.0, -0.5 * env.span_y, dz + 0.68), 270.0, 0.22, 0.22),
            ("port_export_west", "export_west_flange", (-0.5 * env.span_x, 0.0, dz + 0.56), 180.0, 0.25, 0.26),
            ("port_export_east", "export_east_flange", (0.5 * env.span_x, 0.0, dz + 0.56), 0.0, 0.25, 0.26),
        ):
            flange = by_name.get(name)
            if flange is not None:
                if flange.orientation != "horizontal":
                    raise ValueError(f"PLEM {name} must use a horizontal outlet")
                point = horizontal_flange_outer_face_xyz(env, flange)
                yaw = flange.yaw_deg
                radius = flange.outer_radius_m
                bore = round(1.5 * flange.neck_radius_m, 4)
            yield port_id, flange, point, yaw, radius, bore

    def register_semantic_ports(self, ir: CSGSceneIR) -> None:
        super().register_semantic_ports(ir)
        s = self.spec
        is_lod3 = ir.lod == "lod3"
        for pid, flange, point, yaw, radius, bore in self._plem_outlets():
            angle = math.radians(yaw)
            normal = (math.cos(angle), math.sin(angle), 0.0)
            tiein = pid == "port_tiein_0"
            # The upper porous body follows the frame. Only the low skirt
            # extends by the mudmat margins. Never use this offset as a waiver.
            offset = 0.0
            if is_lod3:
                hx, hy = 0.5 * s.envelope.span_x, 0.5 * s.envelope.span_y
                if s.mudmat.enable_mudmat and point[2] <= s.envelope.datum_z + s.mudmat.thickness_z + ir.overlap_margin_m:
                    hx += s.mudmat.margin_x
                    hy += s.mudmat.margin_y
                offset = abs(min((math.copysign(h, n) - c) / n
                                 for c, n, h in zip(point, normal, (hx, hy)) if abs(n) > 1e-10))
            if flange is not None:
                # The generic flange name and PLEM alias describe one port.
                direct = ir.ports[f"port_flange_{flange.name}"]
                direct.nominal_bore_m = bore
                direct.lod_boundary_offset_m = offset
            ir.register_port(SemanticPortSpec(
                port_id=pid,
                owner_unit_id=s.asset_id,
                face_center_xyz_m=point,
                outward_normal_xyz=normal,
                axis_dir_xyz=normal,
                nominal_bore_m=bore,
                flange_outer_radius_m=radius,
                port_kind="plem_tiein" if tiein else "header_export",
                compatible_kinds=(["pipeline_end", "wing_hub", "manifold_tiein", "header_export", "plem_tiein"]
                                  if tiein else ["pipeline_end", "header_export", "manifold_tiein"]),
                is_virtual_lod_proxy=is_lod3,
                lod_boundary_offset_m=offset,
                applicable_lod_note="Porous routing proxy" if is_lod3 else "PLEM outlet face",
            ))

    def assemble_lod3_porous(self, ir: CSGSceneIR) -> None:
        """
        Keep LOD-3 porous main body flush with the frame/flange span (`span_x x span_y`),
        with the lower mudmat porous skirt (`span_x + 2*margin_x`, `thickness_z`) beneath `z = datum_z + thickness_z`!
        `port_export_west/east` are virtual placement references at LOD-3.
        """
        s = self.spec
        env = s.envelope
        dz = env.datum_z
        emb = max(0.0, env.embed_depth_m)
        zm = dz + (s.mudmat.thickness_z if s.mudmat.enable_mudmat else 0.16)
        z_top = dz + env.frame_elevation_z + env.frame_height_z
        if s.mudmat.enable_mudmat:
            mx, my = s.mudmat.margin_x, s.mudmat.margin_y
            sz_m = s.mudmat.thickness_z + emb + ir.overlap_margin_m
            ir.add_box(
                "lod3_plem_mudmat_porous", "porous_domain",
                0.0, 0.0, (dz - emb) + 0.5 * sz_m,
                env.span_x + 2.0 * mx, env.span_y + 2.0 * my, sz_m,
                apply_overlap=False,
            )
            ir.add_seabed_rect_cutout(0.0, 0.0, env.span_x + 2.0 * mx, env.span_y + 2.0 * my)
        up_h = z_top - zm
        ir.add_box(
            "lod3_plem_upper_porous", "porous_domain",
            0.0, 0.0, zm + 0.5 * up_h,
            env.span_x, env.span_y, up_h,
            apply_overlap=False,
        )

    def assemble_lod1_or_lod2(self, ir: CSGSceneIR, lod: str) -> None:
        s = self.spec
        env = s.envelope
        zm = env.datum_z + (s.mudmat.thickness_z if s.mudmat.enable_mudmat else 0.16)
        H = env.frame_height_z
        emit_mudmat_component(ir, env, s.mudmat)
        emit_hollow_cage_component(ir, env, s.frame, lod, has_axial_column=False, mudmat=s.mudmat)

        hdr_h = 0.44 * H
        # Centered along `y = 0.0` so export header connects straight into export_west/east_flange at `y = 0.0` (`P1-03`)!
        ir.add_box("plem_main_header_trunk", "core", 0.0, 0.0, zm + 0.5 * hdr_h, 0.92 * env.span_x, 0.38, hdr_h)
        ir.add_box("plem_branch_saddle", "core", 0.0, -0.22 * env.span_y, zm + 0.5 * (0.42 * H), 0.42, 0.48 * env.span_y, 0.42 * H)

        if lod == "lod1":
            ir.add_lathe(
                "plem_tiein_porch_hub", "wing",
                0.0, -0.34 * env.span_y,
                [(zm - 0.005, 0.18), (zm + 0.42 * H, 0.18), (zm + 0.50 * H, 0.23)],
                segments=24,
            )

        for vlv in s.core.valves:
            emit_valve_assembly_component(ir, env, vlv, s.policy, lod, connect_to_central_axis=False)
        for flg in s.core.flanges:
            emit_flange_component(ir, env, flg, s.policy, lod)
        # Keep legacy outlet names usable if no corresponding flange is
        # configured. A plain stub bridges the gap to the header/saddle.
        for pid, flange, (x, y, z), yaw, radius, _ in self._plem_outlets():
            if flange is None:
                ir.add_horiz_cylinder(
                    f"plem_plain_{pid}", "wing", 0.9 * x, 0.9 * y, z,
                    length_m=0.2 * math.hypot(x, y), radius_m=radius,
                    yaw_deg=yaw, z_bands=9 if lod == "lod1" else 5,
                )

    @staticmethod
    def default_spec(asset_id: str = "PLEM_SKID_01") -> AssetControlSpec:
        # span_x = 3.60 -> half_x = 1.80; ring_thickness = 0.065 -> cx = +-1.7675 puts outer flange face at EXACT +-1.8000 m!
        # span_y = 2.45 -> half_y = 1.225; ring_thickness = 0.065 -> cy = -1.1925 puts south tie-in flange face at EXACT -1.2250 m!
        return AssetControlSpec(
            asset_kind="PLEM",
            asset_id=asset_id,
            envelope=EnvelopeParams(span_x=3.60, span_y=2.45, frame_elevation_z=0.16, frame_height_z=1.82),
            frame=FrameTopologyParams(
                beam_width=0.11,
                bays_x=2,
                bays_y=1,
                floor_cross_bearers=False,
                roof_coverage=0.58,
                roof_notch="center_slot",
                side_shields={"+x": 0.0, "-x": 0.0, "+y": 0.48, "-y": 0.0},
            ),
            core=AxialCoreParams(
                enable_axial_column=False,
                core_blockage_ratio=0.40,
                core_step_tiers=0,
                valves=[
                    ValveSpec(
                        name="plem_isolation_valve",
                        valve_kind="ball",
                        cx_m=0.0, cy_m=0.0, cz_m=0.72,
                        body_width_m=0.52, body_height_m=0.46,
                        actuator_dir="+z", actuator_length_m=0.48, actuator_radius_m=0.15,
                        flange_outer_radius_m=0.30, flange_thickness_m=0.055,
                    )
                ],
                flanges=[
                    FlangeSpec(
                        name="export_east_flange",
                        orientation="horizontal",
                        cx_m=1.7675, cy_m=0.0, cz_m=0.56, yaw_deg=0.0,
                        outer_radius_m=0.25, neck_radius_m=0.16,
                        ring_thickness_m=0.065, hub_length_m=0.14,
                    ),
                    FlangeSpec(
                        name="export_west_flange",
                        orientation="horizontal",
                        cx_m=-1.7675, cy_m=0.0, cz_m=0.56, yaw_deg=180.0,
                        outer_radius_m=0.25, neck_radius_m=0.16,
                        ring_thickness_m=0.065, hub_length_m=0.14,
                    ),
                    FlangeSpec(
                        name="tiein_south_flange",
                        orientation="horizontal",
                        cx_m=0.0, cy_m=-1.1925, cz_m=0.68, yaw_deg=270.0,
                        outer_radius_m=0.22, neck_radius_m=0.14,
                        ring_thickness_m=0.065, hub_length_m=0.14,
                    ),
                ],
            ),
            mudmat=MudmatParams(enable_mudmat=True, thickness_z=0.16, margin_x=0.12, margin_y=0.12),
            policy=CompilePolicyParams(lod="lod1", seabed_patch_size_m=6.5, forchheimer_c2_inv_m=[0.66, 0.78, 1.05]),
        )


@register_asset("SPOOL_JUMPER")
class RigidSpoolJumperAsset(ParametricAssetBase):
    """
    Parametric Multi-Pipe Rigid Spool Jumper Bridge (1 to 4 parallel pipes):
    - Preserves `eff_standoff` clearance for the main risers & overhead bridge span.
    - When `tiein_target_left_local_xyz_m` / `tiein_target_right_local_xyz_m` are provided
      (physical port-mating mode, `P0-01`), emits collector headers + 3D horizontal transition
      nozzles + flush mating flanges targeting the equipment port faces.
    - Uses `30 mm` (`>= 0.030 m`) vertical frustum transitions so STL, STEP, and COMSOL cross-sections
      never collapse (`P1-02`).
    """

    def _resolve_jumper_params(self) -> dict:
        cp = self.spec.custom_params
        dz = self.spec.envelope.datum_z
        span = float(cp.get("jumper_span_m", self.spec.envelope.span_x))
        deck_z = dz + float(cp.get("bridge_elevation_z_m", 3.45))
        hub_base = float(cp.get("hub_anchor_z_m", 1.15))
        hub_l = dz + float(cp.get("hub_anchor_z_left_m", hub_base))
        hub_r = dz + float(cp.get("hub_anchor_z_right_m", hub_base))
        pipe_d = float(cp.get("pipe_diameter_m", 0.24))
        n_pipes = round(cp.get("pipe_count", 3))
        pitch_y = float(cp.get("bundle_pitch_y_m", 0.56))
        y_offsets = [float(v) for v in np.linspace(-0.5 * pitch_y * (n_pipes - 1), 0.5 * pitch_y * (n_pipes - 1), n_pipes)] if n_pipes > 1 else [0.0]

        tgt_l = cp.get("tiein_target_left_local_xyz_m")
        tgt_r = cp.get("tiein_target_right_local_xyz_m")
        nrm_l = _tiein_normal(cp, "left", -0.5 * span, tgt_l, (0.0, 0.0, -1.0))
        nrm_r = _tiein_normal(cp, "right", 0.5 * span, tgt_r, (0.0, 0.0, -1.0))
        fl_r_l = float(cp.get("host_flange_radius_left_m", 0.85 * pipe_d))
        fl_r_r = float(cp.get("host_flange_radius_right_m", 0.85 * pipe_d))
        bore_l = float(cp.get("host_bore_left_m", pipe_d))
        bore_r = float(cp.get("host_bore_right_m", pipe_d))

        p_left = tuple(float(c) for c in tgt_l) if tgt_l is not None else (-0.5 * span, 0.0, hub_l - 0.18)
        p_right = tuple(float(c) for c in tgt_r) if tgt_r is not None else (0.5 * span, 0.0, hub_r - 0.18)

        return {
            "span": span, "deck_z": deck_z, "hub_l": hub_l, "hub_r": hub_r,
            "pipe_d": pipe_d, "n_pipes": n_pipes, "pitch_y": pitch_y, "y_offsets": y_offsets,
            "has_tiein_l": tgt_l is not None, "has_tiein_r": tgt_r is not None,
            "p_left": p_left, "p_right": p_right,
            "nrm_l": tuple(float(c) for c in nrm_l), "nrm_r": tuple(float(c) for c in nrm_r),
            "fl_r_l": fl_r_l, "fl_r_r": fl_r_r, "bore_l": bore_l, "bore_r": bore_r,
            "enable_flanges": bool(cp.get("enable_end_flanges", False)),
            "fl_ratio": float(cp.get("flange_radius_ratio", 1.05)),
        }

    def register_semantic_ports(self, ir: CSGSceneIR) -> None:
        super().register_semantic_ports(ir)
        jp = self._resolve_jumper_params()
        is_lod3 = ir.lod == "lod3"
        subs_l = [jp["p_left"]] if jp["has_tiein_l"] else [(-0.5 * jp["span"], yv, jp["hub_l"] - 0.18) for yv in jp["y_offsets"]]
        subs_r = [jp["p_right"]] if jp["has_tiein_r"] else [(0.5 * jp["span"], yv, jp["hub_r"] - 0.18) for yv in jp["y_offsets"]]

        ir.register_port(SemanticPortSpec(
            port_id="port_left",
            owner_unit_id=self.spec.asset_id,
            face_center_xyz_m=jp["p_left"],
            outward_normal_xyz=jp["nrm_l"],
            axis_dir_xyz=jp["nrm_l"],
            nominal_bore_m=jp["bore_l"],
            flange_outer_radius_m=jp["fl_r_l"],
            port_kind="pipeline_end",
            compatible_kinds=["wing_hub", "manifold_tiein", "plem_tiein", "header_export", "api_flange_hub"],
            bundle_count=1 if jp["has_tiein_l"] else jp["n_pipes"],
            bundle_pitch_m=0.0 if jp["has_tiein_l"] else jp["pitch_y"],
            sub_ports_xyz_m=subs_l,
            is_virtual_lod_proxy=is_lod3,
            lod_boundary_offset_m=0.0,
        ))
        ir.register_port(SemanticPortSpec(
            port_id="port_right",
            owner_unit_id=self.spec.asset_id,
            face_center_xyz_m=jp["p_right"],
            outward_normal_xyz=jp["nrm_r"],
            axis_dir_xyz=jp["nrm_r"],
            nominal_bore_m=jp["bore_r"],
            flange_outer_radius_m=jp["fl_r_r"],
            port_kind="pipeline_end",
            compatible_kinds=["wing_hub", "manifold_tiein", "plem_tiein", "header_export", "api_flange_hub"],
            bundle_count=1 if jp["has_tiein_r"] else jp["n_pipes"],
            bundle_pitch_m=0.0 if jp["has_tiein_r"] else jp["pitch_y"],
            sub_ports_xyz_m=subs_r,
            is_virtual_lod_proxy=is_lod3,
            lod_boundary_offset_m=0.0,
        ))

    def assemble_lod1_or_lod2(self, ir: CSGSceneIR, lod: str) -> None:
        jp = self._resolve_jumper_params()
        span, deck_z, hub_l, hub_r = jp["span"], jp["deck_z"], jp["hub_l"], jp["hub_r"]
        pipe_d = jp["pipe_d"]
        # LOD2 must still materialize every advertised sub-port.
        n_pipes = jp["n_pipes"]
        pitch_y = jp["pitch_y"]
        end_flanges = jp["enable_flanges"]
        fl_ratio = jp["fl_ratio"]

        y_offsets = np.linspace(-0.5 * pitch_y * (n_pipes - 1), 0.5 * pitch_y * (n_pipes - 1), n_pipes) if n_pipes > 1 else [0.0]

        for idx, yp in enumerate(y_offsets):
            y_val = float(yp)
            for side_tag, x_leg, hub_z, has_tie in [("L", -0.5 * span, hub_l, jp["has_tiein_l"]), ("R", 0.5 * span, hub_r, jp["has_tiein_r"])]:
                if end_flanges and not has_tie:
                    # Use >= 30 mm (0.030 m) frustum height so Z-slab snapping never swallows the taper (`P1-02`)!
                    prof = [
                        (hub_z - 0.18, fl_ratio * pipe_d),
                        (hub_z - 0.11, fl_ratio * pipe_d),
                        (hub_z - 0.08, 0.78 * pipe_d),
                        (hub_z + 0.09, 0.78 * pipe_d),
                        (hub_z + 0.12, 0.50 * pipe_d),
                        (deck_z + 0.5 * pipe_d, 0.50 * pipe_d),
                    ]
                else:
                    prof = [
                        (hub_z - 0.18, 0.72 * pipe_d if has_tie else 0.78 * pipe_d),
                        (hub_z + 0.09, 0.72 * pipe_d if has_tie else 0.78 * pipe_d),
                        (hub_z + 0.12, 0.50 * pipe_d),
                        (deck_z + 0.5 * pipe_d, 0.50 * pipe_d),
                    ]
                ir.add_lathe(
                    f"jumper_leg_{idx}_{side_tag}", "wing", x_leg, y_val,
                    prof,
                    segments=20 if lod == "lod1" else 14,
                )
            ir.add_box(f"jumper_bridge_{idx}", "wing", 0.0, y_val, deck_z, span + pipe_d, pipe_d, pipe_d)

        # Multi-pipe collector header bar at riser bottoms + physical port-mating transition nozzles (`P0-01`, `P1-03`)
        total_w = pitch_y * (n_pipes - 1) + 1.44 * pipe_d if n_pipes > 1 else 1.4 * pipe_d
        if n_pipes > 1:
            clamp_xs = (-0.28 * span, 0.0, 0.28 * span) if lod == "lod1" else (0.0,)
            for xc in clamp_xs:
                ir.add_box(f"spreader_clamp_{xc:.2f}", "frame", xc, 0.0, deck_z, 0.16, total_w, 1.32 * pipe_d)
            # End collector cross-headers so multi-pipe center port `(+-0.5*span, 0, hub_z - 0.18)` is solid material!
            for side_tag, x_leg, hub_z in [("L", -0.5 * span, hub_l), ("R", 0.5 * span, hub_r)]:
                ir.add_box(
                    f"jumper_collector_header_{side_tag}", "wing",
                    x_leg, 0.0, hub_z - 0.06,
                    1.28 * pipe_d, total_w, 0.24,
                    pad_z=0.0,
                )

        if jp["has_tiein_l"]:
            _emit_tiein_transition_segment(
                ir, "jumper_tiein_left", "wing",
                (-0.5 * span, 0.0, hub_l - 0.18), jp["p_left"],
                pipe_d=max(pipe_d, jp["bore_l"]),
                host_flange_r=jp["fl_r_l"],
                flange_t=0.060,
                enable_flange=jp["enable_flanges"],
                lod=lod,
            )
        if jp["has_tiein_r"]:
            _emit_tiein_transition_segment(
                ir, "jumper_tiein_right", "wing",
                (0.5 * span, 0.0, hub_r - 0.18), jp["p_right"],
                pipe_d=max(pipe_d, jp["bore_r"]),
                host_flange_r=jp["fl_r_r"],
                flange_t=0.060,
                enable_flange=jp["enable_flanges"],
                lod=lod,
            )

        # Report TRUE lowest bridge underside (accounting for spreader_clamp `1.32*pipe_d` when n_pipes > 1, `P1-04`)!
        under_half_h = (0.66 * pipe_d + ir.overlap_margin_m) if n_pipes > 1 else (0.50 * pipe_d + ir.overlap_margin_m)
        ir.register_anchor("jumper_under_clearance", (0.0, 0.0, deck_z - under_half_h))

    def assemble_lod3_porous(self, ir: CSGSceneIR) -> None:
        """True U-arch overhead porous envelope + physical tie-in porous stubs reaching target ports (`P0-01`)."""
        jp = self._resolve_jumper_params()
        span, deck_z, hub_l, hub_r = jp["span"], jp["deck_z"], jp["hub_l"], jp["hub_r"]
        pipe_d, n_pipes, pitch_y = jp["pipe_d"], jp["n_pipes"], jp["pitch_y"]
        bundle_w = pitch_y * (n_pipes - 1) + 1.44 * pipe_d if n_pipes > 1 else 1.6 * pipe_d

        leg_z1 = deck_z + 0.65 * pipe_d
        leg_w = max(0.38, 1.6 * pipe_d)
        for side_tag, x_leg, hub_z in [("L", -0.5 * span, hub_l), ("R", 0.5 * span, hub_r)]:
            leg_z0 = hub_z - 0.18
            leg_h = leg_z1 - leg_z0
            ir.add_box(
                f"lod3_jumper_leg_{side_tag}", "porous_domain",
                x_leg, 0.0, leg_z0 + 0.5 * leg_h,
                leg_w, bundle_w, leg_h,
                apply_overlap=True,
            )
        ir.add_box(
            "lod3_jumper_bridge_span", "porous_domain",
            0.0, 0.0, deck_z,
            span + leg_w, bundle_w, 1.32 * pipe_d,
            apply_overlap=True,
        )
        if jp["has_tiein_l"]:
            _emit_tiein_transition_segment(
                ir, "jumper_tiein_left", "porous_domain",
                (-0.5 * span, 0.0, hub_l - 0.18), jp["p_left"],
                pipe_d=max(pipe_d, jp["bore_l"]), host_flange_r=jp["fl_r_l"],
                flange_t=0.060, enable_flange=True, lod="lod3",
            )
        if jp["has_tiein_r"]:
            _emit_tiein_transition_segment(
                ir, "jumper_tiein_right", "porous_domain",
                (0.5 * span, 0.0, hub_r - 0.18), jp["p_right"],
                pipe_d=max(pipe_d, jp["bore_r"]), host_flange_r=jp["fl_r_r"],
                flange_t=0.060, enable_flange=True, lod="lod3",
            )
        ir.register_anchor("jumper_under_clearance", (0.0, 0.0, deck_z - (0.66 * pipe_d + ir.overlap_margin_m)))

    @staticmethod
    def default_spec(asset_id: str = "JUMPER_3P_01", span_m: float = 9.0) -> AssetControlSpec:
        return AssetControlSpec(
            asset_kind="SPOOL_JUMPER",
            asset_id=asset_id,
            envelope=EnvelopeParams(span_x=span_m, span_y=1.40, frame_elevation_z=1.15, frame_height_z=2.45),
            frame=FrameTopologyParams(enable_frame=False),
            core=AxialCoreParams(enable_axial_column=False, core_step_tiers=0),
            policy=CompilePolicyParams(lod="lod1", seabed_patch_size_m=span_m + 2.5, forchheimer_c2_inv_m=[0.32, 0.45, 0.45]),
            custom_params={
                "jumper_span_m": span_m,
                "bridge_elevation_z_m": 3.45,
                "hub_anchor_z_m": 1.15,
                "pipe_diameter_m": 0.24,
                "pipe_count": 3,
                "bundle_pitch_y_m": 0.56,
            },
        )


@register_asset("FLOWLINE_SPOOL")
class SeabedFlowlineSpoolAsset(ParametricAssetBase):
    """
    Seabed-Supported Rigid Connecting Flowline / Tie-In Spool (`P0-01`, `P1-07`):
    - Supports `pipe_count` in `1..4` with auto-widened concrete sleepers & bundle collector headers.
    - Honors `enable_end_flanges` (`True` / `False`).
    - Supports unequal left/right port elevations (`port_z_left_m` / `port_z_right_m`) and physical
      port-mating transition goosenecks (`tiein_target_left_local_xyz_m` / `tiein_target_right_local_xyz_m`)
      targeting equipment port faces.
    """

    def _resolve_flowline_params(self) -> dict:
        s = self.spec
        cp = s.custom_params
        dz = s.envelope.datum_z
        sl = float(cp.get("spool_length_m", s.envelope.span_x))
        pd = float(cp.get("pipe_diameter_m", 0.26))
        cz_rel = float(cp.get("centerline_z_m", 0.42))
        cz_pipe = dz + cz_rel
        n_pipes = round(cp.get("pipe_count", 1))
        pitch_y = float(cp.get("bundle_pitch_y_m", max(0.48, 2.0 * pd)))
        y_offsets = [float(v) for v in np.linspace(-0.5 * pitch_y * (n_pipes - 1), 0.5 * pitch_y * (n_pipes - 1), n_pipes)] if n_pipes > 1 else [0.0]

        enable_flanges = bool(cp.get("enable_end_flanges", True))
        fl_r = float(cp.get("flange_outer_radius_m", 0.85 * pd))
        fl_t = max(s.policy.min_feature_m, float(cp.get("flange_thickness_m", 0.065)))

        z_l_rel = float(cp.get("port_z_left_rel_m", cz_rel))
        z_r_rel = float(cp.get("port_z_right_rel_m", cz_rel))
        tgt_l = cp.get("tiein_target_left_local_xyz_m")
        tgt_r = cp.get("tiein_target_right_local_xyz_m")
        nrm_l = _tiein_normal(cp, "left", -0.5 * sl, tgt_l, (-1.0, 0.0, 0.0))
        nrm_r = _tiein_normal(cp, "right", 0.5 * sl, tgt_r, (1.0, 0.0, 0.0))

        p_left = tuple(float(c) for c in tgt_l) if tgt_l is not None else (-0.5 * sl, 0.0, dz + z_l_rel)
        p_right = tuple(float(c) for c in tgt_r) if tgt_r is not None else (0.5 * sl, 0.0, dz + z_r_rel)

        return {
            "sl": sl, "pd": pd, "cz_rel": cz_rel, "cz_pipe": cz_pipe,
            "n_pipes": n_pipes, "pitch_y": pitch_y, "y_offsets": y_offsets,
            "enable_flanges": enable_flanges, "fl_r": fl_r, "fl_t": fl_t,
            "z_l": dz + z_l_rel, "z_r": dz + z_r_rel,
            "has_tiein_l": tgt_l is not None, "has_tiein_r": tgt_r is not None,
            "p_left": p_left, "p_right": p_right,
            "nrm_l": tuple(float(c) for c in nrm_l), "nrm_r": tuple(float(c) for c in nrm_r),
            "fl_r_l": float(cp.get("host_flange_radius_left_m", fl_r)),
            "fl_r_r": float(cp.get("host_flange_radius_right_m", fl_r)),
            "bore_l": float(cp.get("host_bore_left_m", pd)),
            "bore_r": float(cp.get("host_bore_right_m", pd)),
        }

    def register_semantic_ports(self, ir: CSGSceneIR) -> None:
        super().register_semantic_ports(ir)
        fp = self._resolve_flowline_params()
        is_lod3 = ir.lod == "lod3"
        subs_l = [fp["p_left"]] if fp["has_tiein_l"] else [(-0.5 * fp["sl"], yv, fp["z_l"]) for yv in fp["y_offsets"]]
        subs_r = [fp["p_right"]] if fp["has_tiein_r"] else [(0.5 * fp["sl"], yv, fp["z_r"]) for yv in fp["y_offsets"]]

        ir.register_port(SemanticPortSpec(
            port_id="port_left",
            owner_unit_id=self.spec.asset_id,
            face_center_xyz_m=fp["p_left"],
            outward_normal_xyz=fp["nrm_l"],
            axis_dir_xyz=fp["nrm_l"],
            nominal_bore_m=fp["bore_l"],
            flange_outer_radius_m=fp["fl_r_l"],
            port_kind="pipeline_end",
            compatible_kinds=["header_export", "manifold_tiein", "plem_tiein", "wing_hub", "api_flange_hub"],
            bundle_count=1 if fp["has_tiein_l"] else fp["n_pipes"],
            bundle_pitch_m=0.0 if fp["has_tiein_l"] else fp["pitch_y"],
            sub_ports_xyz_m=subs_l,
            is_virtual_lod_proxy=is_lod3,
            lod_boundary_offset_m=0.0,
        ))
        ir.register_port(SemanticPortSpec(
            port_id="port_right",
            owner_unit_id=self.spec.asset_id,
            face_center_xyz_m=fp["p_right"],
            outward_normal_xyz=fp["nrm_r"],
            axis_dir_xyz=fp["nrm_r"],
            nominal_bore_m=fp["bore_r"],
            flange_outer_radius_m=fp["fl_r_r"],
            port_kind="pipeline_end",
            compatible_kinds=["header_export", "manifold_tiein", "plem_tiein", "wing_hub", "api_flange_hub"],
            bundle_count=1 if fp["has_tiein_r"] else fp["n_pipes"],
            bundle_pitch_m=0.0 if fp["has_tiein_r"] else fp["pitch_y"],
            sub_ports_xyz_m=subs_r,
            is_virtual_lod_proxy=is_lod3,
            lod_boundary_offset_m=0.0,
        ))

    def assemble_lod1_or_lod2(self, ir: CSGSceneIR, lod: str) -> None:
        s = self.spec
        fp = self._resolve_flowline_params()
        sl, pd, cz_rel, cz_pipe = fp["sl"], fp["pd"], fp["cz_rel"], fp["cz_pipe"]
        n_pipes, pitch_y, y_offsets = fp["n_pipes"], fp["pitch_y"], fp["y_offsets"]
        fl_r, fl_t, enable_flanges = fp["fl_r"], fp["fl_t"], fp["enable_flanges"]
        n_slp = max(2, int(s.custom_params.get("sleeper_count", 3)))

        dz = s.envelope.datum_z
        emb = max(0.0, s.envelope.embed_depth_m)
        sleeper_top_rel = cz_rel - 0.30 * pd
        sleeper_sz = sleeper_top_rel + emb + ir.overlap_margin_m
        sleeper_z_mid = (dz - emb) + 0.5 * sleeper_sz
        sleeper_sx = min(0.55, 0.16 * sl)
        req_sy = pitch_y * (n_pipes - 1) + 2.4 * pd if n_pipes > 1 else s.envelope.span_y
        sleeper_sy = max(s.envelope.span_y, req_sy)
        zb = 9 if lod == "lod1" else 5

        for idx, xs in enumerate(np.linspace(-0.36 * sl, 0.36 * sl, n_slp)):
            xv = float(xs)
            ir.add_box(
                f"flowline_sleeper_{idx}", "mudmat",
                xv, 0.0, sleeper_z_mid,
                sleeper_sx, sleeper_sy, sleeper_sz,
                apply_overlap=False,
            )
            ir.add_seabed_rect_cutout(xv, 0.0, sleeper_sx, sleeper_sy)
            if lod == "lod1":
                for pidx, yv in enumerate(y_offsets):
                    ir.add_box(
                        f"flowline_saddle_clamp_{idx}_{pidx}", "frame",
                        xv, yv, cz_pipe,
                        0.55 * sleeper_sx, 1.36 * pd, 1.24 * pd,
                    )

        for pidx, yv in enumerate(y_offsets):
            # Main cylindrical trunk along X (`pad_x=0.0` so ends sit at exact +-0.5*sl)
            ir.add_horiz_cylinder(
                f"flowline_main_pipe_{pidx}", "core",
                0.0, yv, cz_pipe,
                length_m=sl, radius_m=0.5 * pd, yaw_deg=0.0, z_bands=zb, apply_axial_overlap=False,
            )

            # Standalone unequal-Z gooseneck step when no external tie-in target is attached
            for side_nm, sgn, z_end, has_tie in [
                ("west", -1.0, fp["z_l"], fp["has_tiein_l"]),
                ("east", 1.0, fp["z_r"], fp["has_tiein_r"]),
            ]:
                x_end = sgn * 0.5 * sl
                if not has_tie and abs(z_end - cz_pipe) > 0.005:
                    za, zb_g = min(cz_pipe, z_end) - 0.5 * pd, max(cz_pipe, z_end) + 0.5 * pd
                    ir.add_lathe(
                        f"flowline_gooseneck_{side_nm}_{pidx}", "wing",
                        x_end - sgn * 0.55 * pd, yv,
                        [(za, 0.55 * pd), (zb_g, 0.55 * pd)],
                        segments=18,
                    )
                    ir.add_horiz_cylinder(
                        f"flowline_gooseneck_stub_{side_nm}_{pidx}", "wing",
                        x_end - sgn * 0.35 * pd, yv, z_end,
                        length_m=0.70 * pd, radius_m=0.5 * pd,
                        yaw_deg=180.0 if sgn < 0 else 0.0, z_bands=zb, apply_axial_overlap=False,
                    )
                if not has_tie and enable_flanges and lod in ("lod1", "lod2"):
                    ir.add_horiz_cylinder(
                        f"flowline_end_flange_{side_nm}_{pidx}", "wing",
                        x_end - sgn * 0.5 * fl_t, yv, z_end,
                        length_m=fl_t, radius_m=fl_r,
                        yaw_deg=180.0 if sgn < 0 else 0.0, z_bands=zb, apply_axial_overlap=False,
                    )

        if n_pipes > 1:
            hdr_w = pitch_y * (n_pipes - 1) + 1.35 * pd
            for side_nm, sgn in [("west", -1.0), ("east", 1.0)]:
                ir.add_box(
                    f"flowline_collector_{side_nm}", "wing",
                    sgn * (0.5 * sl - 0.65 * pd), 0.0, cz_pipe,
                    1.25 * pd, hdr_w, 1.15 * pd,
                )

        # The scene router places the *ends* of the trunk on the host normals.
        # Starting inward along trunk X skews both the nozzle and the mating
        # plane when the two equipment ports are not collinear.
        if fp["has_tiein_l"]:
            _emit_tiein_transition_segment(
                ir, "flowline_tiein_west", "wing",
                (-0.5 * sl, 0.0, cz_pipe), fp["p_left"],
                pipe_d=max(pd, fp["bore_l"]),
                host_flange_r=fp["fl_r_l"],
                flange_t=fl_t,
                enable_flange=enable_flanges,
                lod=lod,
            )
        if fp["has_tiein_r"]:
            _emit_tiein_transition_segment(
                ir, "flowline_tiein_east", "wing",
                (0.5 * sl, 0.0, cz_pipe), fp["p_right"],
                pipe_d=max(pd, fp["bore_r"]),
                host_flange_r=fp["fl_r_r"],
                flange_t=fl_t,
                enable_flange=enable_flanges,
                lod=lod,
            )

    def assemble_lod3_porous(self, ir: CSGSceneIR) -> None:
        s = self.spec
        fp = self._resolve_flowline_params()
        sl, pd, cz_rel, cz_pipe = fp["sl"], fp["pd"], fp["cz_rel"], fp["cz_pipe"]
        n_pipes, pitch_y = fp["n_pipes"], fp["pitch_y"]
        dz = s.envelope.datum_z
        emb = max(0.0, s.envelope.embed_depth_m)
        sy = max(s.envelope.span_y, pitch_y * (n_pipes - 1) + 2.4 * pd if n_pipes > 1 else s.envelope.span_y)
        top_h = max(cz_rel, fp["z_l"] - dz, fp["z_r"] - dz) + 0.65 * pd
        tot_h = top_h + emb
        ir.add_box(
            "lod3_flowline_spool_porous", "porous_domain",
            0.0, 0.0, (dz - emb) + 0.5 * tot_h,
            sl, sy, tot_h,
            apply_overlap=False,
        )
        ir.add_seabed_rect_cutout(0.0, 0.0, sl, sy)
        if fp["has_tiein_l"]:
            _emit_tiein_transition_segment(
                ir, "flowline_tiein_west", "porous_domain",
                (-0.5 * sl, 0.0, cz_pipe), fp["p_left"],
                pipe_d=max(pd, fp["bore_l"]), host_flange_r=fp["fl_r_l"],
                flange_t=fp["fl_t"], enable_flange=True, lod="lod3",
            )
        if fp["has_tiein_r"]:
            _emit_tiein_transition_segment(
                ir, "flowline_tiein_east", "porous_domain",
                (0.5 * sl, 0.0, cz_pipe), fp["p_right"],
                pipe_d=max(pd, fp["bore_r"]), host_flange_r=fp["fl_r_r"],
                flange_t=fp["fl_t"], enable_flange=True, lod="lod3",
            )

    @staticmethod
    def default_spec(asset_id: str = "FLOWLINE_SPOOL_01", length_m: float = 8.0) -> AssetControlSpec:
        return AssetControlSpec(
            asset_kind="FLOWLINE_SPOOL",
            asset_id=asset_id,
            envelope=EnvelopeParams(span_x=length_m, span_y=0.96, frame_elevation_z=0.0, frame_height_z=0.68),
            frame=FrameTopologyParams(enable_frame=False),
            core=AxialCoreParams(enable_axial_column=False, core_step_tiers=0),
            policy=CompilePolicyParams(lod="lod1", seabed_patch_size_m=length_m + 3.0, forchheimer_c2_inv_m=[0.28, 0.54, 0.52]),
            custom_params={
                "spool_length_m": length_m,
                "pipe_diameter_m": 0.26,
                "pipe_count": 1,
                "bundle_pitch_y_m": 0.54,
                "centerline_z_m": 0.42,
                "enable_end_flanges": True,
                "flange_outer_radius_m": 0.22,
                "flange_thickness_m": 0.065,
                "sleeper_count": 3,
            },
        )


@register_asset("SEABED_CABLE_CORRIDOR")
class SeabedCableCorridorAsset(ParametricAssetBase):
    """Parametric Semi-Buried Subsea Umbilical / Pipeline & Trapezoidal Rock-Berm Corridor."""

    def register_semantic_ports(self, ir: CSGSceneIR) -> None:
        super().register_semantic_ports(ir)
        lx = self.spec.envelope.span_x
        bh = float(self.spec.custom_params.get("berm_height_m", 0.52))
        dz = self.spec.envelope.datum_z
        is_lod3 = ir.lod == "lod3"
        for pid, sgn in [("port_left", -1.0), ("port_right", 1.0)]:
            ir.register_port(SemanticPortSpec(
                port_id=pid,
                owner_unit_id=self.spec.asset_id,
                face_center_xyz_m=(sgn * 0.5 * lx, 0.0, dz + 0.5 * bh),
                outward_normal_xyz=(sgn, 0.0, 0.0),
                axis_dir_xyz=(sgn, 0.0, 0.0),
                nominal_bore_m=0.20,
                flange_outer_radius_m=0.22,
                port_kind="cable_corridor_end",
                compatible_kinds=["umbilical_stab", "cable_corridor_end"],
                is_virtual_lod_proxy=is_lod3,
            ))

    def assemble_lod1_or_lod2(self, ir: CSGSceneIR, lod: str) -> None:
        s = self.spec
        cp = s.custom_params
        length_x = s.envelope.span_x
        berm_bot_w = s.envelope.span_y
        berm_h = float(cp.get("berm_height_m", 0.52))
        pipe_r = float(cp.get("pipe_radius_m", 0.22))
        exposure = float(cp.get("pipe_exposure_ratio", 0.65))

        dz = s.envelope.datum_z
        emb = max(0.0, s.envelope.embed_depth_m)
        low_h = 0.56 * berm_h + emb + ir.overlap_margin_m
        z_low_mid = (dz - emb) + 0.5 * low_h
        ir.add_box("berm_lower_tier", "mudmat", 0.0, 0.0, z_low_mid, length_x, berm_bot_w, low_h, apply_overlap=False)
        ir.add_box("berm_upper_tier", "mudmat", 0.0, 0.0, dz + 0.72 * berm_h, length_x, 0.62 * berm_bot_w, 0.56 * berm_h, apply_overlap=False)
        if lod == "lod1" and exposure > 0.1:
            crown_h = 2.0 * pipe_r * exposure
            ir.add_box("semi_buried_pipe_crown", "core", 0.0, 0.0, dz + berm_h + 0.35 * crown_h, length_x, 1.75 * pipe_r, crown_h, apply_overlap=False)
        ir.add_seabed_rect_cutout(0.0, 0.0, length_x, berm_bot_w)

    def assemble_lod3_porous(self, ir: CSGSceneIR) -> None:
        s = self.spec
        cp = s.custom_params
        length_x = s.envelope.span_x
        berm_bot_w = s.envelope.span_y
        berm_h = float(cp.get("berm_height_m", 0.52))
        pipe_r = float(cp.get("pipe_radius_m", 0.22))
        exposure = float(cp.get("pipe_exposure_ratio", 0.65))
        dz = s.envelope.datum_z
        emb = max(0.0, s.envelope.embed_depth_m)
        top_h = berm_h + (1.7 * pipe_r * exposure if exposure > 0.1 else 0.0)
        tot_h = top_h + emb
        ir.add_box(
            "lod3_cable_corridor_porous", "porous_domain",
            0.0, 0.0, (dz - emb) + 0.5 * tot_h,
            length_x, berm_bot_w, tot_h,
            apply_overlap=False,
        )
        ir.add_seabed_rect_cutout(0.0, 0.0, length_x, berm_bot_w)

    @staticmethod
    def default_spec(asset_id: str = "CABLE_BERM_01", length_m: float = 16.0) -> AssetControlSpec:
        return AssetControlSpec(
            asset_kind="SEABED_CABLE_CORRIDOR",
            asset_id=asset_id,
            envelope=EnvelopeParams(span_x=length_m, span_y=1.65, frame_elevation_z=0.0, frame_height_z=0.78),
            frame=FrameTopologyParams(enable_frame=False),
            core=AxialCoreParams(enable_axial_column=False, core_step_tiers=0),
            policy=CompilePolicyParams(lod="lod1", seabed_patch_size_m=length_m + 2.0),
            custom_params={"berm_height_m": 0.52, "pipe_radius_m": 0.22, "pipe_exposure_ratio": 0.65},
        )
