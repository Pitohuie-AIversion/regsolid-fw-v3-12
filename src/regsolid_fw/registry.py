"""
Plugin Registry & Base Class for Parametric Regular-Solid Subsea Assets (`P0-01`, `P1-03`).
"""
from abc import ABC, abstractmethod
import json
import math
from typing import Dict, Type, List, Tuple, Optional
import numpy as np

from .schema import AssetControlSpec
from .ir import CSGSceneIR, SemanticPortSpec
from .components import horizontal_flange_outer_face_xyz, wing_outer_port_face_xyz
from .kernel_csg import ZSlabExactCSG
from .kernel_manifold import audit_manifold
from .forchheimer import calibrate_forchheimer_c2


_ASSET_REGISTRY: Dict[str, Type["ParametricAssetBase"]] = {}


def register_asset(kind: str):
    def _decorator(cls: Type["ParametricAssetBase"]):
        _ASSET_REGISTRY[kind.upper()] = cls
        cls.ASSET_KIND = kind.upper()
        return cls
    return _decorator


def list_registered_assets() -> List[str]:
    return sorted(_ASSET_REGISTRY.keys())


def create_asset(spec: AssetControlSpec) -> "ParametricAssetBase":
    key = spec.asset_kind.upper()
    if key not in _ASSET_REGISTRY:
        raise KeyError(f"Unknown asset_kind '{spec.asset_kind}'. Registered: {list_registered_assets()}")
    spec.validate()
    return _ASSET_REGISTRY[key](spec)


class ParametricAssetBase(ABC):
    ASSET_KIND: str = "BASE"

    def __init__(self, spec: AssetControlSpec):
        self.spec = spec
        self._cached_c2_sig: Optional[str] = None
        self._cached_c2_cal: Optional[dict] = None

    def _geometry_signature(self) -> str:
        """Deterministic JSON signature of above-seabed hydrodynamic geometry (invariant to datum_z & underground embed_depth_m)."""
        d = self.spec.to_dict()
        env_d = dict(d.get("envelope", {}))
        env_d.pop("datum_z", None)
        env_d.pop("embed_depth_m", None)
        d["envelope"] = env_d
        pol = dict(d.get("policy", {}))
        pol.pop("forchheimer_c2_inv_m", None)
        pol.pop("lod", None)
        d["policy"] = pol
        return json.dumps(d, sort_keys=True)

    @abstractmethod
    def assemble_lod1_or_lod2(self, ir: CSGSceneIR, lod: str) -> None:
        """Emit regular analytic CSG primitives and seabed cutouts into `ir`."""

    def register_semantic_ports(self, ir: CSGSceneIR) -> None:
        """
        Registers LOD-invariant 3D physical `SemanticPortSpec` contracts (face center, outward normal,
        nominal bore, flange radius, compatible port kinds, and virtual-LOD proxy offset) (`P0-01`, `P1-03`).
        """
        env = self.spec.envelope
        dz = env.datum_z
        is_lod3 = ir.lod == "lod3"

        if self.spec.core.enable_axial_column:
            z_top = dz + env.frame_elevation_z + env.frame_height_z + self.spec.core.mandrel_protrusion_z
            ir.register_anchor("riser_top", (0.0, 0.0, z_top))
            ir.register_port(SemanticPortSpec(
                port_id="port_riser_top",
                owner_unit_id=self.spec.asset_id,
                face_center_xyz_m=(0.0, 0.0, z_top),
                outward_normal_xyz=(0.0, 0.0, 1.0),
                axis_dir_xyz=(0.0, 0.0, 1.0),
                nominal_bore_m=round(1.4 * self.spec.core.mandrel_radius, 4),
                flange_outer_radius_m=round(1.35 * self.spec.core.mandrel_radius, 4),
                port_kind="vertical_mandrel_hub",
                compatible_kinds=["vertical_mandrel_hub", "pipeline_end", "wellhead_top"],
                is_virtual_lod_proxy=is_lod3,
                lod_boundary_offset_m=0.0,
            ))
            ir.register_port(SemanticPortSpec(
                port_id="port_wellhead_base",
                owner_unit_id=self.spec.asset_id,
                face_center_xyz_m=(0.0, 0.0, dz),
                outward_normal_xyz=(0.0, 0.0, -1.0),
                axis_dir_xyz=(0.0, 0.0, -1.0),
                nominal_bore_m=round(1.5 * self.spec.core.wellhead_radius, 4),
                flange_outer_radius_m=round(self.spec.core.wellhead_radius, 4),
                port_kind="wellhead_base",
                compatible_kinds=["wellhead_top", "wellhead_base"],
                is_virtual_lod_proxy=is_lod3,
                lod_boundary_offset_m=0.0,
            ))
        else:
            # Ensure even non-winged HXT/mudmat equipment exposes standard lateral tie-in ports if none defined by subclass
            if not self.spec.wings and self.ASSET_KIND == "HXT":
                zm = dz + (self.spec.mudmat.thickness_z if self.spec.mudmat.enable_mudmat else 0.16)
                for p_id, sx_sgn, nx_v in [("port_wing_0", -1.0, -1.0), ("port_wing_1", 1.0, 1.0)]:
                    ir.register_port(SemanticPortSpec(
                        port_id=p_id,
                        owner_unit_id=self.spec.asset_id,
                        face_center_xyz_m=(sx_sgn * 0.5 * env.span_x, 0.0, zm + 0.45 * env.frame_height_z),
                        outward_normal_xyz=(nx_v, 0.0, 0.0),
                        axis_dir_xyz=(nx_v, 0.0, 0.0),
                        nominal_bore_m=0.22,
                        flange_outer_radius_m=0.22,
                        port_kind="wing_hub",
                        compatible_kinds=["pipeline_end", "manifold_tiein", "plem_tiein", "wing_hub"],
                        is_virtual_lod_proxy=is_lod3,
                    ))

        for idx, slot in enumerate(self.spec.wings):
            rad = math.radians(float(slot.azimuth_deg))
            ux, uy = math.cos(rad), math.sin(rad)
            fc = wing_outer_port_face_xyz(env, slot)
            fl_r = slot.flange_radius_m if slot.include_end_flange else 0.5 * slot.payload_size_m
            bore_d = round(min(0.26, 1.25 * fl_r), 4)
            for pid in (f"port_wing_{idx}", f"port_{slot.name}"):
                ir.register_port(SemanticPortSpec(
                    port_id=pid,
                    owner_unit_id=self.spec.asset_id,
                    face_center_xyz_m=fc,
                    outward_normal_xyz=(ux, uy, 0.0),
                    axis_dir_xyz=(ux, uy, 0.0),
                    nominal_bore_m=bore_d,
                    flange_outer_radius_m=fl_r,
                    port_kind="wing_hub",
                    compatible_kinds=["pipeline_end", "manifold_tiein", "plem_tiein", "header_export", "wing_hub"],
                    is_virtual_lod_proxy=is_lod3,
                    lod_boundary_offset_m=0.0,
                    applicable_lod_note="Flush outer wing flange/porous lobe face across LOD1/2/3",
                ))

        for flg in self.spec.core.flanges:
            fc_f = horizontal_flange_outer_face_xyz(env, flg)
            if flg.orientation == "vertical":
                nrm_f = (0.0, 0.0, 1.0)
            else:
                rad_f = math.radians(float(flg.yaw_deg))
                nrm_f = (math.cos(rad_f), math.sin(rad_f), 0.0)
            ir.register_port(SemanticPortSpec(
                port_id=f"port_flange_{flg.name}",
                owner_unit_id=self.spec.asset_id,
                face_center_xyz_m=fc_f,
                outward_normal_xyz=nrm_f,
                axis_dir_xyz=nrm_f,
                nominal_bore_m=round(1.45 * flg.neck_radius_m, 4),
                flange_outer_radius_m=flg.outer_radius_m,
                port_kind="api_flange_hub",
                compatible_kinds=["pipeline_end", "api_flange_hub", "header_export", "manifold_tiein", "wellhead_top"],
                is_virtual_lod_proxy=is_lod3,
                lod_boundary_offset_m=0.0,
            ))

        for vlv in self.spec.core.valves:
            ir.register_anchor(f"valve_{vlv.name}", (vlv.cx_m, vlv.cy_m, dz + vlv.cz_m))

    def assemble_lod3_porous(self, ir: CSGSceneIR) -> None:
        """
        Azimuth- & topology-aware LOD-3 anisotropic Forchheimer porous domain envelope:
        - Extends wing porous lobes toward the nominal flange positions.
          LOD-3 ports are layout references only. They cannot certify physical mating.
        """
        env = self.spec.envelope
        dz = env.datum_z
        emb = max(0.0, env.embed_depth_m)
        z_frame_bot = dz + env.frame_elevation_z
        z_top = z_frame_bot + env.frame_height_z + (
            self.spec.core.mandrel_protrusion_z if self.spec.core.enable_axial_column else 0.0
        )
        if env.frame_elevation_z > 0.25:
            up_sx = env.span_x if self.spec.frame.enable_frame else max(0.46, 2.3 * self.spec.core.mandrel_radius)
            up_sy = env.span_y if self.spec.frame.enable_frame else max(0.46, 2.3 * self.spec.core.mandrel_radius)
            ir.add_box(
                "lod3_upper_porous_domain", "porous_domain",
                0.0, 0.0, 0.5 * (z_frame_bot + z_top),
                up_sx, up_sy, z_top - z_frame_bot,
                apply_overlap=not self.spec.frame.enable_frame,
            )
            stem_w = max(
                2.0 * self.spec.core.guide_cone_radius if self.spec.core.enable_axial_column else 0.68,
                self.spec.core.lower_spool_box_width,
                0.68,
            )
            low_h = env.frame_elevation_z + emb + ir.overlap_margin_m
            ir.add_box(
                "lod3_central_stem_porous", "porous_domain",
                0.0, 0.0, (dz - emb) + 0.5 * low_h,
                stem_w, stem_w, low_h,
                apply_overlap=False,
            )
        else:
            sx = env.span_x + (2.0 * self.spec.mudmat.margin_x if self.spec.mudmat.enable_mudmat else 0.0)
            sy = env.span_y + (2.0 * self.spec.mudmat.margin_y if self.spec.mudmat.enable_mudmat else 0.0)
            tot_h = (z_top - dz) + emb
            ir.add_box(
                "lod3_full_porous_domain", "porous_domain",
                0.0, 0.0, (dz - emb) + 0.5 * tot_h,
                sx, sy, tot_h,
                apply_overlap=False,
            )

        for idx, w in enumerate(self.spec.wings):
            rad = math.radians(float(w.azimuth_deg))
            ux, uy = math.cos(rad), math.sin(rad)
            tx, ty = -uy, ux
            r_in = 0.08
            out_r = w.reach_m + 0.5 * w.payload_size_m + (w.flange_thickness_m if w.include_end_flange else 0.0)
            lobe_len = max(0.30, out_r - r_in)
            mid_r = r_in + 0.5 * lobe_len
            cx = ux * mid_r + tx * w.lateral_offset_m
            cy = uy * mid_r + ty * w.lateral_offset_m
            if env.frame_elevation_z > 0.85:
                h_lobe = min(env.frame_elevation_z - 0.12, max(0.64, w.payload_height_m))
                cz = max(dz + 0.06 + 0.5 * h_lobe, min(z_frame_bot - 0.45 * h_lobe, dz + w.anchor_z + 0.12))
            else:
                max_h = max(0.40, (z_top - dz) - 0.12)
                h_lobe = min(max_h, max(0.56, w.payload_height_m))
                cz = max(dz + 0.06 + 0.5 * h_lobe, min(z_top - 0.05 - 0.5 * h_lobe, dz + w.anchor_z + 0.10))
            ir.add_box(
                f"lod3_wing_porous_{idx}", "porous_domain",
                cx, cy, cz,
                lobe_len, max(0.46, w.payload_size_m + 0.12), h_lobe,
                apply_overlap=True,
                yaw_deg=float(w.azimuth_deg),
                pad_x=0.0,
            )

        if self.spec.mudmat.enable_mudmat:
            ir.add_seabed_rect_cutout(
                0.0, 0.0,
                env.span_x + 2.0 * self.spec.mudmat.margin_x,
                env.span_y + 2.0 * self.spec.mudmat.margin_y,
            )
        elif self.spec.core.enable_axial_column:
            ir.add_seabed_circle_cutout(0.0, 0.0, self.spec.core.wellhead_radius)

    def calibrate_lod3_forchheimer(self) -> dict:
        """Compiles water-exposed above-seabed LOD-1 (datum_z=0, embed_depth_m=0) once per signature to derive C2."""
        sig = self._geometry_signature()
        if self._cached_c2_cal is None or self._cached_c2_sig != sig:
            orig_dz = self.spec.envelope.datum_z
            orig_emb = self.spec.envelope.embed_depth_m
            try:
                self.spec.envelope.datum_z = 0.0
                self.spec.envelope.embed_depth_m = 0.0
                v1, f1, _ = self._compile_mesh_internal("lod1")
            finally:
                self.spec.envelope.datum_z = orig_dz
                self.spec.envelope.embed_depth_m = orig_emb
            topo1 = audit_manifold(v1, f1)
            self._cached_c2_cal = calibrate_forchheimer_c2(v1, f1, topo1["volume_m3"], surface_area_m2=topo1["surface_area_m2"])
            self._cached_c2_sig = sig
        self.spec.policy.forchheimer_c2_inv_m = list(self._cached_c2_cal["c2_inv_m"])
        return self._cached_c2_cal

    def _make_scene_ir(self, lod: str) -> CSGSceneIR:
        return CSGSceneIR(
            asset_id=self.spec.asset_id,
            asset_kind=self.spec.asset_kind,
            lod=lod,
            overlap_margin_m=self.spec.policy.union_overlap_m,
            plane_snap_tol_m=self.spec.policy.plane_snap_tol_m,
            seabed_patch_size_m=self.spec.policy.seabed_patch_size_m,
            forchheimer_c2_inv_m=list(self.spec.policy.forchheimer_c2_inv_m),
            datum_z=float(self.spec.envelope.datum_z),
        )

    def compile_ir(self, lod_override: str = None) -> CSGSceneIR:
        self.spec.validate()
        lod = (lod_override or self.spec.policy.lod).lower()
        if lod == "lod3" and self.spec.policy.auto_calibrate_c2:
            self.calibrate_lod3_forchheimer()
        ir = self._make_scene_ir(lod)
        if lod == "lod3":
            self.assemble_lod3_porous(ir)
        else:
            self.assemble_lod1_or_lod2(ir, lod)
        self.register_semantic_ports(ir)
        ir.prune_nested_seabed_cutouts()
        return ir

    def _compile_mesh_internal(self, lod: str) -> Tuple[np.ndarray, np.ndarray, CSGSceneIR]:
        ir = self._make_scene_ir(lod)
        if lod == "lod3":
            self.assemble_lod3_porous(ir)
        else:
            self.assemble_lod1_or_lod2(ir, lod)
        self.register_semantic_ports(ir)
        ir.prune_nested_seabed_cutouts()
        csg = ZSlabExactCSG(snap_z=ir.plane_snap_tol_m)
        for p in ir.primitives:
            prm = p.params
            if p.kind == "box":
                csg.add_box(prm["cx"], prm["cy"], prm["cz"], prm["sx"], prm["sy"], prm["sz"], yaw_deg=prm.get("yaw_deg", 0.0))
            elif p.kind == "horiz_cyl":
                csg.add_horiz_cylinder(
                    prm["cx"], prm["cy"], prm["cz"],
                    prm["length_m"], prm["radius_m"],
                    yaw_deg=prm.get("yaw_deg", 0.0),
                    z_bands=prm.get("z_bands", 9),
                )
            elif p.kind == "lathe":
                csg.add_lathe_profile(prm["cx"], prm["cy"], prm["profile_zr"], segments=prm["segments"])
        v_all, f_all = csg.build_manifold()
        return v_all, f_all, ir

    def estimate_lod1_volume_elements(self) -> int:
        v1, f1, _ = self._compile_mesh_internal("lod1")
        topo1 = audit_manifold(v1, f1)
        scale = max(0.12, topo1["surface_area_m2"] / 31.8)
        return int(round(633584 * scale + 1061081 * (0.35 + 0.65 * scale)))

    def compile_manifold_mesh(self, lod_override: str = None) -> Tuple[np.ndarray, np.ndarray, CSGSceneIR]:
        self.spec.validate()
        lod = (lod_override or self.spec.policy.lod).lower()
        if lod == "lod3" and self.spec.policy.auto_calibrate_c2:
            self.calibrate_lod3_forchheimer()
        return self._compile_mesh_internal(lod)
