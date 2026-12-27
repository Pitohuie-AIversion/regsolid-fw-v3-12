"""Subsea exterior geometry, layout, and proposed scene validation policies.

Physical links require measured local witnesses on both designated faces.
Reserved links remain labelled RESERVED even if allowed. A disconnected
physical link is always a violation. Scene checks, G1–G7 and external target
validation have different scopes. See docs/engineering_limitations.md.
"""
import copy
from dataclasses import dataclass, field, asdict
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from shapely.geometry import LineString, Point, box as shp_box
from shapely.affinity import rotate as shp_rotate, translate as shp_translate

from .schema import (
    UNIT_SYSTEM,
    COORDINATE_FRAME,
    AssetControlSpec,
)
from .units import (
    resolve_length_scale,
    ensure_all_finite_recursive,
    ensure_finite_float,
    normalize_asset_dict_to_si,
    normalize_group_dict,
)
from .ir import SemanticPortSpec, ensure_unique_sanitized_stems, sanitize_file_stem
from .collision import min_surface_distance_between_meshes
from .port_audit import audit_port_mate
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
from .terrain import BathymetryField
from .field import (
    PlacedFieldUnit,
    _sample_rotated_footprint_seabed,
    compile_and_audit_field,
    emit_whole_field_comsol_java,
    export_field_stl_bundle,
)

_PRESET_BUILDERS = {
    "DVXT": VerticalXmasTreeAsset.default_spec,
    "DVXT_DETAILED": VerticalXmasTreeAsset.detailed_tree_spec,
    "HXT": HorizontalXmasTreeAsset.default_spec,
    "WELLHEAD": SubseaWellheadAsset.default_spec,
    "MANIFOLD": SubseaManifoldAsset.default_spec,
    "UTA": TerminationAssemblyAsset.default_spec,
    "PLEM": PipelineEndManifoldAsset.default_spec,
    "SPOOL_JUMPER": RigidSpoolJumperAsset.default_spec,
    "FLOWLINE_SPOOL": SeabedFlowlineSpoolAsset.default_spec,
    "SEABED_CABLE_CORRIDOR": SeabedCableCorridorAsset.default_spec,
}

_VALID_SCENE_KEYS = {
    "scene_id", "description", "length_unit", "domain_box_xy",
    "seabed", "lod_policy", "validation_policy", "units", "pipelines",
}
_VALID_LOD_MODES = {"roi_graded", "uniform", "per_unit"}
_VALID_PIPELINE_KINDS = {"spool_jumper", "flowline_spool"}
_VALID_CONNECTION_MODES = {"physical_mate", "reserved_layout"}


def _deep_merge_dict(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "side_shields":
            out[k] = _deep_merge_dict(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass
class SceneValidationPolicy:
    """Unified multi-gate engineering acceptance policy enforced across Python API, CLI, JSON & previews (`P0-03`)."""
    max_under_skirt_gap_m: float = 0.001            # 1.0 mm seabed seating conformality limit (`P1-01`)
    max_illegal_porous_burial_m: float = 0.001      # 1.0 mm porous seabed trim accuracy limit (`P1-01`)
    min_jumper_seabed_clearance_m: float = 1.50     # Global ROV / scour clearance floor (`P0-03`)
    min_jumper_equipment_clearance_m: float = 0.35  # Overhead clearance above crossed structures (`P1-04`)
    max_port_pos_residual_m: float = 0.001          # 1.0 mm physical port mating face center residual (`P0-01`)
    max_port_mesh_gap_m: float = 0.002              # 2.0 mm STL triangle-to-triangle mating gap ceiling (`P0-01`)
    max_port_angle_residual_deg: float = 2.0        # 2.0 deg anti-parallel normal alignment tolerance (`P0-01`)
    max_port_bore_mismatch_m: float = 0.050         # Default nominal bore compatibility window (`P0-01`)
    max_port_facing_deviation_deg: float = 82.0     # Port outward normal must face toward partner unit, not away!
    allow_reserved_disconnected: bool = False       # Only permits RESERVED layouts
    max_estimated_ram_gb: float = 62.0              # 48-core NUMA node memory ceiling (`P0-03`)
    max_graded_elements: int = 12000000             # COMSOL volume cell budget ceiling (`P0-03`)

    def validate(self) -> None:
        ensure_all_finite_recursive(asdict(self), "validation_policy")
        if type(self.allow_reserved_disconnected) is not bool:
            raise ValueError("allow_reserved_disconnected must be a boolean")
        if any(not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0
               for k, v in asdict(self).items() if k != "allow_reserved_disconnected"):
            raise ValueError("Validation tolerances must be non-negative")
        if self.min_jumper_seabed_clearance_m < 0.25:
            raise ValueError("min_jumper_seabed_clearance_m must be >= 0.25 m")
        if max(self.max_port_facing_deviation_deg, self.max_port_angle_residual_deg) > 180:
            raise ValueError("Angle tolerances cannot exceed 180 degrees")
        if self.max_estimated_ram_gb <= 0 or type(self.max_graded_elements) is not int or self.max_graded_elements <= 0:
            raise ValueError("Invalid compute budget limits in SceneValidationPolicy")


@dataclass
class SceneLODPolicy:
    mode: str = "roi_graded"          # "roi_graded" | "uniform" | "per_unit"
    default_lod: str = "lod1"
    roi_xy: Tuple[float, float] = (0.0, 0.0)
    flow_dir_deg: float = 0.0
    r_near_m: float = 12.0
    r_mid_m: float = 28.0
    bg_elements: int = 2600000

    def validate(self) -> None:
        ensure_all_finite_recursive(asdict(self), "lod_policy")
        if self.mode not in _VALID_LOD_MODES:
            raise ValueError(f"SceneLODPolicy.mode must be in {_VALID_LOD_MODES}, got '{self.mode}'")
        if self.default_lod.lower() not in ("lod1", "lod2", "lod3"):
            raise ValueError(f"SceneLODPolicy.default_lod must be lod1/lod2/lod3, got '{self.default_lod}'")
        if self.r_near_m <= 0.0 or self.r_mid_m < self.r_near_m:
            raise ValueError(f"Invalid ROI radii r_near_m={self.r_near_m}, r_mid_m={self.r_mid_m}")
        if self.bg_elements < 0:
            raise ValueError("bg_elements must be >= 0")


@dataclass
class SceneUnitPlacement:
    unit_id: str
    spec: AssetControlSpec
    x_m: float = 0.0
    y_m: float = 0.0
    yaw_deg: float = 0.0
    lod_override: Optional[str] = None


@dataclass
class PipelineLinkSpec:
    """Declarative port-to-port pipeline routing between two equipment units in the scene (`P0-01`)."""
    link_id: str
    from_unit: str
    from_port: str
    to_unit: str
    to_port: str
    pipeline_kind: str = "spool_jumper"       # "spool_jumper" | "flowline_spool"
    connection_mode: str = "physical_mate"    # "physical_mate" | "reserved_layout"
    pipe_diameter_m: float = 0.22
    pipe_count: int = 2
    bundle_pitch_y_m: float = 0.52
    standoff_m: float = 0.48
    min_bridge_clearance_m: float = 2.25
    enable_end_flanges: bool = True
    lod_override: Optional[str] = None
    pos_tol_m: Optional[float] = None
    angle_tol_deg: Optional[float] = None
    bore_tol_m: Optional[float] = None

    def validate(self) -> None:
        ensure_all_finite_recursive(asdict(self), f"pipeline[{self.link_id}]")
        pk = self.pipeline_kind.lower()
        if pk not in _VALID_PIPELINE_KINDS:
            raise ValueError(f"PipelineLinkSpec '{self.link_id}' pipeline_kind must be in {_VALID_PIPELINE_KINDS}, got '{self.pipeline_kind}'")
        cm = self.connection_mode.lower()
        if cm not in _VALID_CONNECTION_MODES:
            raise ValueError(f"PipelineLinkSpec '{self.link_id}' connection_mode must be in {_VALID_CONNECTION_MODES}, got '{self.connection_mode}'")
        if self.from_unit == self.to_unit:
            raise ValueError(f"PipelineLinkSpec '{self.link_id}' cannot connect unit '{self.from_unit}' to itself")
        if self.pipe_diameter_m < 0.05:
            raise ValueError(f"PipelineLinkSpec '{self.link_id}' pipe_diameter_m must be >= 0.05 m")
        if any(v is not None and v < 0 for v in (self.pos_tol_m, self.bore_tol_m, self.angle_tol_deg)):
            raise ValueError("Pipeline tolerances must be non-negative")
        if self.angle_tol_deg is not None and self.angle_tol_deg > 180:
            raise ValueError("Pipeline angle tolerance cannot exceed 180 degrees")
        if self.pipe_count > 1 and self.bundle_pitch_y_m <= self.pipe_diameter_m:
            raise ValueError("Bundle pitch must exceed pipe diameter for distinct pipes")
        if type(self.pipe_count) is not int or self.pipe_count < 1 or self.pipe_count > 4:
            raise ValueError(f"PipelineLinkSpec '{self.link_id}' pipe_count must lie in [1, 4]")
        if self.standoff_m < 0.15:
            raise ValueError(f"PipelineLinkSpec '{self.link_id}' standoff_m must be >= 0.15 m to prevent flange-wall clash")
        if self.min_bridge_clearance_m < 0.50:
            raise ValueError(f"PipelineLinkSpec '{self.link_id}' min_bridge_clearance_m must be >= 0.50 m")


@dataclass
class SubseaSceneSpec:
    scene_id: str = "SUBSEA_XMAS_TREE_SCENE_01"
    description: str = "Parametric Subsea Xmas Tree Production Cluster Scene"
    domain_box_xy: Tuple[float, float, float, float] = (-28.0, 36.0, -24.0, 24.0)
    seabed: BathymetryField = field(default_factory=BathymetryField)
    lod_policy: SceneLODPolicy = field(default_factory=SceneLODPolicy)
    validation_policy: SceneValidationPolicy = field(default_factory=SceneValidationPolicy)
    units: List[SceneUnitPlacement] = field(default_factory=list)
    pipelines: List[PipelineLinkSpec] = field(default_factory=list)

    def validate(self) -> None:
        ensure_all_finite_recursive(list(self.domain_box_xy), "domain_box_xy")
        x0, x1, y0, y1 = self.domain_box_xy
        if x1 - x0 < 4.0 or y1 - y0 < 4.0:
            raise ValueError(f"domain_box_xy ({self.domain_box_xy}) must span >= 4.0 m in both X and Y")
        self.lod_policy.validate()
        self.validation_policy.validate()
        if not self.units:
            raise ValueError("SubseaSceneSpec.units must contain at least 1 equipment unit")
        seen_ids = set()
        for u in self.units:
            ensure_finite_float(u.x_m, f"unit[{u.unit_id}].x_m")
            ensure_finite_float(u.y_m, f"unit[{u.unit_id}].y_m")
            ensure_finite_float(u.yaw_deg, f"unit[{u.unit_id}].yaw_deg")
            if not u.unit_id or u.unit_id in seen_ids:
                raise ValueError(f"Duplicate or empty unit_id '{u.unit_id}' in scene")
            seen_ids.add(u.unit_id)
            u.spec.validate()
            if u.lod_override is not None and u.lod_override.lower() not in ("lod1", "lod2", "lod3"):
                raise ValueError(f"Invalid lod_override '{u.lod_override}' on unit '{u.unit_id}'")
        equipment_ids = seen_ids.copy()
        occupied = set()
        for pl in self.pipelines:
            pl.validate()
            if not pl.link_id or pl.link_id in seen_ids:
                raise ValueError(f"Duplicate pipeline link_id '{pl.link_id}' collides with existing unit_id")
            seen_ids.add(pl.link_id)
            for endpoint in ((pl.from_unit, pl.from_port), (pl.to_unit, pl.to_port)):
                if endpoint in occupied:
                    raise ValueError(f"Multiple pipeline links claim port {endpoint}")
                occupied.add(endpoint)
            if pl.from_unit not in equipment_ids or pl.to_unit not in equipment_ids:
                raise ValueError(
                    f"PipelineLinkSpec '{pl.link_id}' references unknown unit ('{pl.from_unit}' -> '{pl.to_unit}')"
                )
        # P2-05: Enforce unique sanitized file stems across ALL base units + pipelines!
        ensure_unique_sanitized_stems(list(seen_ids), context=f"scene '{self.scene_id}'")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SubseaSceneSpec":
        if not isinstance(data, dict):
            raise ValueError("SubseaSceneSpec input must be a JSON object / dict")
        unknown = set(data.keys()) - _VALID_SCENE_KEYS
        if unknown:
            raise ValueError(f"Unknown top-level SubseaSceneSpec keys: {sorted(unknown)}")

        unit_str = str(data.get("length_unit", "m"))
        s_len = resolve_length_scale(unit_str)

        if "domain_box_xy" in data and data["domain_box_xy"] is not None:
            dom_raw = data["domain_box_xy"]
            if not isinstance(dom_raw, (list, tuple)) or len(dom_raw) != 4:
                raise ValueError("domain_box_xy must be a 4-element [x_min, x_max, y_min, y_max] array")
            dom_xy = tuple(round(ensure_finite_float(v, "domain_box_xy") * s_len, 6) for v in dom_raw)
        else:
            dom_xy = (-28.0, 36.0, -24.0, 24.0)

        sb_raw = data.get("seabed")
        seabed = BathymetryField.from_dict(sb_raw, length_scale=s_len) if sb_raw is not None else BathymetryField()

        lp_raw = dict(data.get("lod_policy") or {})
        allowed_lp = {"mode", "default_lod", "roi_xy", "flow_dir_deg", "r_near_m", "r_mid_m", "bg_elements"}
        bad_lp = set(lp_raw.keys()) - allowed_lp
        if bad_lp:
            raise ValueError(f"Unknown lod_policy keys: {sorted(bad_lp)}")
        if "roi_xy" in lp_raw:
            lp_raw["roi_xy"] = (
                ensure_finite_float(lp_raw["roi_xy"][0], "lod_policy.roi_xy[0]") * s_len,
                ensure_finite_float(lp_raw["roi_xy"][1], "lod_policy.roi_xy[1]") * s_len,
            )
        for rk in ("r_near_m", "r_mid_m"):
            if rk in lp_raw:
                lp_raw[rk] = ensure_finite_float(lp_raw[rk], f"lod_policy.{rk}") * s_len
        lod_pol = SceneLODPolicy(**lp_raw)

        vp_raw = dict(data.get("validation_policy") or {})
        allowed_vp = set(SceneValidationPolicy.__dataclass_fields__.keys())
        bad_vp = set(vp_raw.keys()) - allowed_vp
        if bad_vp:
            raise ValueError(f"Unknown validation_policy keys: {sorted(bad_vp)}")
        for vk in (
            "max_under_skirt_gap_m", "max_illegal_porous_burial_m",
            "min_jumper_seabed_clearance_m", "min_jumper_equipment_clearance_m",
            "max_port_pos_residual_m", "max_port_mesh_gap_m", "max_port_bore_mismatch_m",
        ):
            if vk in vp_raw and vp_raw[vk] is not None:
                vp_raw[vk] = ensure_finite_float(vp_raw[vk], f"validation_policy.{vk}") * s_len
        val_pol = SceneValidationPolicy(**vp_raw)

        units_out: List[SceneUnitPlacement] = []
        allowed_u = {"unit_id", "preset", "overrides", "spec", "x_m", "y_m", "yaw_deg", "lod_override"}
        for item in (data.get("units") or []):
            if not isinstance(item, dict):
                raise ValueError("Each entry in units must be a JSON object")
            bad_u = set(item.keys()) - allowed_u
            if bad_u:
                raise ValueError(f"Unknown keys in scene unit '{item.get('unit_id')}': {sorted(bad_u)}")
            uid = str(item["unit_id"])
            if "spec" in item and item["spec"] is not None:
                sp_dict = dict(item["spec"])
                sp = AssetControlSpec.from_dict(sp_dict, default_length_unit=unit_str)
            else:
                preset_key = str(item.get("preset", "DVXT")).upper()
                if preset_key not in _PRESET_BUILDERS:
                    raise ValueError(
                        f"Unknown preset '{preset_key}' on unit '{uid}'; available: {sorted(_PRESET_BUILDERS.keys())}"
                    )
                base_sp = _PRESET_BUILDERS[preset_key](uid.replace("-", "_"))
                if item.get("overrides"):
                    sp = _apply_overrides_with_units(base_sp, item["overrides"], unit_str)
                else:
                    sp = base_sp
            units_out.append(
                SceneUnitPlacement(
                    unit_id=uid,
                    spec=sp,
                    x_m=round(ensure_finite_float(item.get("x_m", 0.0), f"unit[{uid}].x_m") * s_len, 6),
                    y_m=round(ensure_finite_float(item.get("y_m", 0.0), f"unit[{uid}].y_m") * s_len, 6),
                    yaw_deg=ensure_finite_float(item.get("yaw_deg", 0.0), f"unit[{uid}].yaw_deg"),
                    lod_override=item.get("lod_override"),
                )
            )

        pipes_out: List[PipelineLinkSpec] = []
        for pitem in (data.get("pipelines") or []):
            if not isinstance(pitem, dict):
                raise ValueError("Each entry in pipelines must be a JSON object")
            pd_si = normalize_group_dict(pitem, "pipeline", s_len)
            pipes_out.append(PipelineLinkSpec(**pd_si))

        scene = cls(
            scene_id=str(data.get("scene_id") or "SUBSEA_XMAS_TREE_SCENE_01"),
            description=str(data.get("description") or ""),
            domain_box_xy=dom_xy,
            seabed=seabed,
            lod_policy=lod_pol,
            validation_policy=val_pol,
            units=units_out,
            pipelines=pipes_out,
        )
        scene.validate()
        return scene

    @classmethod
    def from_json_file(cls, path: str) -> "SubseaSceneSpec":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _apply_overrides_with_units(base_sp: AssetControlSpec, overrides: Dict[str, Any], unit_str: str) -> AssetControlSpec:
    """
    Normalizes ONLY the user-supplied override fields into SI units via the unified `units.py`
    dimension table (including `forchheimer_c2_inv_m` as `INV_LENGTH`!) before deep-merging onto SI `base_sp` (`P1-05`).
    """
    ov_si = normalize_asset_dict_to_si(overrides, unit_str)
    merged = _deep_merge_dict(base_sp.to_dict(), ov_si)
    return AssetControlSpec.from_dict(merged, default_length_unit="m")


class SubseaTreeSceneGenerator:
    """Production Parametric Subsea Xmas Tree Scene Generator & Pre-COMSOL Gatekeeper (`v3.12.0`)."""

    def __init__(self, scene_spec: SubseaSceneSpec):
        scene_spec.validate()
        self.scene_spec = scene_spec

    @staticmethod
    def default_xmas_tree_cluster_scene() -> SubseaSceneSpec:
        return SubseaSceneSpec(
            scene_id="XMAS_TREE_CLUSTER_V312",
            description="9-unit Subsea Xmas Tree Production Cluster with Exposed Valves, Flanges, Wellhead, PLEM & Physically Mated Pipelines",
            domain_box_xy=(-26.0, 34.0, -22.0, 22.0),
            seabed=BathymetryField(slope_x=0.006, slope_y=-0.004, ridge_amp_m=0.45, wave_amp_m=0.12, datum_offset_z_m=0.0),
            lod_policy=SceneLODPolicy(
                mode="roi_graded",
                default_lod="lod1",
                roi_xy=(0.0, 9.0),
                flow_dir_deg=20.0,
                r_near_m=11.0,
                r_mid_m=26.0,  # Include the PLEM flange in physical LOD-2, keep the berm porous.
                bg_elements=2400000,
            ),
            units=[
                SceneUnitPlacement("XT-MAIN", VerticalXmasTreeAsset.detailed_tree_spec("XT_MAIN"), x_m=0.0, y_m=9.0, yaw_deg=0.0),
                SceneUnitPlacement("WH-SPARE", SubseaWellheadAsset.default_spec("WH_SPARE"), x_m=-9.5, y_m=9.0, yaw_deg=0.0),
                SceneUnitPlacement("XT-HORIZ", HorizontalXmasTreeAsset.default_spec("XT_HORIZ"), x_m=16.5, y_m=9.5, yaw_deg=180.0),
                SceneUnitPlacement("MAN-PROD", SubseaManifoldAsset.default_spec("MAN_PROD"), x_m=8.0, y_m=-3.5, yaw_deg=180.0),
                SceneUnitPlacement("PLEM-EXP", PipelineEndManifoldAsset.default_spec("PLEM_EXP"), x_m=22.5, y_m=-3.5, yaw_deg=0.0),
                SceneUnitPlacement("UTA-CTRL", TerminationAssemblyAsset.default_spec("UTA_CTRL"), x_m=-14.5, y_m=-2.5, yaw_deg=90.0),
                SceneUnitPlacement("BERM-UMB", SeabedCableCorridorAsset.default_spec("BERM_UMB", length_m=12.0), x_m=-14.5, y_m=-13.5, yaw_deg=0.0),
            ],
            pipelines=[
                PipelineLinkSpec(
                    link_id="JMP-XT-MAN",
                    from_unit="XT-MAIN",
                    from_port="port_wing_1",
                    to_unit="MAN-PROD",
                    to_port="port_tiein_1",
                    pipeline_kind="spool_jumper",
                    connection_mode="physical_mate",
                    pipe_diameter_m=0.22,
                    pipe_count=2,
                    standoff_m=0.52,
                    min_bridge_clearance_m=2.35,
                    enable_end_flanges=True,
                ),
                PipelineLinkSpec(
                    link_id="FL-MAN-PLEM",
                    from_unit="MAN-PROD",
                    from_port="port_header_west",
                    to_unit="PLEM-EXP",
                    to_port="port_export_west",
                    pipeline_kind="flowline_spool",
                    connection_mode="physical_mate",
                    pipe_diameter_m=0.26,
                    pipe_count=1,
                    standoff_m=0.68,
                    enable_end_flanges=True,
                ),
            ],
        )

    def _resolve_unit_lod(self, x_m: float, y_m: float, spec_lod: str, lod_override: Optional[str]) -> str:
        lp = self.scene_spec.lod_policy
        if lod_override is not None:
            return lod_override.lower()
        if lp.mode == "uniform":
            return lp.default_lod.lower()
        if lp.mode == "per_unit":
            return (spec_lod or lp.default_lod).lower()
        dist = math.hypot(x_m - lp.roi_xy[0], y_m - lp.roi_xy[1])
        frad = math.radians(lp.flow_dir_deg)
        u_hat = np.array([math.cos(frad), math.sin(frad)])
        rel = np.array([lp.roi_xy[0] - x_m, lp.roi_xy[1] - y_m])
        down_proj = float(np.dot(rel, u_hat))
        cross_w = abs(-rel[0] * u_hat[1] + rel[1] * u_hat[0])
        in_wake = bool(down_proj > 0.0 and down_proj < 44.0 and cross_w < 10.5)
        return "lod1" if dist <= lp.r_near_m else ("lod2" if (dist <= lp.r_mid_m or in_wake) else "lod3")

    def _resolve_seated_unit_ports(self) -> Dict[str, Dict[str, Any]]:
        """Pre-computes terrain-seated world ENU `SemanticPortSpec` contracts for all base equipment units."""
        terrain = self.scene_spec.seabed
        info: Dict[str, Dict[str, Any]] = {}
        for u in self.scene_spec.units:
            sp_s = copy.deepcopy(u.spec)
            is_jmp = sp_s.asset_kind.upper() == "SPOOL_JUMPER"
            mud_mx = max(0.0, sp_s.mudmat.margin_x) if sp_s.mudmat.enable_mudmat else 0.0
            mud_my = max(0.0, sp_s.mudmat.margin_y) if sp_s.mudmat.enable_mudmat else 0.0
            gsx = sp_s.envelope.span_x + 2.0 * mud_mx
            gsy = sp_s.envelope.span_y + 2.0 * mud_my
            z_bmin, z_bmax = _sample_rotated_footprint_seabed(terrain, u.x_m, u.y_m, gsx, gsy, u.yaw_deg)
            if not is_jmp:
                sp_s.envelope.datum_z = round(z_bmax, 5)
                sp_s.envelope.embed_depth_m = 0.0 if terrain.is_flat() else round((z_bmax - z_bmin) + 0.22, 5)
            lod_u = self._resolve_unit_lod(u.x_m, u.y_m, sp_s.policy.lod, u.lod_override)
            ir = create_asset(sp_s).compile_ir(lod_override=lod_u)

            fp_local = shp_box(-0.5 * gsx, -0.5 * gsy, 0.5 * gsx, 0.5 * gsy)
            fp_world = shp_translate(shp_rotate(fp_local, u.yaw_deg, origin=(0, 0)), xoff=u.x_m, yoff=u.y_m)
            z_top_est = sp_s.envelope.datum_z + sp_s.envelope.frame_elevation_z + sp_s.envelope.frame_height_z + (
                sp_s.core.mandrel_protrusion_z if sp_s.core.enable_axial_column else 0.0
            )

            ports_spec_w: Dict[str, SemanticPortSpec] = {}
            for pk, pspec in ir.ports.items():
                ports_spec_w[pk] = pspec.transformed_to_world(u.x_m, u.y_m, u.yaw_deg, owner_unit_id=u.unit_id)

            info[u.unit_id] = {
                "placement": u,
                "assigned_lod": lod_u,
                "datum_z": sp_s.envelope.datum_z,
                "footprint_poly": fp_world,
                "z_top_est_m": z_top_est,
                "ports_spec_world": ports_spec_w,
            }
        return info

    def _synthesize_pipeline_units(
        self, port_lookup: Dict[str, Dict[str, Any]]
    ) -> Tuple[List[PlacedFieldUnit], List[Dict[str, Any]], Dict[str, Tuple[str, str, float]], List[str]]:
        terrain = self.scene_spec.seabed
        vpol = self.scene_spec.validation_policy
        pipe_units: List[PlacedFieldUnit] = []
        conn_records: List[Dict[str, Any]] = []
        jumper_host_map: Dict[str, Tuple[str, str, float]] = {}
        routing_violations: List[str] = []
        occupied_faces = set()

        for pl in self.scene_spec.pipelines:
            u_a = port_lookup[pl.from_unit]
            u_b = port_lookup[pl.to_unit]
            if pl.from_port not in u_a["ports_spec_world"]:
                avail = sorted(u_a["ports_spec_world"].keys())
                raise ValueError(
                    f"Pipeline '{pl.link_id}': port '{pl.from_port}' not found on unit '{pl.from_unit}'. Available: {avail}"
                )
            if pl.to_port not in u_b["ports_spec_world"]:
                avail = sorted(u_b["ports_spec_world"].keys())
                raise ValueError(
                    f"Pipeline '{pl.link_id}': port '{pl.to_port}' not found on unit '{pl.to_unit}'. Available: {avail}"
                )

            sp_a: SemanticPortSpec = u_a["ports_spec_world"][pl.from_port]
            sp_b: SemanticPortSpec = u_b["ports_spec_world"][pl.to_port]
            for uid, port in ((pl.from_unit, sp_a), (pl.to_unit, sp_b)):
                key = (uid, tuple(round(v, 6) for v in port.face_center_xyz_m))
                if key in occupied_faces:
                    raise ValueError(f"Pipeline '{pl.link_id}' reuses an occupied port face on '{uid}'")
                occupied_faces.add(key)
            pa = np.array(sp_a.face_center_xyz_m, dtype=np.float64)
            pb = np.array(sp_b.face_center_xyz_m, dtype=np.float64)
            na = np.array(sp_a.outward_normal_xyz, dtype=np.float64)
            nb = np.array(sp_b.outward_normal_xyz, dtype=np.float64)

            # 1. Check bore & semantic compatibility (`P0-01`)
            bore_tol = pl.bore_tol_m if pl.bore_tol_m is not None else vpol.max_port_bore_mismatch_m
            bore_err_a = abs(pl.pipe_diameter_m - sp_a.nominal_bore_m)
            bore_err_b = abs(pl.pipe_diameter_m - sp_b.nominal_bore_m)
            if bore_err_a > bore_tol + 1e-6:
                routing_violations.append(
                    f"Pipeline '{pl.link_id}' bore mismatch at {pl.from_unit}:{pl.from_port}: "
                    f"pipe={pl.pipe_diameter_m:.3f} m vs port={sp_a.nominal_bore_m:.3f} m (tol {bore_tol:.3f} m)"
                )
            if bore_err_b > bore_tol + 1e-6:
                routing_violations.append(
                    f"Pipeline '{pl.link_id}' bore mismatch at {pl.to_unit}:{pl.to_port}: "
                    f"pipe={pl.pipe_diameter_m:.3f} m vs port={sp_b.nominal_bore_m:.3f} m (tol {bore_tol:.3f} m)"
                )
            if sp_a.compatible_kinds and "pipeline_end" not in sp_a.compatible_kinds:
                routing_violations.append(f"Port '{pl.from_unit}:{pl.from_port}' ({sp_a.port_kind}) is not pipeline-compatible")
            if sp_b.compatible_kinds and "pipeline_end" not in sp_b.compatible_kinds:
                routing_violations.append(f"Port '{pl.to_unit}:{pl.to_port}' ({sp_b.port_kind}) is not pipeline-compatible")

            # 2. Check outward port normal orientation: ports must NOT face away from the connecting corridor!
            vec_ab_3d = pb - pa
            raw_dist_xy = float(np.linalg.norm(vec_ab_3d[:2]))
            if raw_dist_xy <= 2.0 * pl.standoff_m + 0.90:
                raise ValueError(
                    f"Pipeline '{pl.link_id}': horizontal distance between ports ({raw_dist_xy:.2f} m) is too short for standoff ({pl.standoff_m} m)"
                )
            dir_xy = vec_ab_3d[:2] / raw_dist_xy

            # Step standoff out along EACH port's actual outward normal in XY when horizontal,
            # so non-collinear / yaw-rotated ports exit cleanly along their true nozzle axis before turning onto the trunk!
            na_xy_norm = float(np.linalg.norm(na[:2]))
            nb_xy_norm = float(np.linalg.norm(nb[:2]))
            if na_xy_norm > 0.25:
                na_xy_hat = na[:2] / na_xy_norm
                facing_a_deg = math.degrees(math.acos(float(np.clip(np.dot(na_xy_hat, dir_xy), -1.0, 1.0))))
                if facing_a_deg > vpol.max_port_facing_deviation_deg:
                    routing_violations.append(
                        f"Pipeline '{pl.link_id}': source port {pl.from_unit}:{pl.from_port} faces away from target "
                        f"(deviation {facing_a_deg:.1f} deg > {vpol.max_port_facing_deviation_deg:.1f} deg)"
                    )
            else:
                na_xy_hat = dir_xy
                facing_a_deg = 0.0

            if nb_xy_norm > 0.25:
                nb_xy_hat = nb[:2] / nb_xy_norm
                facing_b_deg = math.degrees(math.acos(float(np.clip(np.dot(nb_xy_hat, -dir_xy), -1.0, 1.0))))
                if facing_b_deg > vpol.max_port_facing_deviation_deg:
                    routing_violations.append(
                        f"Pipeline '{pl.link_id}': destination port {pl.to_unit}:{pl.to_port} faces away from source "
                        f"(deviation {facing_b_deg:.1f} deg > {vpol.max_port_facing_deviation_deg:.1f} deg)"
                    )
            else:
                nb_xy_hat = -dir_xy
                facing_b_deg = 0.0

            half_bundle = 0.5 * pl.bundle_pitch_y_m * max(0, pl.pipe_count - 1) + 1.05 * pl.pipe_diameter_m
            eff_standoff = max(pl.standoff_m, round(half_bundle + 0.36, 5))

            p_start_xy = pa[:2] + na_xy_hat * eff_standoff
            p_end_xy = pb[:2] + nb_xy_hat * eff_standoff
            trunk_vec = p_end_xy - p_start_xy
            span_m = round(float(np.linalg.norm(trunk_vec)), 5)
            if span_m <= 1.05 or float(np.dot(trunk_vec, dir_xy)) <= 0.0:
                raise ValueError(
                    f"Pipeline '{pl.link_id}': net trunk span ({span_m:.2f} m) after port-normal standoff ({eff_standoff:.2f} m) is too short or reversed"
                )
            cx = round(0.5 * float(p_start_xy[0] + p_end_xy[0]), 5)
            cy = round(0.5 * float(p_start_xy[1] + p_end_xy[1]), 5)
            yaw = round(math.degrees(math.atan2(float(trunk_vec[1]), float(trunk_vec[0]))), 4)

            # Check intermediate obstacle along seabed corridor for seabed-supported flowline spools (`P0-01`)
            corridor_line = LineString([(float(p_start_xy[0]), float(p_start_xy[1])), (float(p_end_xy[0]), float(p_end_xy[1]))])
            corridor_poly = corridor_line.buffer(0.5 * pl.bundle_pitch_y_m * max(0, pl.pipe_count - 1) + 0.65 * pl.pipe_diameter_m)
            max_crossed_obstacle_z = -999.0
            for obs_id, obs_info in port_lookup.items():
                if obs_id in (pl.from_unit, pl.to_unit):
                    continue
                if corridor_poly.intersects(obs_info["footprint_poly"]):
                    if pl.pipeline_kind.lower() == "flowline_spool":
                        routing_violations.append(
                            f"Flowline '{pl.link_id}' seabed route is blocked by intermediate equipment '{obs_id}'"
                        )
                    else:
                        max_crossed_obstacle_z = max(max_crossed_obstacle_z, float(obs_info["z_top_est_m"]))

            # Transform target port positions & anti-parallel mating normals into the pipeline's local ENU frame!
            ang = math.radians(yaw)
            ca, sa = math.cos(ang), math.sin(ang)

            def world_to_local_pt(pt_w: np.ndarray) -> List[float]:
                dx_w, dy_w = float(pt_w[0]) - cx, float(pt_w[1]) - cy
                lx = dx_w * ca + dy_w * sa
                ly = -dx_w * sa + dy_w * ca
                return [round(lx, 6), round(ly, 6), round(float(pt_w[2]), 6)]

            def world_to_local_vec(vc_w: np.ndarray) -> List[float]:
                vx_l = float(vc_w[0]) * ca + float(vc_w[1]) * sa
                vy_l = -float(vc_w[0]) * sa + float(vc_w[1]) * ca
                return [round(vx_l, 6), round(vy_l, 6), round(float(vc_w[2]), 6)]

            is_physical = (pl.connection_mode.lower() == "physical_mate")
            pa_local = world_to_local_pt(pa)
            pb_local = world_to_local_pt(pb)
            # Pipeline port outward normal must be `-n_host` so outward normals meet anti-parallel (`angle = 0.0 deg`)!
            n_pipe_l_local = world_to_local_vec(-na)
            n_pipe_r_local = world_to_local_vec(-nb)

            spec_id = pl.link_id.replace("-", "_")
            if pl.pipeline_kind.lower() == "spool_jumper":
                _, z_bed_peak = _sample_rotated_footprint_seabed(terrain, cx, cy, span_m, max(1.5, 2 * half_bundle), yaw)
                hub_l = round(float(pa[2]) + 0.18, 5)
                hub_r = round(float(pb[2]) + 0.18, 5)
                under_pad = (0.66 * pl.pipe_diameter_m + 0.02) if pl.pipe_count > 1 else (0.50 * pl.pipe_diameter_m + 0.02)
                req_z_bed = z_bed_peak + max(pl.min_bridge_clearance_m, vpol.min_jumper_seabed_clearance_m) + under_pad
                req_z_obs = (max_crossed_obstacle_z + vpol.min_jumper_equipment_clearance_m + under_pad) if max_crossed_obstacle_z > -900 else -999.0
                deck_z = round(max(hub_l + 0.95, hub_r + 0.95, req_z_bed, req_z_obs), 5)

                sp_j = RigidSpoolJumperAsset.default_spec(spec_id, span_m=span_m)
                sp_j.envelope.datum_z = 0.0
                sp_j.envelope.span_y = round(
                    max(0.65, pl.bundle_pitch_y_m * (pl.pipe_count - 1) + 2.2 * pl.pipe_diameter_m), 5
                )
                sp_j.policy.seabed_patch_size_m = round(span_m + 2.0 * eff_standoff + 2.5, 4)
                sp_j.custom_params.update({
                    "jumper_span_m": span_m,
                    "hub_anchor_z_m": round(0.5 * (hub_l + hub_r), 5),
                    "hub_anchor_z_left_m": hub_l,
                    "hub_anchor_z_right_m": hub_r,
                    "bridge_elevation_z_m": deck_z,
                    "pipe_diameter_m": round(pl.pipe_diameter_m, 5),
                    "pipe_count": int(pl.pipe_count),
                    "bundle_pitch_y_m": round(pl.bundle_pitch_y_m, 5),
                    "enable_end_flanges": bool(pl.enable_end_flanges),
                    "host_flange_radius_left_m": sp_a.flange_outer_radius_m,
                    "host_flange_radius_right_m": sp_b.flange_outer_radius_m,
                    "host_bore_left_m": pl.pipe_diameter_m,
                    "host_bore_right_m": pl.pipe_diameter_m,
                })
                if is_physical:
                    sp_j.custom_params.update({
                        "tiein_target_left_local_xyz_m": pa_local,
                        "tiein_target_right_local_xyz_m": pb_local,
                        "tiein_outward_normal_left_xyz": n_pipe_l_local,
                        "tiein_outward_normal_right_xyz": n_pipe_r_local,
                    })
                pipe_units.append(
                    PlacedFieldUnit(
                        unit_id=pl.link_id,
                        spec=sp_j,
                        x_m=cx,
                        y_m=cy,
                        yaw_deg=yaw,
                        is_jumper=True,
                        lod_override=pl.lod_override,
                    )
                )
                jumper_host_map[pl.link_id] = (pl.from_unit, pl.to_unit, eff_standoff + 0.45)
            else:
                req_sy = max(0.96, pl.bundle_pitch_y_m * (pl.pipe_count - 1) + 2.4 * pl.pipe_diameter_m if pl.pipe_count > 1 else 0.96)
                sp_f = SeabedFlowlineSpoolAsset.default_spec(spec_id, length_m=span_m)
                sp_f.envelope.span_y = round(req_sy, 5)
                sp_f.policy.seabed_patch_size_m = round(span_m + 2.0 * eff_standoff + 3.0, 4)
                _, z_bmax_f = _sample_rotated_footprint_seabed(terrain, cx, cy, span_m, sp_f.envelope.span_y, yaw)
                min_port_z = min(float(pa[2]), float(pb[2]))
                cz_rel = round(max(0.5 * pl.pipe_diameter_m + 0.16, min_port_z - z_bmax_f), 5)
                # In local coordinates of seated unit, `z_local` uses `datum_z = round(z_bmax_f, 5)`!
                seated_dz_f = round(z_bmax_f, 5)
                sp_f.custom_params.update({
                    "spool_length_m": span_m,
                    "pipe_diameter_m": round(pl.pipe_diameter_m, 5),
                    "pipe_count": int(pl.pipe_count),
                    "bundle_pitch_y_m": round(pl.bundle_pitch_y_m, 5),
                    "centerline_z_m": cz_rel,
                    "port_z_left_rel_m": round(float(pa[2]) - seated_dz_f, 6),
                    "port_z_right_rel_m": round(float(pb[2]) - seated_dz_f, 6),
                    "enable_end_flanges": bool(pl.enable_end_flanges),
                    "flange_outer_radius_m": round(0.88 * pl.pipe_diameter_m, 5),
                    "host_flange_radius_left_m": sp_a.flange_outer_radius_m,
                    "host_flange_radius_right_m": sp_b.flange_outer_radius_m,
                    "host_bore_left_m": pl.pipe_diameter_m,
                    "host_bore_right_m": pl.pipe_diameter_m,
                })
                if is_physical:
                    sp_f.custom_params.update({
                        "tiein_target_left_local_xyz_m": [pa_local[0], pa_local[1], round(float(pa[2]), 6)],
                        "tiein_target_right_local_xyz_m": [pb_local[0], pb_local[1], round(float(pb[2]), 6)],
                        "tiein_outward_normal_left_xyz": n_pipe_l_local,
                        "tiein_outward_normal_right_xyz": n_pipe_r_local,
                    })
                pipe_units.append(
                    PlacedFieldUnit(
                        unit_id=pl.link_id,
                        spec=sp_f,
                        x_m=cx,
                        y_m=cy,
                        yaw_deg=yaw,
                        is_jumper=False,
                        lod_override=pl.lod_override,
                    )
                )

            conn_records.append({
                "link_id": pl.link_id,
                "pipeline_kind": pl.pipeline_kind.lower(),
                "connection_mode": pl.connection_mode.lower(),
                "from_unit": pl.from_unit,
                "from_port": pl.from_port,
                "to_unit": pl.to_unit,
                "to_port": pl.to_port,
                "from": f"{pl.from_unit}:{pl.from_port}",
                "to": f"{pl.to_unit}:{pl.to_port}",
                "pipe_count": pl.pipe_count,
                "pipe_diameter_m": pl.pipe_diameter_m,
                "min_bridge_clearance_req_m": pl.min_bridge_clearance_m if pl.pipeline_kind.lower() == "spool_jumper" else None,
                "safe_standoff_m": round(eff_standoff, 5),
                "trunk_span_m": span_m,
                "yaw_deg": yaw,
                "pos_tol_m": pl.pos_tol_m if pl.pos_tol_m is not None else vpol.max_port_pos_residual_m,
                "angle_tol_deg": pl.angle_tol_deg if pl.angle_tol_deg is not None else vpol.max_port_angle_residual_deg,
                "bore_tol_m": bore_tol,
                "facing_deviation_from_deg": round(facing_a_deg, 3),
                "facing_deviation_to_deg": round(facing_b_deg, 3),
            })

        return pipe_units, conn_records, jumper_host_map, routing_violations

    def _verify_compiled_pipeline_joints(
        self,
        frep: Dict[str, Any],
        conn_records: List[Dict[str, Any]],
    ) -> List[str]:
        """
        Independently audits every compiled pipeline joint against its SPECIFIC designated
        `from_unit:from_port` and `to_unit:to_port` in world coordinates & compiled 3D triangle
        meshes (`P0-01` items 4, 6, 9, 10, 11).
        """
        vpol = self.scene_spec.validation_policy
        urep_by_id = {u["unit_id"]: u for u in frep["units"]}
        ir_by_id = {unit.unit_id: ir for unit, ir, _ in frep["unit_irs"]}
        mesh_by_id = {uid: (vw, fw, lod) for (uid, lod, vw, fw) in frep["world_meshes"]}
        joint_violations: List[str] = []

        for rec in conn_records:
            lid = rec["link_id"]
            fu, fp = rec["from_unit"], rec["from_port"]
            tu, tp = rec["to_unit"], rec["to_port"]

            host_a = urep_by_id[fu]["semantic_ports_world"][fp]
            host_b = urep_by_id[tu]["semantic_ports_world"][tp]
            pipe_l = urep_by_id[lid]["semantic_ports_world"]["port_left"]
            pipe_r = urep_by_id[lid]["semantic_ports_world"]["port_right"]

            pa = np.array(host_a["face_center_xyz_m"], dtype=np.float64)
            pb = np.array(host_b["face_center_xyz_m"], dtype=np.float64)
            pl_pt = np.array(pipe_l["face_center_xyz_m"], dtype=np.float64)
            pr_pt = np.array(pipe_r["face_center_xyz_m"], dtype=np.float64)

            na = np.array(host_a["outward_normal_xyz"], dtype=np.float64)
            nb = np.array(host_b["outward_normal_xyz"], dtype=np.float64)
            nl = np.array(pipe_l["outward_normal_xyz"], dtype=np.float64)
            nr = np.array(pipe_r["outward_normal_xyz"], dtype=np.float64)

            pos_res_from = float(np.linalg.norm(pl_pt - pa))
            pos_res_to = float(np.linalg.norm(pr_pt - pb))
            def angle(a, b):
                norm = float(np.linalg.norm(a) * np.linalg.norm(b))
                if norm <= 1e-12:
                    raise ValueError(f"Invalid normal on link {lid}")
                return math.degrees(math.acos(float(np.clip(-np.dot(a, b) / norm, -1.0, 1.0))))

            ang_res_from = angle(nl, na)
            ang_res_to = angle(nr, nb)
            bore_err_from = abs(float(pipe_l["nominal_bore_m"]) - float(host_a["nominal_bore_m"]))
            bore_err_to = abs(float(pipe_r["nominal_bore_m"]) - float(host_b["nominal_bore_m"]))
            pos_tol = float(rec["pos_tol_m"])
            ang_tol = float(rec["angle_tol_deg"])
            bore_tol = float(rec["bore_tol_m"])
            proxy_off_from = float(host_a.get("lod_boundary_offset_m", 0.0))
            proxy_off_to = float(host_b.get("lod_boundary_offset_m", 0.0))
            vp, fp_m, _ = mesh_by_id[lid]
            va, fa_m, _ = mesh_by_id[fu]
            vb, fb_m, _ = mesh_by_id[tu]

            # Whole-object proximity is useful for a reserved layout, never proof of mating.
            local_a = local_b = None
            if rec["connection_mode"] == "reserved_layout":
                mesh_gap_from, wit_from = min_surface_distance_between_meshes(vp, fp_m, va, fa_m)
                mesh_gap_to, wit_to = min_surface_distance_between_meshes(vp, fp_m, vb, fb_m)
                status = "RESERVED"
                if not vpol.allow_reserved_disconnected:
                    joint_violations.append(
                        f"Pipeline '{lid}' is in RESERVED layout mode (unconnected gaps: {mesh_gap_from*1000:.2f} mm / {mesh_gap_to*1000:.2f} mm)"
                    )
            else:
                local_a = audit_port_mate(va, fa_m, vp, fp_m, host_a, pipe_l, vpol.max_port_mesh_gap_m, ang_tol)
                local_b = audit_port_mate(vb, fb_m, vp, fp_m, host_b, pipe_r, vpol.max_port_mesh_gap_m, ang_tol)
                mesh_gap_from, mesh_gap_to = local_a["gap_m"], local_b["gap_m"]
                wit_from = local_a.get("witness_xyz_m")
                wit_to = local_b.get("witness_xyz_m")
                prefix = "jumper_bridge_" if rec["pipeline_kind"] == "spool_jumper" else "flowline_main_pipe_"
                rec["compiled_pipe_count"] = sum(p.name.startswith(prefix) for p in ir_by_id[lid].primitives)
                ok_joint = (
                    local_a["passed"] and local_b["passed"]
                    and pos_res_from <= pos_tol
                    and pos_res_to <= pos_tol
                    and rec["compiled_pipe_count"] == rec["pipe_count"]
                    and pipe_l["bundle_count"] == host_a["bundle_count"] == 1
                    and pipe_r["bundle_count"] == host_b["bundle_count"] == 1
                    and all(not p.get("compatible_kinds") or host["port_kind"] in p["compatible_kinds"]
                            for p, host in ((pipe_l, host_a), (pipe_r, host_b)))
                    and ang_res_from <= ang_tol + 1e-4
                    and ang_res_to <= ang_tol + 1e-4
                    and bore_err_from <= bore_tol + 1e-6
                    and bore_err_to <= bore_tol + 1e-6
                )
                status = "CONNECTED" if ok_joint else "DISCONNECTED"
                if not ok_joint:
                    joint_violations.append(
                        f"Pipeline '{lid}' failed physical mating check ({fu}:{fp} -> {tu}:{tp}): "
                        f"pos_res=({pos_res_from*1000:.3f}, {pos_res_to*1000:.3f}) mm, "
                        f"local_gap_m=({mesh_gap_from}, {mesh_gap_to}), faces=({local_a['reason']}, {local_b['reason']}), "
                        f"ang_res=({ang_res_from:.2f}, {ang_res_to:.2f}) deg"
                    )

            rec.update({
                "connection_status": status,
                "host_from_port_enu_m": [round(float(v), 5) for v in pa],
                "host_to_port_enu_m": [round(float(v), 5) for v in pb],
                "pipeline_left_port_enu_m": [round(float(v), 5) for v in pl_pt],
                "pipeline_right_port_enu_m": [round(float(v), 5) for v in pr_pt],
                "port_pos_residual_from_m": round(pos_res_from, 6),
                "port_pos_residual_to_m": round(pos_res_to, 6),
                "port_angle_residual_from_deg": round(ang_res_from, 4),
                "port_angle_residual_to_deg": round(ang_res_to, 4),
                "port_bore_mismatch_from_m": round(bore_err_from, 5),
                "port_bore_mismatch_to_m": round(bore_err_to, 5),
                "mesh_surface_gap_from_m": mesh_gap_from,
                "mesh_surface_gap_to_m": mesh_gap_to,
                "mesh_contact_witness_from_xyz_m": list(wit_from) if wit_from is not None else None,
                "mesh_contact_witness_to_xyz_m": list(wit_to) if wit_to is not None else None,
                "local_face_from": local_a,
                "local_face_to": local_b,
                "standoff_gap_from_m": round(pos_res_from, 6),
                "standoff_gap_to_m": round(pos_res_to, 6),
                "virtual_lod_proxy_from": bool(host_a.get("is_virtual_lod_proxy", False)),
                "virtual_lod_proxy_to": bool(host_b.get("is_virtual_lod_proxy", False)),
                "lod_boundary_offset_from_m": proxy_off_from,
                "lod_boundary_offset_to_m": proxy_off_to,
            })

        return joint_violations

    def build_and_validate(
        self,
        comsol_target_version: str = "6.4",
        strict: bool = False,
    ) -> Dict[str, Any]:
        self.scene_spec.validate()  # Mutable specs may have changed since construction.
        port_lookup = self._resolve_seated_unit_ports()
        base_placed = [
            PlacedFieldUnit(
                unit_id=u.unit_id,
                spec=u.spec,
                x_m=u.x_m,
                y_m=u.y_m,
                yaw_deg=u.yaw_deg,
                is_jumper=(u.spec.asset_kind.upper() == "SPOOL_JUMPER"),
                lod_override=u.lod_override,
            )
            for u in self.scene_spec.units
        ]
        routed_pipes, conn_records, jumper_host_map, routing_violations = self._synthesize_pipeline_units(port_lookup)
        all_placed = base_placed + routed_pipes

        lp = self.scene_spec.lod_policy
        vpol = self.scene_spec.validation_policy
        frep = compile_and_audit_field(
            units=all_placed,
            roi_xy=lp.roi_xy,
            flow_dir_deg=lp.flow_dir_deg,
            r_near_m=lp.r_near_m,
            r_mid_m=lp.r_mid_m,
            domain_box_xy=self.scene_spec.domain_box_xy,
            bg_elements=lp.bg_elements,
            terrain=self.scene_spec.seabed,
            lod_mode=lp.mode,
            default_lod=lp.default_lod,
            comsol_target_version=comsol_target_version,
            include_standalone_main=True,
            jumper_host_map=jumper_host_map,
            validation_policy=asdict(vpol),
        )

        joint_violations = self._verify_compiled_pipeline_joints(frep, conn_records)

        violations = routing_violations + joint_violations + frep["violations"]
        j_clr_by_id = {d["jumper_id"]: d for d in frep["jumper_clearance_details"]}
        for rec in conn_records:
            req_b = rec.get("min_bridge_clearance_req_m")
            if req_b is not None:
                if rec["link_id"] not in j_clr_by_id:
                    violations.append(f"Missing clearance audit for {rec['link_id']}")
                    continue
                act_b = j_clr_by_id[rec["link_id"]]["min_seabed_clearance_m"]
                rec["measured_bridge_seabed_clearance_m"] = act_b
                if act_b < req_b:
                    violations.append(
                        f"Jumper '{rec['link_id']}' measured seabed clearance {act_b:.3f} m < link requirement {req_b:.3f} m"
                    )

        max_pos_res = max(
            (max(r["port_pos_residual_from_m"], r["port_pos_residual_to_m"]) for r in conn_records),
            default=0.0,
        )
        gaps = [r[k] for r in conn_records for k in ("mesh_surface_gap_from_m", "mesh_surface_gap_to_m")]
        max_mesh_gap = None if None in gaps else max(gaps, default=0.0)
        max_ang_res = max(
            (max(r["port_angle_residual_from_deg"], r["port_angle_residual_to_deg"]) for r in conn_records),
            default=0.0,
        )

        frep["scene_id"] = self.scene_spec.scene_id
        frep["description"] = self.scene_spec.description
        frep["framework_version"] = "3.12.0"
        frep["coordinate_frame"] = COORDINATE_FRAME
        frep["unit_system"] = UNIT_SYSTEM
        frep["domain_box_xy_m"] = list(self.scene_spec.domain_box_xy)
        frep["seabed_params"] = self.scene_spec.seabed.to_dict()
        frep["seabed_is_flat"] = self.scene_spec.seabed.is_flat()
        frep["validation_policy"] = asdict(vpol)
        frep["pipeline_connections"] = conn_records
        frep["max_port_pos_residual_m"] = round(max_pos_res, 6)
        frep["max_port_mesh_surface_gap_m"] = max_mesh_gap
        frep["within_configured_budget"] = (frep["graded_elements"] <= vpol.max_graded_elements
                                             and frep["estimated_ram_graded_gb"] <= vpol.max_estimated_ram_gb)
        frep["max_port_angle_residual_deg"] = round(max_ang_res, 4)
        frep["violations"] = violations
        frep["scene_passed_all_checks"] = len(violations) == 0

        if strict and violations:
            raise ValueError(
                f"Scene '{self.scene_spec.scene_id}' failed {len(violations)} validation check(s): {'; '.join(violations)}"
            )
        return frep

    def export_bundle(
        self,
        out_dir: str,
        comsol_target_version: str = "6.4",
        export_per_unit_stls: bool = True,
        render_preview: bool = True,
        strict: bool = True,
    ) -> Dict[str, Any]:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)

        # Build & audit first; if strict fails, quarantine diagnostic report ONLY to `_diagnostics_failed/`
        # and NEVER write formal deliverable STLs / STEP / Java into `out_p` (`P1-09`)!
        rep = self.build_and_validate(comsol_target_version=comsol_target_version, strict=False)
        if not rep["scene_passed_all_checks"]:
            diag_dir = out_p / "_diagnostics_failed"
            diag_dir.mkdir(parents=True, exist_ok=True)
            clean_fail = {
                k: v for k, v in rep.items()
                if k not in ("world_meshes", "unit_irs", "whole_field_comsol_java", "whole_field_step_py", "terrain")
            }
            (diag_dir / "scene_failed_audit.json").write_text(
                json.dumps(clean_fail, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            if render_preview:
                render_scene_engineering_preview(rep, str(diag_dir / "scene_failed_preview.png"))
            if not strict:
                clean_fail["exported_files"] = {}
                clean_fail["audit_report_path"] = str(diag_dir / "scene_failed_audit.json")
                return clean_fail
            raise ValueError(
                f"Export blocked for scene '{self.scene_spec.scene_id}' ({len(rep['violations'])} violation(s)): "
                + "; ".join(rep["violations"])
            )

        stl_rel_paths = export_field_stl_bundle(
            str(out_p),
            rep,
            domain_box_xy=self.scene_spec.domain_box_xy,
            terrain=self.scene_spec.seabed,
            export_per_unit_stls=export_per_unit_stls,
            relative_paths_in_return=True,
        )

        ir_dir = out_p / "units_ir"
        ir_dir.mkdir(parents=True, exist_ok=True)
        ir_rel_paths = {}
        for u, ir, dz in rep["unit_irs"]:
            rel_ip = f"units_ir/{sanitize_file_stem(u.unit_id)}_{ir.lod}_ir.json"
            ip = out_p / rel_ip
            payload = ir.to_dict()
            payload["world_placement_enu"] = {"x_m": u.x_m, "y_m": u.y_m, "yaw_deg": u.yaw_deg, "seated_datum_z_m": dz}
            ip.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            ir_rel_paths[u.unit_id] = rel_ip

        max_wz = max((float(vw[:, 2].max()) for (_id, _l, vw, _fw) in rep["world_meshes"]), default=8.5)
        scene_java = emit_whole_field_comsol_java(
            rep["unit_irs"],
            domain_box_xy=self.scene_spec.domain_box_xy,
            terrain=self.scene_spec.seabed,
            max_structure_z_m=max_wz,
            class_name="BuildSubseaSceneCOMSOL",
            comsol_target_version=comsol_target_version,
            include_standalone_main=True,
        )
        p_java_scene = out_p / "BuildSubseaSceneCOMSOL.java"
        p_java_legacy = out_p / "BuildWholeFieldCOMSOL.java"
        p_step = out_p / "build_whole_field_step.py"
        p_java_scene.write_text(scene_java, encoding="utf-8")
        p_java_legacy.write_text(rep["whole_field_comsol_java"], encoding="utf-8")
        p_step.write_text(rep["whole_field_step_py"], encoding="utf-8")

        preview_rel = None
        if render_preview:
            png_target = out_p / "scene_layout_preview.png"
            if render_scene_engineering_preview(rep, str(png_target)):
                preview_rel = "scene_layout_preview.png"

        # Store STRICTLY relative paths inside `scene_audit_report.json` (`P2-06`)!
        clean_rep = {
            k: v
            for k, v in rep.items()
            if k not in ("world_meshes", "unit_irs", "whole_field_comsol_java", "whole_field_step_py", "terrain")
        }
        clean_rep["exported_files_relative"] = {
            "stls": stl_rel_paths,
            "unit_irs": ir_rel_paths,
            "comsol_java_standalone": "BuildSubseaSceneCOMSOL.java",
            "comsol_java_whole_field": "BuildWholeFieldCOMSOL.java",
            "build123d_step_script": "build_whole_field_step.py",
            "preview_png": preview_rel,
        }
        p_audit = out_p / "scene_audit_report.json"
        p_audit.write_text(json.dumps(clean_rep, indent=2, ensure_ascii=False), encoding="utf-8")

        # Return resolved paths in the in-memory Python dict for direct caller convenience (`test_66`)
        abs_stls = {
            k: ({uk: str(out_p / uv) for uk, uv in v.items()} if isinstance(v, dict) else str(out_p / v))
            for k, v in stl_rel_paths.items()
        }
        clean_rep["exported_files"] = {
            "stls": abs_stls,
            "unit_irs": {uk: str(out_p / uv) for uk, uv in ir_rel_paths.items()},
            "comsol_java_standalone": str(p_java_scene),
            "comsol_java_whole_field": str(p_java_legacy),
            "build123d_step_script": str(p_step),
            "preview_png": str(out_p / preview_rel) if preview_rel else None,
        }
        clean_rep["audit_report_path"] = str(p_audit)
        return clean_rep


def render_scene_engineering_preview(scene_report: Dict[str, Any], out_png_path: str) -> bool:
    """
    Renders a 4-panel engineering preview based on `scene_report` and
    `validation_policy` (zero hardcoded PASS/0.00 strings, and explicit visual distinction between
    physically mated CONNECTED pipelines vs RESERVED/DISCONNECTED links) (`P0-03`).
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    except Exception:
        return False

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(16.2, 10.2), dpi=165)
    fig.patch.set_facecolor("#F8FAFC")
    sid = scene_report.get("scene_id", "SUBSEA_SCENE")
    passed = bool(scene_report.get("scene_passed_all_checks", False))
    badge = "SCENE CHECKS PASS" if passed else f"FAIL ({len(scene_report.get('violations', []))} VIOLATIONS)"
    fig.suptitle(
        f"regsolid_fw v3.12 海底采油树场景参数化几何生成、真实端口对接与多门禁验收图谱 ({sid} · {badge})",
        fontsize=13.5, fontweight="bold", color="#0F172A" if passed else "#991B1B", y=0.972,
    )

    lod_palette = {"lod1": "#0D9488", "lod2": "#0284C7", "lod3": "#D97706"}
    bf: BathymetryField = scene_report["terrain"]
    x0, x1, y0, y1 = scene_report["domain_box_xy_m"]
    vpol = scene_report.get("validation_policy", {})

    # Panel 1: 3D Isometric Multi-Component Assembly
    ax3d = fig.add_subplot(2, 2, 1, projection="3d")
    ax3d.set_facecolor("#FFFFFF")
    gx = np.linspace(x0, x1, 36)
    gy = np.linspace(y0, y1, 28)
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    GZ = bf.elevation_grid(gx, gy)
    ax3d.plot_surface(GX, GY, GZ, cmap="ocean", alpha=0.28, linewidth=0, antialiased=True)

    for _uid, lod, vw, fw in scene_report["world_meshes"]:
        step = max(1, len(fw) // 1000)
        tris = vw[fw[::step]]
        col = Poly3DCollection(tris, facecolor=lod_palette.get(lod, "#0D9488"), edgecolor="#0F172A", linewidths=0.11, alpha=0.88 if lod != "lod3" else 0.50)
        ax3d.add_collection3d(col)

    for idx_u, u in enumerate(scene_report["units"]):
        if u["asset_kind"] in ("SPOOL_JUMPER", "FLOWLINE_SPOOL"):
            continue
        ax3d.text(u["x_m"], u["y_m"], u["compiled_z_max_m"] + 0.45 + 0.22 * (idx_u % 2), u["unit_id"], fontsize=7.3, fontweight="bold", color="#0F172A", ha="center")

    span_max = max(x1 - x0, y1 - y0)
    cx_m, cy_m = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    ax3d.set_xlim(cx_m - 0.48 * span_max, cx_m + 0.48 * span_max)
    ax3d.set_ylim(cy_m - 0.48 * span_max, cy_m + 0.48 * span_max)
    z_lo = float(np.min(GZ)) - 0.5
    z_hi = max((u["compiled_z_max_m"] for u in scene_report["units"]), default=5.0) + 1.8
    ax3d.set_zlim(z_lo, max(z_lo + 8.0, z_hi))
    ax3d.view_init(elev=25, azim=-54)
    ax3d.set_title("三维水密单壳实体与端口过渡接管总览 (绿=LOD-1 · 蓝=LOD-2 · 橙=LOD-3多孔域)", fontsize=10.0, fontweight="bold")
    ax3d.set_xlabel("东向 X (m)", fontsize=8.5)
    ax3d.set_ylabel("北向 Y (m)", fontsize=8.5)
    ax3d.set_zlabel("高程 Z (m)", fontsize=8.5)

    # Panel 2: XY Planform Layout & Actual Mated Port Markers (solid green when CONNECTED, red dashed ONLY if disconnected!)
    ax_xy = fig.add_subplot(2, 2, 2)
    gx2 = np.linspace(x0, x1, 80)
    gy2 = np.linspace(y0, y1, 64)
    Z2 = bf.elevation_grid(gx2, gy2)
    if bf.is_flat():
        ax_xy.set_facecolor("#E0F2FE")
    else:
        cf = ax_xy.contourf(gx2, gy2, Z2.T, levels=14, cmap="GnBu", alpha=0.72)
        plt.colorbar(cf, ax=ax_xy, fraction=0.045, pad=0.03, label="海床高程 z_bed (m)")

    for conn in scene_report.get("pipeline_connections", []):
        p0 = conn["host_from_port_enu_m"]
        p1 = conn["host_to_port_enu_m"]
        pl0 = conn["pipeline_left_port_enu_m"]
        pl1 = conn["pipeline_right_port_enu_m"]
        st = conn.get("connection_status", "DISCONNECTED")
        is_ok = (st == "CONNECTED")
        ax_xy.plot([pl0[0], pl1[0]], [pl0[1], pl1[1]], color="#047857" if is_ok else "#DC2626", lw=2.5, ls="-" if is_ok else ":", zorder=5)
        ax_xy.scatter([p0[0], p1[0]], [p0[1], p1[1]], color="#059669" if is_ok else "#DC2626", s=34, edgecolors="#0F172A", linewidths=0.7, zorder=6)

    placed_xy = []
    for (_uid, lod, vw, _fw), u in zip(scene_report["world_meshes"], scene_report["units"]):
        c = lod_palette.get(lod, "#0D9488")
        bx0, bx1 = float(vw[:, 0].min()), float(vw[:, 0].max())
        by0, by1 = float(vw[:, 1].min()), float(vw[:, 1].max())
        is_pipe = u["asset_kind"] in ("SPOOL_JUMPER", "FLOWLINE_SPOOL")
        rect = plt.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=True, facecolor=c, edgecolor="#0F172A", alpha=0.38 if is_pipe else 0.64, lw=1.1, ls="-", zorder=4 if is_pipe else 5)
        ax_xy.add_patch(rect)
        lx = 0.5 * (bx0 + bx1)
        ly = (by0 - 1.35) if is_pipe else (by1 + 0.75)
        lbl = u["unit_id"] if is_pipe else f"{u['unit_id']} ({u['asset_kind']})"
        for px, py in placed_xy:
            if abs(lx - px) < 9.5 and abs(ly - py) < 2.2:
                ly = py + (2.35 if not is_pipe else -2.35)
        ly = float(np.clip(ly, y0 + 1.2, y1 - 1.4))
        placed_xy.append((lx, ly))
        ax_xy.text(lx, ly, lbl, fontsize=7.3, fontweight="bold", ha="center", color="#0F172A", bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", edgecolor="none", alpha=0.80), zorder=7)

    ax_xy.set_xlim(x0, x1)
    ax_xy.set_ylim(y0, y1)
    ax_xy.grid(True, ls=":", alpha=0.45)
    ax_xy.set_title("XY 俯视总平面布置、实体法兰接合点与海床等高线", fontsize=10.0, fontweight="bold")
    ax_xy.set_xlabel("东向 X (m)", fontsize=9)
    ax_xy.set_ylabel("北向 Y (m)", fontsize=9)

    # Panel 3: XZ Side Elevation Profile
    ax_xz = fig.add_subplot(2, 2, 3)
    ax_xz.set_facecolor("#FFFFFF")
    xs_line = np.linspace(x0, x1, 120)
    z_midline = [bf.elevation(float(xv), 0.0) for xv in xs_line]
    ax_xz.plot(xs_line, z_midline, color="#334155", lw=2.0, label="海床基准剖面 z_bed(x, y=0)")
    ax_xz.fill_between(xs_line, [z - 1.2 for z in z_midline], z_midline, color="#CBD5E1", alpha=0.55)

    placed_xz = []
    for (_uid, lod, vw, _fw), u in zip(scene_report["world_meshes"], scene_report["units"]):
        c = lod_palette.get(lod, "#0D9488")
        bx0, bx1 = float(vw[:, 0].min()), float(vw[:, 0].max())
        bz0, bz1 = float(vw[:, 2].min()), float(vw[:, 2].max())
        is_pipe = u["asset_kind"] in ("SPOOL_JUMPER", "FLOWLINE_SPOOL")
        rect_z = plt.Rectangle((bx0, bz0), bx1 - bx0, bz1 - bz0, fill=True, facecolor=c, edgecolor="#0F172A", alpha=0.38 if is_pipe else 0.56, lw=1.0, ls="-")
        ax_xz.add_patch(rect_z)
        lx = 0.5 * (bx0 + bx1)
        lz = bz1 + 0.18
        for px, pz in placed_xz:
            if abs(lx - px) < 5.5 and abs(lz - pz) < 0.44:
                lz = pz + 0.48
        placed_xz.append((lx, lz))
        ax_xz.text(lx, lz, u["unit_id"], fontsize=7.3, fontweight="bold", ha="center", color="#0F172A", bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.80))

    ax_xz.set_xlim(x0, x1)
    ax_xz.set_ylim(min(z_midline) - 1.1, z_hi + 1.15)
    ax_xz.grid(True, ls="--", alpha=0.35)
    ax_xz.legend(loc="upper right", fontsize=8.5)
    ax_xz.set_title("XZ 侧视立面包络、井口/防沉板嵌固与跨接管实测净空", fontsize=10.0, fontweight="bold")
    ax_xz.set_xlabel("东向 X (m)", fontsize=9)
    ax_xz.set_ylabel("高程 Z (m)", fontsize=9)

    # Panel 4: Scene checks and estimates
    ax_txt = fig.add_subplot(2, 2, 4)
    ax_txt.axis("off")
    all_single_shell = all(u["shell_count"] == 1 and u["passed_unit_gates"] for u in scene_report["units"])
    conns = scene_report.get("pipeline_connections", [])
    n_conn_ok = sum(1 for c in conns if c.get("connection_status") == "CONNECTED")
    status_str = f"PASS (0 违规)" if passed else f"FAIL ({len(scene_report.get('violations', []))} 项违规)"
    status_col = "#047857" if passed else "#B91C1C"

    gap = scene_report.get("max_port_mesh_surface_gap_m")
    gap_label = "无见证" if gap is None else f"{gap*1000:.3f} mm"
    eq = scene_report.get("min_jumper_equipment_clearance_m")
    bed_label = f"{scene_report['min_jumper_seabed_clearance_m']:.3f} m" if scene_report["jumper_clearance_details"] else "不适用"
    rows = [
        ["验收维度", "实测数值 (Report-Driven)", "SceneValidationPolicy 门禁阈值"],
        ["整体场景门禁状态", status_str, "全部门禁 0 违规"],
        ["坐标与单位契约", f"{scene_report.get('coordinate_frame', 'ENU')} · {scene_report.get('unit_system', 'SI')}", "统一 SI 米 / 度 / 1/m"],
        ["装配单元与 LOD", f"{scene_report['unit_count']} 套 (L1:{scene_report['lod_counts']['lod1']} / L2:{scene_report['lod_counts']['lod2']} / L3:{scene_report['lod_counts']['lod3']})", "支持采油树/井口/阀/法兰/管线/周边"],
        ["单件二流形与单壳", "全部 shell=1 & 坏边=0" if all_single_shell else "存在单件拓扑违规", "shell_count = 1, bad_edges = 0"],
        ["接合数 / 位置 / 局部间隙", f"{n_conn_ok}/{len(conns)} · {scene_report['max_port_pos_residual_m']*1000:.3f} mm / {gap_label}", f"位置 ≤ {vpol['max_port_pos_residual_m']*1000:g} mm · 间隙 ≤ {vpol['max_port_mesh_gap_m']*1000:g} mm"],
        ["违规三维碰撞 / 二维干涉", f"3D: {scene_report['inter_unit_3d_intersections']} 处 / 2D: {scene_report['footprint_collisions']} 处 (净距 {scene_report['min_footprint_clearance_m']:.2f} m)", "违规碰撞 = 0"],
        ["海床贴地最大实测缝隙", f"{scene_report['max_terrain_under_skirt_gap_m'] * 1000.0:.4f} mm (多孔埋深 {scene_report.get('max_illegal_porous_burial_m', 0.0)*1000:.4f} mm)", f"<= {vpol.get('max_under_skirt_gap_m', 0.001)*1000:.2f} mm (含三角形内点)"],
        ["桥段海床净空", bed_label, f"≥ {vpol['min_jumper_seabed_clearance_m']:g} m，另查单链路要求"],
        ["跨越设备净空", "无跨越" if eq is None else f"{eq:.3f} m", f"≥ {vpol['min_jumper_equipment_clearance_m']:g} m"],
        ["COMSOL 网格与估算内存", f"{scene_report['graded_elements']:,} 单元 (估算 {scene_report['estimated_ram_graded_gb']:.2f} GB)", f"<= {vpol.get('max_estimated_ram_gb', 62.0):.1f} GB (分析估算值)"],
    ]
    tbl = ax_txt.table(cellText=rows[1:], colLabels=rows[0], loc="center", cellLoc="left", bbox=[0.0, 0.03, 1.0, 0.90])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.3)
    for (r_i, c_i), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        if r_i == 0:
            cell.set_facecolor("#0F172A")
            cell.get_text().set_color("#FFFFFF")
            cell.get_text().set_weight("bold")
        elif r_i == 1 and c_i == 1:
            cell.set_facecolor("#ECFDF5" if passed else "#FEF2F2")
            cell.get_text().set_color(status_col)
            cell.get_text().set_weight("bold")
        else:
            cell.set_facecolor("#FFFFFF" if r_i % 2 == 1 else "#F1F5F9")
    ax_txt.set_title("场景几何拓扑、真实端口对接、碰撞净空与 COMSOL 估算预算台账", fontsize=10.0, fontweight="bold")

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.945])
    fig.savefig(out_png_path, dpi=165)
    plt.close(fig)
    return True
