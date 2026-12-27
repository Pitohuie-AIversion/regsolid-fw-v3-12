"""
Declarative Control Parameter Schema, Dimension-Aware Unit Normalization & Guardrail Validation Layer.

Coordinate & Unit Contract:
- Coordinate System : Right-handed Cartesian ENU (+X East / primary crossflow, +Y North, +Z Up;
                      yaw_deg is counter-clockwise around +Z; local origin (0, 0, datum_z) sits at
                      the asset footprint center on the local seabed datum).
- Internal Units    : SI meters (m), degrees (deg), inverse meters (1/m).
- Input Units       : Supports `length_unit` in {"m", "cm", "mm"} on JSON/dict deserialization,
                      converting ONLY explicitly supplied dimensional fields via `units.py` (`P1-05`).
"""
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Dict, List, Any
import json

from .units import (
    resolve_length_scale,
    ensure_all_finite_recursive,
    ensure_finite_float,
    ensure_finite_int,
    normalize_asset_dict_to_si,
)

UNIT_SYSTEM = "SI (m, deg, 1/m)"
COORDINATE_FRAME = "Right-Handed ENU (+X East, +Y North, +Z Up)"


class LODLevel(str, Enum):
    LOD1_NEAR = "lod1"   # Full regular analytic solid incl. valves & flanges (8-layer 6 um SST prism)
    LOD2_MID = "lod2"    # Macro bluff wake skeleton, flanges pruned (3-layer 0.8 mm wall-function prism)
    LOD3_FAR = "lod3"    # Anisotropic Forchheimer porous domain + seabed cutout (0 prism)


_VALID_LODS = {"lod1", "lod2", "lod3"}
_VALID_FACES = {"+x", "-x", "+y", "-y"}
_VALID_ACTUATOR_DIRS = {"+x", "-x", "+y", "-y", "+z", "none"}
_VALID_VALVE_KINDS = {"gate", "ball", "choke"}
_VALID_FLANGE_ORIENTATIONS = {"vertical", "horizontal"}
_VALID_NOTCHES = {"none", "BL", "BR", "FL", "FR", "center_slot"}
_VALID_ARM_TOPOLOGIES = {"single_with_hanger", "dual_truss", "direct_pad"}
_VALID_PAYLOAD_KINDS = {"choke_cylinder", "connector_box", "tiein_hub"}
_VALID_TOP_KEYS = {
    "asset_kind", "asset_id", "length_unit", "envelope", "frame", "core",
    "wings", "mudmat", "policy", "custom_params",
}


@dataclass
class EnvelopeParams:
    span_x: float = 2.12
    span_y: float = 1.76
    frame_elevation_z: float = 1.84
    frame_height_z: float = 1.22
    datum_z: float = 0.0
    embed_depth_m: float = 0.0

    def validate(self) -> None:
        ensure_all_finite_recursive(asdict(self), "envelope")
        if self.span_x <= 0.4 or self.span_y <= 0.4:
            raise ValueError(f"Envelope span_x/span_y must be > 0.4 m, got ({self.span_x}, {self.span_y})")
        if self.frame_height_z <= 0.3:
            raise ValueError(f"frame_height_z must be > 0.3 m, got {self.frame_height_z}")
        if self.frame_elevation_z < 0.0:
            raise ValueError(f"frame_elevation_z must be >= 0.0 m, got {self.frame_elevation_z}")
        if self.embed_depth_m < 0.0:
            raise ValueError(f"embed_depth_m must be >= 0.0 m, got {self.embed_depth_m}")


@dataclass
class CantileverPanelSpec:
    face: str = "-x"
    outward_offset_m: float = 0.14
    width_ratio: float = 0.44
    height_ratio: float = 0.62
    shift_along_face: float = 0.26
    shift_vertical: float = 0.05
    bracket_count: int = 2

    def validate(self) -> None:
        ensure_all_finite_recursive(asdict(self), "cantilever_panel")
        if self.face not in _VALID_FACES:
            raise ValueError(f"CantileverPanelSpec.face must be in {_VALID_FACES}, got '{self.face}'")
        if self.outward_offset_m <= 0.02:
            raise ValueError(f"CantileverPanelSpec.outward_offset_m must be > 0.02 m, got {self.outward_offset_m}")
        if not (0.08 <= self.width_ratio <= 1.0) or not (0.08 <= self.height_ratio <= 1.0):
            raise ValueError("CantileverPanelSpec width_ratio/height_ratio must lie in [0.08, 1.0]")
        if not (-0.45 <= float(self.shift_along_face) <= 0.45):
            raise ValueError(f"CantileverPanelSpec.shift_along_face must lie in [-0.45, 0.45], got {self.shift_along_face}")
        if not (-0.42 <= float(self.shift_vertical) <= 0.42):
            raise ValueError(f"CantileverPanelSpec.shift_vertical must lie in [-0.42, 0.42], got {self.shift_vertical}")
        if self.bracket_count < 1:
            raise ValueError("CantileverPanelSpec.bracket_count must be >= 1")


@dataclass
class FlangeSpec:
    """Parametric API 6BX / Grayloc weld-neck or hub flange collar (vertical coaxial or horizontal oriented)."""
    name: str = "wellhead_hub_flange"
    orientation: str = "vertical"   # "vertical" | "horizontal"
    cx_m: float = 0.0
    cy_m: float = 0.0
    cz_m: float = 0.56              # Local Z above datum_z (m)
    yaw_deg: float = 0.0            # Outward axis azimuth in ENU when orientation == "horizontal"
    outer_radius_m: float = 0.34
    neck_radius_m: float = 0.24
    ring_thickness_m: float = 0.085
    hub_length_m: float = 0.080

    def validate(self, min_feat: float) -> None:
        ensure_all_finite_recursive(asdict(self), f"flange[{self.name}]")
        if self.orientation not in _VALID_FLANGE_ORIENTATIONS:
            raise ValueError(
                f"FlangeSpec '{self.name}' orientation must be in {_VALID_FLANGE_ORIENTATIONS}, got '{self.orientation}'"
            )
        if self.neck_radius_m < 0.5 * min_feat:
            raise ValueError(f"FlangeSpec '{self.name}' neck_radius_m ({self.neck_radius_m} m) < {0.5 * min_feat} m")
        if self.outer_radius_m <= self.neck_radius_m + 0.01:
            raise ValueError(
                f"FlangeSpec '{self.name}' outer_radius_m ({self.outer_radius_m} m) must exceed neck_radius_m ({self.neck_radius_m} m) by > 0.01 m"
            )
        if self.ring_thickness_m < min_feat:
            raise ValueError(
                f"FlangeSpec '{self.name}' ring_thickness_m ({self.ring_thickness_m} m) violates min_feature_m ({min_feat} m)"
            )
        if self.hub_length_m < 0.0:
            raise ValueError(f"FlangeSpec '{self.name}' hub_length_m must be >= 0.0 m")
        min_cz = (
            0.5 * self.ring_thickness_m + 0.5 * self.hub_length_m + 0.012
            if self.orientation == "vertical"
            else self.outer_radius_m + 0.012
        )
        if self.cz_m < min_cz:
            raise ValueError(
                f"FlangeSpec '{self.name}' cz_m ({self.cz_m} m) is too low and would intersect seabed datum (min {min_cz:.3f} m)"
            )


@dataclass
class ValveSpec:
    """Parametric Subsea Gate / Ball / Choke Valve Assembly with Hydraulic Actuator & Bore Flanges."""
    name: str = "lower_master_valve"
    valve_kind: str = "gate"        # "gate" | "ball" | "choke"
    cx_m: float = 0.0
    cy_m: float = 0.0
    cz_m: float = 1.25              # Local Z above datum_z (m)
    body_width_m: float = 0.44
    body_height_m: float = 0.36
    actuator_dir: str = "+y"        # "+x" | "-x" | "+y" | "-y" | "+z" | "none"
    actuator_length_m: float = 0.52
    actuator_radius_m: float = 0.14
    flange_outer_radius_m: float = 0.25
    flange_thickness_m: float = 0.055

    def validate(self, min_feat: float) -> None:
        ensure_all_finite_recursive(asdict(self), f"valve[{self.name}]")
        if self.valve_kind not in _VALID_VALVE_KINDS:
            raise ValueError(f"ValveSpec '{self.name}' valve_kind must be in {_VALID_VALVE_KINDS}, got '{self.valve_kind}'")
        if self.actuator_dir not in _VALID_ACTUATOR_DIRS:
            raise ValueError(f"ValveSpec '{self.name}' actuator_dir must be in {_VALID_ACTUATOR_DIRS}, got '{self.actuator_dir}'")
        if self.body_width_m < 1.5 * min_feat or self.body_height_m < 1.5 * min_feat:
            raise ValueError(f"ValveSpec '{self.name}' body dimensions must be >= {1.5 * min_feat:.3f} m")
        if self.cz_m - 0.5 * self.body_height_m < 0.02:
            raise ValueError(f"ValveSpec '{self.name}' protrudes too close to or below seabed datum_z")
        if self.actuator_dir != "none":
            if self.actuator_length_m < min_feat:
                raise ValueError(f"ValveSpec '{self.name}' actuator_length_m must be >= {min_feat} m")
            if self.actuator_radius_m < 0.5 * min_feat:
                raise ValueError(f"ValveSpec '{self.name}' actuator_radius_m must be >= {0.5 * min_feat} m")
        if self.flange_outer_radius_m > 0.0 and self.flange_thickness_m < min_feat:
            raise ValueError(
                f"ValveSpec '{self.name}' flange_thickness_m ({self.flange_thickness_m} m) violates min_feature_m ({min_feat} m)"
            )


@dataclass
class FrameTopologyParams:
    enable_frame: bool = True
    beam_width: float = 0.095
    bays_x: int = 3
    bays_y: int = 1
    floor_cross_bearers: bool = True
    panel_thickness: float = 0.048
    roof_coverage: float = 0.88
    roof_notch: str = "BL"
    side_shields: Dict[str, float] = field(
        default_factory=lambda: {"+x": 0.76, "-x": 0.0, "+y": 0.0, "-y": 0.52}
    )
    cantilever_panels: List[CantileverPanelSpec] = field(default_factory=list)

    def validate(self, env: EnvelopeParams, min_feat: float) -> None:
        ensure_all_finite_recursive(asdict(self), "frame")
        if not self.enable_frame:
            return
        if self.beam_width < min_feat:
            raise ValueError(f"beam_width ({self.beam_width} m) violates min_feature_m ({min_feat} m)")
        if self.panel_thickness < min_feat:
            raise ValueError(f"panel_thickness ({self.panel_thickness} m) violates min_feature_m ({min_feat} m)")
        if self.bays_x < 1 or self.bays_y < 1:
            raise ValueError(f"bays_x/bays_y must be >= 1, got ({self.bays_x}, {self.bays_y})")
        if self.beam_width * (self.bays_x + 1) >= 0.75 * env.span_x:
            raise ValueError("Total X column width exceeds 75% of span_x; reduce bays_x or beam_width")
        if self.roof_notch not in _VALID_NOTCHES:
            raise ValueError(f"roof_notch must be in {_VALID_NOTCHES}, got '{self.roof_notch}'")
        if not isinstance(self.side_shields, dict):
            raise ValueError("FrameTopologyParams.side_shields must be a dict")
        bad_faces = set(self.side_shields.keys()) - _VALID_FACES
        if bad_faces:
            raise ValueError(f"side_shields contains invalid face keys {sorted(bad_faces)}; allowed: {sorted(_VALID_FACES)}")
        for fk, rv in self.side_shields.items():
            f_rv = ensure_finite_float(rv, f"frame.side_shields.{fk}")
            if not (0.0 <= f_rv <= 1.0):
                raise ValueError(f"side_shields['{fk}'] ratio must lie in [0.0, 1.0], got {rv}")
        for cp in self.cantilever_panels:
            cp.validate()


@dataclass
class AxialCoreParams:
    enable_axial_column: bool = True
    wellhead_radius: float = 0.24
    wellhead_height: float = 0.565
    guide_cone_radius: float = 0.48
    guide_cone_height: float = 0.255
    neck_radius: float = 0.275
    lower_spool_box_width: float = 0.66
    lower_spool_box_height: float = 0.58
    mandrel_radius: float = 0.195
    mandrel_protrusion_z: float = 0.427
    core_blockage_ratio: float = 0.43
    core_step_tiers: int = 3
    suppress_legacy_bluff_when_valves_present: bool = True
    valves: List[ValveSpec] = field(default_factory=list)
    flanges: List[FlangeSpec] = field(default_factory=list)

    def validate(self, min_feat: float) -> None:
        ensure_all_finite_recursive(asdict(self), "core")
        if not (0.0 <= self.core_blockage_ratio <= 0.88):
            raise ValueError(f"core_blockage_ratio must lie in [0.0, 0.88], got {self.core_blockage_ratio}")
        if self.core_step_tiers < 0:
            raise ValueError(f"core_step_tiers must be >= 0, got {self.core_step_tiers}")
        if self.enable_axial_column:
            for nm, rv in [
                ("wellhead_radius", self.wellhead_radius),
                ("guide_cone_radius", self.guide_cone_radius),
                ("neck_radius", self.neck_radius),
                ("mandrel_radius", self.mandrel_radius),
            ]:
                if rv < 0.5 * min_feat:
                    raise ValueError(f"AxialCoreParams.{nm} ({rv} m) must be >= {0.5 * min_feat} m")
            if self.wellhead_height <= 0.04 or self.guide_cone_height <= 0.04:
                raise ValueError("wellhead_height and guide_cone_height must be > 0.04 m")
            if self.mandrel_protrusion_z < 0.0:
                raise ValueError(f"mandrel_protrusion_z must be >= 0.0 m, got {self.mandrel_protrusion_z}")
        seen_v = set()
        for v in self.valves:
            v.validate(min_feat)
            if v.name in seen_v:
                raise ValueError(f"Duplicate ValveSpec name '{v.name}' in AxialCoreParams.valves")
            seen_v.add(v.name)
        seen_f = set()
        for f in self.flanges:
            f.validate(min_feat)
            if f.name in seen_f:
                raise ValueError(f"Duplicate FlangeSpec name '{f.name}' in AxialCoreParams.flanges")
            seen_f.add(f.name)


@dataclass
class WingSlotSpec:
    name: str = "left_choke_wing"
    azimuth_deg: float = 180.0
    anchor_z: float = 1.10
    lateral_offset_m: float = 0.14
    reach_m: float = 1.15
    arm_topology: str = "single_with_hanger"
    payload_kind: str = "choke_cylinder"
    payload_size_m: float = 0.39
    payload_height_m: float = 1.10
    include_end_flange: bool = False
    flange_radius_m: float = 0.23
    flange_thickness_m: float = 0.060

    def validate(self, min_feat: float) -> None:
        ensure_all_finite_recursive(asdict(self), f"wing[{self.name}]")
        if self.reach_m <= 0.25:
            raise ValueError(f"WingSlotSpec '{self.name}' reach_m must be > 0.25 m, got {self.reach_m}")
        if self.anchor_z < 0.05:
            raise ValueError(f"WingSlotSpec '{self.name}' anchor_z must be >= 0.05 m, got {self.anchor_z}")
        if self.payload_size_m < 2.0 * min_feat or self.payload_height_m < 2.0 * min_feat:
            raise ValueError(f"WingSlotSpec '{self.name}' payload dimensions must be >= {2.0 * min_feat} m")
        if self.arm_topology not in _VALID_ARM_TOPOLOGIES:
            raise ValueError(f"arm_topology must be in {_VALID_ARM_TOPOLOGIES}, got '{self.arm_topology}'")
        if self.payload_kind not in _VALID_PAYLOAD_KINDS:
            raise ValueError(f"payload_kind must be in {_VALID_PAYLOAD_KINDS}, got '{self.payload_kind}'")
        if self.include_end_flange:
            if self.flange_radius_m < min_feat or self.flange_thickness_m < min_feat:
                raise ValueError(
                    f"WingSlotSpec '{self.name}' flange_radius_m/flange_thickness_m must be >= min_feature_m ({min_feat} m)"
                )


@dataclass
class MudmatParams:
    enable_mudmat: bool = False
    thickness_z: float = 0.15
    margin_x: float = 0.0
    margin_y: float = 0.0

    def validate(self, min_feat: float) -> None:
        ensure_all_finite_recursive(asdict(self), "mudmat")
        if not self.enable_mudmat:
            return
        if self.thickness_z < min_feat:
            raise ValueError(f"Mudmat thickness_z ({self.thickness_z} m) must be >= min_feature_m ({min_feat} m)")
        if self.margin_x < -0.2 or self.margin_y < -0.2:
            raise ValueError(f"Mudmat margins ({self.margin_x}, {self.margin_y}) cannot be < -0.2 m")


@dataclass
class CompilePolicyParams:
    lod: str = "lod1"
    union_overlap_m: float = 0.003
    plane_snap_tol_m: float = 0.0005      # Reduced from 0.012 m -> 0.5 mm so 10-25 mm steps/collars never collapse (`P1-02`)
    min_feature_m: float = 0.040
    radial_segments: int = 32
    seabed_patch_size_m: float = 6.0
    auto_calibrate_c2: bool = True
    forchheimer_c2_inv_m: List[float] = field(default_factory=lambda: [0.84, 0.78, 1.12])

    def validate(self) -> None:
        ensure_all_finite_recursive(asdict(self), "policy")
        if self.lod.lower() not in _VALID_LODS:
            raise ValueError(f"CompilePolicyParams.lod must be one of {_VALID_LODS}, got '{self.lod}'")
        if self.min_feature_m < 0.005:
            raise ValueError(f"min_feature_m must be >= 0.005 m, got {self.min_feature_m}")
        if self.union_overlap_m < 0.001:
            raise ValueError("union_overlap_m must be >= 0.001 m (1 mm) to prevent COMSOL prism sliver gaps")
        if self.plane_snap_tol_m < 0.0 or self.plane_snap_tol_m >= 0.85 * self.min_feature_m:
            raise ValueError(
                f"plane_snap_tol_m ({self.plane_snap_tol_m} m) must lie in [0, {0.85 * self.min_feature_m:.4f}) m"
            )
        if self.radial_segments < 8:
            raise ValueError(f"radial_segments must be >= 8, got {self.radial_segments}")
        if len(self.forchheimer_c2_inv_m) != 3 or any(c <= 0.0 for c in self.forchheimer_c2_inv_m):
            raise ValueError(f"forchheimer_c2_inv_m must have 3 positive values, got {self.forchheimer_c2_inv_m}")


@dataclass
class AssetControlSpec:
    asset_kind: str = "DVXT"
    asset_id: str = "DVXT_01"
    envelope: EnvelopeParams = field(default_factory=EnvelopeParams)
    frame: FrameTopologyParams = field(default_factory=FrameTopologyParams)
    core: AxialCoreParams = field(default_factory=AxialCoreParams)
    wings: List[WingSlotSpec] = field(default_factory=list)
    mudmat: MudmatParams = field(default_factory=MudmatParams)
    policy: CompilePolicyParams = field(default_factory=CompilePolicyParams)
    custom_params: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        ensure_all_finite_recursive(self.custom_params or {}, "custom_params")
        self.policy.validate()
        mf = self.policy.min_feature_m
        self.envelope.validate()
        self.frame.validate(self.envelope, mf)
        self.core.validate(mf)
        self.mudmat.validate(mf)
        for w in self.wings:
            w.validate(mf)
        if self.mudmat.enable_mudmat:
            req_patch = max(
                self.envelope.span_x + 2.0 * self.mudmat.margin_x,
                self.envelope.span_y + 2.0 * self.mudmat.margin_y,
            ) + 0.20
            if self.policy.seabed_patch_size_m < req_patch:
                raise ValueError(
                    f"seabed_patch_size_m ({self.policy.seabed_patch_size_m} m) must exceed mudmat span ({req_patch:.2f} m)"
                )
        elif self.core.enable_axial_column:
            req_patch = 2.0 * self.core.wellhead_radius + 0.20
            if self.policy.seabed_patch_size_m < req_patch:
                raise ValueError(
                    f"seabed_patch_size_m ({self.policy.seabed_patch_size_m} m) must exceed wellhead cutout ({req_patch:.2f} m)"
                )
        ak = self.asset_kind.upper()
        cp = self.custom_params or {}
        if ak in ("SPOOL_JUMPER", "FLOWLINE_SPOOL"):
            jumper = ak == "SPOOL_JUMPER"
            pc = ensure_finite_int(cp.get("pipe_count", 3 if jumper else 1), "pipe_count")
            if not 1 <= pc <= 4:
                raise ValueError(f"{ak} pipe_count must lie in [1, 4], got {pc}")
            pd = ensure_finite_float(cp.get("pipe_diameter_m", 0.24 if jumper else 0.26), "pipe_diameter_m")
            if pd < mf:
                raise ValueError(f"{ak} pipe_diameter_m ({pd} m) violates min_feature_m ({mf} m)")
            pitch = ensure_finite_float(
                cp.get("bundle_pitch_y_m", 0.56 if jumper else max(0.48, 2.0 * pd)), "bundle_pitch_y_m"
            )
            if pc > 1 and pitch <= pd:
                raise ValueError(f"{ak} bundle_pitch_y_m must exceed pipe_diameter_m for distinct pipes")
            if "enable_end_flanges" in cp and not isinstance(cp["enable_end_flanges"], bool):
                raise ValueError("enable_end_flanges must be a boolean")
            for side in ("left", "right"):
                target = f"tiein_target_{side}_local_xyz_m"
                normal = f"tiein_outward_normal_{side}_xyz"
                for key in (target, normal):
                    vec = cp.get(key)
                    if key not in cp or (vec is None and key == target):
                        continue
                    if not isinstance(vec, (tuple, list)) or len(vec) != 3:
                        raise ValueError(f"{key} must contain three coordinates")
                    coords = [ensure_finite_float(x, key) for x in vec]
                    if key == normal and not any(coords):
                        raise ValueError(f"{key} must be nonzero")
        if ak == "SPOOL_JUMPER":
            if float(cp.get("jumper_span_m", self.envelope.span_x)) <= 1.0:
                raise ValueError("SPOOL_JUMPER jumper_span_m must be > 1.0 m")
            hz_base = float(cp.get("hub_anchor_z_m", 1.15))
            hz_l = float(cp.get("hub_anchor_z_left_m", hz_base))
            hz_r = float(cp.get("hub_anchor_z_right_m", hz_base))
            if float(cp.get("bridge_elevation_z_m", 3.45)) <= max(hz_l, hz_r) + 0.35:
                raise ValueError("SPOOL_JUMPER bridge_elevation_z_m must exceed max(hub_anchor_z_left/right) by > 0.35 m")
        elif ak == "FLOWLINE_SPOOL":
            sl = float(cp.get("spool_length_m", self.envelope.span_x))
            cz = float(cp.get("centerline_z_m", 0.42))
            if sl <= 1.0:
                raise ValueError("FLOWLINE_SPOOL spool_length_m must be > 1.0 m")
            if cz < 0.5 * pd + mf:
                raise ValueError("FLOWLINE_SPOOL centerline_z_m must sit above sleeper plinth top")
            if self.policy.seabed_patch_size_m < sl + 0.20:
                raise ValueError(f"FLOWLINE_SPOOL seabed_patch_size_m must exceed spool_length_m ({sl:.2f} m)")
        elif ak == "WELLHEAD":
            p_r = float(cp.get("guide_post_radius_m", 0.09))
            if p_r < 0.5 * mf:
                raise ValueError(f"WELLHEAD guide_post_radius_m ({p_r} m) must be >= {0.5 * mf} m")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any], default_length_unit: str = "m") -> "AssetControlSpec":
        if not isinstance(data, dict):
            raise ValueError("AssetControlSpec input must be a JSON object / dict")
        unknown = set(data.keys()) - _VALID_TOP_KEYS
        if unknown:
            raise ValueError(f"Unknown top-level AssetControlSpec keys: {sorted(unknown)}")

        unit_str = data.get("length_unit", default_length_unit)
        try:
            si_data = normalize_asset_dict_to_si(data, unit_str)
            env = EnvelopeParams(**(si_data.get("envelope") or {}))

            f_raw = dict(si_data.get("frame") or {})
            cp_list = [CantileverPanelSpec(**cp) for cp in (f_raw.pop("cantilever_panels", None) or [])]
            if f_raw.get("side_shields") is None and "side_shields" in f_raw:
                f_raw.pop("side_shields")
            frm = FrameTopologyParams(**f_raw, cantilever_panels=cp_list)

            c_raw = dict(si_data.get("core") or {})
            valves = [ValveSpec(**vd) for vd in (c_raw.pop("valves", None) or [])]
            flanges = [FlangeSpec(**fd) for fd in (c_raw.pop("flanges", None) or [])]
            cor = AxialCoreParams(**c_raw, valves=valves, flanges=flanges)

            wgs = [WingSlotSpec(**w) for w in (si_data.get("wings") or [])]
            mud = MudmatParams(**(si_data.get("mudmat") or {}))
            pol = CompilePolicyParams(**(si_data.get("policy") or {}))
            c_prm = dict(si_data.get("custom_params") or {})
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid or misspelled parameter field in AssetControlSpec: {exc}") from exc

        spec = cls(
            asset_kind=str(si_data.get("asset_kind") or "DVXT"),
            asset_id=str(si_data.get("asset_id") or "ASSET_01"),
            envelope=env,
            frame=frm,
            core=cor,
            wings=wgs,
            mudmat=mud,
            policy=pol,
            custom_params=c_prm,
        )
        spec.validate()
        return spec

    @classmethod
    def from_json_file(cls, path: str) -> "AssetControlSpec":
        with open(path, "r", encoding="utf-8") as fp:
            return cls.from_dict(json.load(fp))
