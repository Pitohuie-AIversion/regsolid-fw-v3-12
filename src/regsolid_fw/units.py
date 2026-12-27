"""
Dimension-Aware SI Unit Normalizer & Strict Finite-Number Guardrail Layer (`P1-05`, `P2-04`).

Guarantees:
1. Every input field is explicitly classified by physical dimension (`LENGTH`, `INV_LENGTH`,
   `ANGLE`, `DIMENSIONLESS`, `COUNT`, `BOOL`, `STRING`).
2. ONLY fields explicitly present in raw user input dictionaries are converted from
   `length_unit` in {"m", "cm", "mm"} to SI meters (`m`) or inverse meters (`1/m`).
   Internal SI default constants (such as `BathymetryField` default `ridge_amp_m = 0.65 m`)
   are NEVER accidentally scaled when omitted by the user.
3. `forchheimer_c2_inv_m` (`INV_LENGTH`, [1/m]) is converted via `val / s_len` identically
   across full `AssetControlSpec.from_dict`, `preset + overrides`, and scene JSON loaders.
4. `NaN`, `+Inf`, `-Inf`, and boolean-as-number values are strictly rejected everywhere.
"""
from enum import Enum
import math
from typing import Any, Dict, Iterable, List

_UNIT_TO_METERS: Dict[str, float] = {
    "m": 1.0,
    "cm": 0.01,
    "mm": 0.001,
}


class PhysicalDimension(str, Enum):
    LENGTH = "length_m"
    INV_LENGTH = "inv_length_1_per_m"
    ANGLE_DEG = "angle_deg"
    DIMENSIONLESS = "dimensionless"
    COUNT = "count"
    BOOL = "bool"
    STRING = "string"


FIELD_DIMENSION_REGISTRY: Dict[str, Dict[str, PhysicalDimension]] = {
    "envelope": {
        "span_x": PhysicalDimension.LENGTH,
        "span_y": PhysicalDimension.LENGTH,
        "frame_elevation_z": PhysicalDimension.LENGTH,
        "frame_height_z": PhysicalDimension.LENGTH,
        "datum_z": PhysicalDimension.LENGTH,
        "embed_depth_m": PhysicalDimension.LENGTH,
    },
    "frame": {
        "enable_frame": PhysicalDimension.BOOL,
        "beam_width": PhysicalDimension.LENGTH,
        "bays_x": PhysicalDimension.COUNT,
        "bays_y": PhysicalDimension.COUNT,
        "floor_cross_bearers": PhysicalDimension.BOOL,
        "panel_thickness": PhysicalDimension.LENGTH,
        "roof_coverage": PhysicalDimension.DIMENSIONLESS,
        "roof_notch": PhysicalDimension.STRING,
    },
    "cantilever_panel": {
        "face": PhysicalDimension.STRING,
        "outward_offset_m": PhysicalDimension.LENGTH,
        "width_ratio": PhysicalDimension.DIMENSIONLESS,
        "height_ratio": PhysicalDimension.DIMENSIONLESS,
        "shift_along_face": PhysicalDimension.DIMENSIONLESS,
        "shift_vertical": PhysicalDimension.DIMENSIONLESS,
        "bracket_count": PhysicalDimension.COUNT,
    },
    "core": {
        "enable_axial_column": PhysicalDimension.BOOL,
        "wellhead_radius": PhysicalDimension.LENGTH,
        "wellhead_height": PhysicalDimension.LENGTH,
        "guide_cone_radius": PhysicalDimension.LENGTH,
        "guide_cone_height": PhysicalDimension.LENGTH,
        "neck_radius": PhysicalDimension.LENGTH,
        "lower_spool_box_width": PhysicalDimension.LENGTH,
        "lower_spool_box_height": PhysicalDimension.LENGTH,
        "mandrel_radius": PhysicalDimension.LENGTH,
        "mandrel_protrusion_z": PhysicalDimension.LENGTH,
        "core_blockage_ratio": PhysicalDimension.DIMENSIONLESS,
        "core_step_tiers": PhysicalDimension.COUNT,
        "suppress_legacy_bluff_when_valves_present": PhysicalDimension.BOOL,
    },
    "valve": {
        "name": PhysicalDimension.STRING,
        "valve_kind": PhysicalDimension.STRING,
        "cx_m": PhysicalDimension.LENGTH,
        "cy_m": PhysicalDimension.LENGTH,
        "cz_m": PhysicalDimension.LENGTH,
        "body_width_m": PhysicalDimension.LENGTH,
        "body_height_m": PhysicalDimension.LENGTH,
        "actuator_dir": PhysicalDimension.STRING,
        "actuator_length_m": PhysicalDimension.LENGTH,
        "actuator_radius_m": PhysicalDimension.LENGTH,
        "flange_outer_radius_m": PhysicalDimension.LENGTH,
        "flange_thickness_m": PhysicalDimension.LENGTH,
    },
    "flange": {
        "name": PhysicalDimension.STRING,
        "orientation": PhysicalDimension.STRING,
        "cx_m": PhysicalDimension.LENGTH,
        "cy_m": PhysicalDimension.LENGTH,
        "cz_m": PhysicalDimension.LENGTH,
        "yaw_deg": PhysicalDimension.ANGLE_DEG,
        "outer_radius_m": PhysicalDimension.LENGTH,
        "neck_radius_m": PhysicalDimension.LENGTH,
        "ring_thickness_m": PhysicalDimension.LENGTH,
        "hub_length_m": PhysicalDimension.LENGTH,
    },
    "wing": {
        "name": PhysicalDimension.STRING,
        "azimuth_deg": PhysicalDimension.ANGLE_DEG,
        "anchor_z": PhysicalDimension.LENGTH,
        "lateral_offset_m": PhysicalDimension.LENGTH,
        "reach_m": PhysicalDimension.LENGTH,
        "arm_topology": PhysicalDimension.STRING,
        "payload_kind": PhysicalDimension.STRING,
        "payload_size_m": PhysicalDimension.LENGTH,
        "payload_height_m": PhysicalDimension.LENGTH,
        "include_end_flange": PhysicalDimension.BOOL,
        "flange_radius_m": PhysicalDimension.LENGTH,
        "flange_thickness_m": PhysicalDimension.LENGTH,
    },
    "mudmat": {
        "enable_mudmat": PhysicalDimension.BOOL,
        "thickness_z": PhysicalDimension.LENGTH,
        "margin_x": PhysicalDimension.LENGTH,
        "margin_y": PhysicalDimension.LENGTH,
    },
    "policy": {
        "lod": PhysicalDimension.STRING,
        "union_overlap_m": PhysicalDimension.LENGTH,
        "plane_snap_tol_m": PhysicalDimension.LENGTH,
        "min_feature_m": PhysicalDimension.LENGTH,
        "radial_segments": PhysicalDimension.COUNT,
        "seabed_patch_size_m": PhysicalDimension.LENGTH,
        "auto_calibrate_c2": PhysicalDimension.BOOL,
        "forchheimer_c2_inv_m": PhysicalDimension.INV_LENGTH,
    },
    "seabed": {
        "mode": PhysicalDimension.STRING,
        "slope_x": PhysicalDimension.DIMENSIONLESS,
        "slope_y": PhysicalDimension.DIMENSIONLESS,
        "ridge_amp_m": PhysicalDimension.LENGTH,
        "wave_amp_m": PhysicalDimension.LENGTH,
        "datum_offset_z_m": PhysicalDimension.LENGTH,
    },
    "pipeline": {
        "link_id": PhysicalDimension.STRING,
        "from_unit": PhysicalDimension.STRING,
        "from_port": PhysicalDimension.STRING,
        "to_unit": PhysicalDimension.STRING,
        "to_port": PhysicalDimension.STRING,
        "pipeline_kind": PhysicalDimension.STRING,
        "connection_mode": PhysicalDimension.STRING,
        "pipe_diameter_m": PhysicalDimension.LENGTH,
        "pipe_count": PhysicalDimension.COUNT,
        "bundle_pitch_y_m": PhysicalDimension.LENGTH,
        "standoff_m": PhysicalDimension.LENGTH,
        "min_bridge_clearance_m": PhysicalDimension.LENGTH,
        "enable_end_flanges": PhysicalDimension.BOOL,
        "lod_override": PhysicalDimension.STRING,
        "pos_tol_m": PhysicalDimension.LENGTH,
        "angle_tol_deg": PhysicalDimension.ANGLE_DEG,
        "bore_tol_m": PhysicalDimension.LENGTH,
    },
}


def resolve_length_scale(length_unit: str) -> float:
    if not isinstance(length_unit, str) and length_unit is not None:
        raise ValueError(f"length_unit must be a string in {sorted(_UNIT_TO_METERS.keys())}, got {type(length_unit).__name__}")
    key = str(length_unit or "m").strip().lower()
    if key not in _UNIT_TO_METERS:
        raise ValueError(
            f"Unsupported length_unit '{length_unit}'; expected one of {sorted(_UNIT_TO_METERS.keys())}"
        )
    return _UNIT_TO_METERS[key]


def ensure_finite_float(val: Any, field_name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Field '{field_name}' must be a finite real number, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Field '{field_name}' must be finite (no NaN/Inf), got {val!r}")
    return fval


def ensure_finite_int(val: Any, field_name: str) -> int:
    if isinstance(val, bool):
        raise ValueError(f"Field '{field_name}' must be an integer, got boolean {val!r}")
    if isinstance(val, float):
        if not math.isfinite(val) or abs(val - round(val)) > 1e-9:
            raise ValueError(f"Field '{field_name}' must be an integer, got {val!r}")
        return int(round(val))
    if not isinstance(val, int):
        raise ValueError(f"Field '{field_name}' must be an integer, got {val!r}")
    return int(val)


def ensure_all_finite_recursive(obj: Any, path: str = "root") -> None:
    """Recursively verifies that no float in a dataclass/dict/list hierarchy is NaN or Inf."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite floating-point value ({obj!r}) at '{path}'")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            ensure_all_finite_recursive(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            ensure_all_finite_recursive(v, f"{path}[{idx}]")


def normalize_group_dict(
    raw: Dict[str, Any],
    group_name: str,
    length_scale: float,
    allow_unknown: bool = False,
) -> Dict[str, Any]:
    """
    Normalizes ONLY keys explicitly present in `raw` into SI units according to
    `FIELD_DIMENSION_REGISTRY[group_name]`, rejecting unknown keys and NaN/Inf values.
    """
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict for parameter group '{group_name}', got {type(raw).__name__}")
    spec_map = FIELD_DIMENSION_REGISTRY[group_name]
    if not allow_unknown:
        unknown = set(raw.keys()) - set(spec_map.keys())
        if unknown:
            raise ValueError(f"Unknown parameter field(s) in '{group_name}': {sorted(unknown)}")

    out: Dict[str, Any] = {}
    for k, v in raw.items():
        if v is None:
            out[k] = None
            continue
        dim = spec_map.get(k)
        fname = f"{group_name}.{k}"
        if dim == PhysicalDimension.LENGTH:
            out[k] = round(ensure_finite_float(v, fname) * length_scale, 8)
        elif dim == PhysicalDimension.INV_LENGTH:
            if isinstance(v, (list, tuple)):
                out[k] = [round(ensure_finite_float(item, f"{fname}[{i}]") / length_scale, 8) for i, item in enumerate(v)]
            else:
                out[k] = round(ensure_finite_float(v, fname) / length_scale, 8)
        elif dim in (PhysicalDimension.ANGLE_DEG, PhysicalDimension.DIMENSIONLESS):
            out[k] = ensure_finite_float(v, fname)
        elif dim == PhysicalDimension.COUNT:
            out[k] = ensure_finite_int(v, fname)
        elif dim == PhysicalDimension.BOOL:
            if not isinstance(v, bool):
                raise ValueError(f"Field '{fname}' must be a boolean, got {v!r}")
            out[k] = v
        else:
            ensure_all_finite_recursive(v, fname)
            out[k] = v
    return out


def normalize_custom_params_dict(raw: Dict[str, Any], length_scale: float) -> Dict[str, Any]:
    """Normalizes custom_params keys ending in `_m` (LENGTH) or `_inv_m` (INV_LENGTH) and checks finiteness."""
    if not isinstance(raw, dict):
        raise ValueError("custom_params must be a JSON object / dict")
    out: Dict[str, Any] = {}
    for ck, cv in raw.items():
        ensure_all_finite_recursive(cv, f"custom_params.{ck}")
        if isinstance(cv, (int, float)) and not isinstance(cv, bool):
            fval = ensure_finite_float(cv, f"custom_params.{ck}")
            if ck.endswith("_inv_m") and abs(length_scale - 1.0) > 1e-12:
                out[ck] = round(fval / length_scale, 8)
            elif ck.endswith("_m") and abs(length_scale - 1.0) > 1e-12:
                out[ck] = round(fval * length_scale, 8)
            else:
                out[ck] = cv
        elif isinstance(cv, list) and ck.endswith("_xyz_m") and abs(length_scale - 1.0) > 1e-12:
            out[ck] = [round(ensure_finite_float(x, f"custom_params.{ck}") * length_scale, 8) for x in cv]
        else:
            out[ck] = cv
    return out


def normalize_asset_dict_to_si(raw_data: Dict[str, Any], length_unit: str) -> Dict[str, Any]:
    """
    Converts a complete or partial (`overrides`) AssetControlSpec dictionary from `length_unit`
    into SI meters (`m`) and inverse meters (`1/m`) using the single unified dimension table.
    """
    if not isinstance(raw_data, dict):
        raise ValueError("Asset spec / overrides must be a JSON object / dict")
    s_len = resolve_length_scale(length_unit)
    out = dict(raw_data)
    if "length_unit" in out:
        out["length_unit"] = "m"

    if out.get("envelope") is not None:
        out["envelope"] = normalize_group_dict(out["envelope"], "envelope", s_len)

    if out.get("frame") is not None:
        if not isinstance(out["frame"], dict):
            raise ValueError("frame must be a JSON object")
        f_copy = dict(out["frame"])
        cp_raw = f_copy.pop("cantilever_panels", None)
        ss_raw = f_copy.pop("side_shields", "__MISSING__")
        f_norm = normalize_group_dict(f_copy, "frame", s_len)
        if cp_raw is not None:
            if not isinstance(cp_raw, list):
                raise ValueError("frame.cantilever_panels must be a list")
            f_norm["cantilever_panels"] = [
                normalize_group_dict(cp, "cantilever_panel", s_len) for cp in cp_raw
            ]
        if ss_raw != "__MISSING__" and ss_raw is not None:
            if not isinstance(ss_raw, dict):
                raise ValueError("frame.side_shields must be a dict")
            for fk, fv in ss_raw.items():
                ensure_finite_float(fv, f"frame.side_shields.{fk}")
            f_norm["side_shields"] = {k: float(v) for k, v in ss_raw.items()}
        out["frame"] = f_norm

    if out.get("core") is not None:
        if not isinstance(out["core"], dict):
            raise ValueError("core must be a JSON object")
        c_copy = dict(out["core"])
        v_raw = c_copy.pop("valves", None)
        fl_raw = c_copy.pop("flanges", None)
        c_norm = normalize_group_dict(c_copy, "core", s_len)
        if v_raw is not None:
            if not isinstance(v_raw, list):
                raise ValueError("core.valves must be a JSON list")
            c_norm["valves"] = [normalize_group_dict(vd, "valve", s_len) for vd in v_raw]
        if fl_raw is not None:
            if not isinstance(fl_raw, list):
                raise ValueError("core.flanges must be a JSON list")
            c_norm["flanges"] = [normalize_group_dict(fd, "flange", s_len) for fd in fl_raw]
        out["core"] = c_norm

    if out.get("wings") is not None:
        if not isinstance(out["wings"], list):
            raise ValueError("wings must be a JSON list")
        out["wings"] = [normalize_group_dict(wd, "wing", s_len) for wd in out["wings"]]

    if out.get("mudmat") is not None:
        out["mudmat"] = normalize_group_dict(out["mudmat"], "mudmat", s_len)

    if out.get("policy") is not None:
        if not isinstance(out["policy"], dict):
            raise ValueError("policy must be a JSON object")
        p_copy = dict(out["policy"])
        if p_copy.get("forchheimer_c2_inv_m") is None and "forchheimer_c2_inv_m" in p_copy:
            p_copy.pop("forchheimer_c2_inv_m")
        out["policy"] = normalize_group_dict(p_copy, "policy", s_len)

    if out.get("custom_params") is not None:
        out["custom_params"] = normalize_custom_params_dict(out["custom_params"], s_len)

    return out
