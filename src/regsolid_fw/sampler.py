"""
Quasi-Monte-Carlo (Halton Low-Discrepancy) Control Parameter Sampler.

Generates diverse, guaranteed-valid subsea geometry cohorts across all 9 built-in
equipment archetypes for HydroDisturb-Bench and FlowWorld3D dataset generation.
"""
from typing import List, Dict, Tuple
import copy
from scipy.stats import qmc

from .schema import AssetControlSpec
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

PRESET_HALTON_RANGES: Dict[str, Dict[str, Tuple[float, float]]] = {
    "DVXT": {
        "envelope.span_x": (1.80, 2.65),
        "envelope.span_y": (1.48, 2.20),
        "envelope.frame_height_z": (1.05, 1.48),
        "frame.beam_width": (0.080, 0.125),
        "core.core_blockage_ratio": (0.30, 0.58),
        "wing_reach_scale": (0.82, 1.28),
    },
    "HXT": {
        "envelope.span_x": (2.25, 3.15),
        "envelope.span_y": (1.95, 2.75),
        "envelope.frame_height_z": (1.75, 2.35),
        "core.core_blockage_ratio": (0.36, 0.62),
    },
    "WELLHEAD": {
        "envelope.span_x": (1.55, 2.30),
        "envelope.span_y": (1.55, 2.30),
        "core.wellhead_radius": (0.20, 0.28),
        "custom.guide_post_height_m": (0.95, 1.45),
    },
    "MANIFOLD": {
        "envelope.span_x": (4.20, 6.60),
        "envelope.span_y": (2.80, 4.20),
        "envelope.frame_height_z": (2.10, 3.00),
        "core.core_blockage_ratio": (0.36, 0.64),
    },
    "UTA": {
        "envelope.span_x": (3.10, 4.50),
        "envelope.span_y": (1.80, 2.70),
        "envelope.frame_height_z": (1.60, 2.30),
        "core.core_blockage_ratio": (0.34, 0.58),
    },
    "PLEM": {
        "envelope.span_x": (3.20, 4.60),
        "envelope.span_y": (2.10, 3.00),
        "envelope.frame_height_z": (1.55, 2.20),
    },
    "SPOOL_JUMPER": {
        "custom.jumper_span_m": (7.50, 13.00),
        "custom.bridge_elevation_z_m": (3.10, 4.10),
        "custom.pipe_diameter_m": (0.18, 0.30),
    },
    "FLOWLINE_SPOOL": {
        "custom.spool_length_m": (5.50, 12.50),
        "custom.pipe_diameter_m": (0.18, 0.32),
        "custom.centerline_z_m": (0.34, 0.55),
    },
    "SEABED_CABLE_CORRIDOR": {
        "envelope.span_x": (10.00, 16.00),
        "envelope.span_y": (1.35, 2.10),
        "custom.berm_height_m": (0.40, 0.68),
    },
}

_PRESET_FACTORY = {
    "DVXT": VerticalXmasTreeAsset.default_spec,
    "HXT": HorizontalXmasTreeAsset.default_spec,
    "WELLHEAD": SubseaWellheadAsset.default_spec,
    "MANIFOLD": SubseaManifoldAsset.default_spec,
    "UTA": TerminationAssemblyAsset.default_spec,
    "PLEM": PipelineEndManifoldAsset.default_spec,
    "SPOOL_JUMPER": RigidSpoolJumperAsset.default_spec,
    "FLOWLINE_SPOOL": SeabedFlowlineSpoolAsset.default_spec,
    "SEABED_CABLE_CORRIDOR": SeabedCableCorridorAsset.default_spec,
}


def generate_halton_specs(
    preset: str = "DVXT",
    count: int = 8,
    seed: int = 2026,
) -> List[AssetControlSpec]:
    p_up = preset.upper()
    if p_up not in _PRESET_FACTORY:
        raise KeyError(f"Unsupported Halton preset '{preset}'. Supported: {sorted(_PRESET_FACTORY.keys())}")
    base = _PRESET_FACTORY[p_up]()
    ranges = PRESET_HALTON_RANGES[p_up]
    keys = list(ranges.keys())
    bounds = [ranges[k] for k in keys]

    sampler = qmc.Halton(d=len(keys), scramble=True, seed=seed)
    unit_samples = sampler.random(n=count)
    scaled = qmc.scale(unit_samples, [b[0] for b in bounds], [b[1] for b in bounds])

    specs: List[AssetControlSpec] = []
    for idx, row in enumerate(scaled):
        sp = copy.deepcopy(base)
        sp.asset_id = f"{p_up}_HALTON_{idx:03d}"
        for k, val in zip(keys, row):
            v = round(float(val), 4)
            if k == "wing_reach_scale":
                for w in sp.wings:
                    w.reach_m = round(w.reach_m * v, 4)
            elif k.startswith("custom."):
                ckey = k.split(".", 1)[1]
                sp.custom_params[ckey] = v
                if ckey in ("jumper_span_m", "spool_length_m"):
                    sp.envelope.span_x = v
                    sp.policy.seabed_patch_size_m = round(v + 2.0, 4)
                elif ckey == "guide_post_height_m":
                    sp.envelope.frame_height_z = v
            else:
                grp, attr = k.split(".")
                setattr(getattr(sp, grp), attr, v)
        if sp.mudmat.enable_mudmat:
            req_p = max(sp.envelope.span_x + 2 * sp.mudmat.margin_x, sp.envelope.span_y + 2 * sp.mudmat.margin_y) + 1.0
            sp.policy.seabed_patch_size_m = max(sp.policy.seabed_patch_size_m, round(req_p, 2))
        elif p_up in ("SEABED_CABLE_CORRIDOR", "FLOWLINE_SPOOL"):
            sp.policy.seabed_patch_size_m = max(sp.policy.seabed_patch_size_m, round(sp.envelope.span_x + 2.0, 2))
        sp.validate()
        specs.append(sp)
    return specs
