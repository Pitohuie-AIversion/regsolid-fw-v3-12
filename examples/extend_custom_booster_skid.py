#!/usr/bin/env python3
"""
Developer Extension Example: Adding a New Subsea Equipment Archetype in ~40 Lines.

Demonstrates registering `BOOSTER_SKID` (Subsea Multiphase Twin-Pump Booster Skid)
using `regsolid_fw` reusable components (`Mudmat`, `HollowCage`, `Lathe`) with
full `datum_z` undulating-seabed invariance and compiling it across LOD-1/2/3.
"""
from pathlib import Path
from regsolid_fw import (
    AssetControlSpec, EnvelopeParams, FrameTopologyParams, AxialCoreParams,
    MudmatParams, CompilePolicyParams, CSGSceneIR, ParametricAssetBase,
    register_asset, create_asset,
)
from regsolid_fw.components import emit_mudmat_component, emit_hollow_cage_component
from regsolid_fw.backends import export_stl_bundle, emit_build123d_script, emit_comsol_java_method


@register_asset("BOOSTER_SKID")
class SubseaBoosterSkidAsset(ParametricAssetBase):
    def assemble_lod1_or_lod2(self, ir: CSGSceneIR, lod: str) -> None:
        s = self.spec
        env = s.envelope
        zm = env.datum_z + (s.mudmat.thickness_z if s.mudmat.enable_mudmat else 0.16)
        emit_mudmat_component(ir, env, s.mudmat)
        emit_hollow_cage_component(ir, env, s.frame, lod)

        pump_r = float(s.custom_params.get("pump_can_radius_m", 0.42))
        pump_h = float(s.custom_params.get("pump_can_height_m", 1.85))
        spacing = float(s.custom_params.get("twin_spacing_x_m", 1.50))

        for idx, sx in enumerate([-0.5 * spacing, 0.5 * spacing]):
            ir.add_lathe(
                f"pump_canister_{idx}", "core", sx, 0.15,
                [(zm - 0.005, pump_r), (zm + 0.82 * pump_h, pump_r), (zm + pump_h, 0.58 * pump_r)],
                segments=28 if lod == "lod1" else 16,
            )
        if lod == "lod1":
            ir.add_box("header_manifold_block", "core", 0.0, -0.45, zm + 0.31, spacing + 0.6, 0.58, 0.62)

    @staticmethod
    def default_spec(asset_id: str = "BOOSTER_TWIN_01") -> AssetControlSpec:
        return AssetControlSpec(
            asset_kind="BOOSTER_SKID",
            asset_id=asset_id,
            envelope=EnvelopeParams(span_x=4.40, span_y=2.80, frame_elevation_z=0.16, frame_height_z=2.40),
            frame=FrameTopologyParams(
                beam_width=0.13, bays_x=3, roof_coverage=0.65, roof_notch="center_slot",
                side_shields={"+x": 0.5, "-x": 0.5, "+y": 0.0, "-y": 0.4},
            ),
            core=AxialCoreParams(enable_axial_column=False, core_step_tiers=0),
            mudmat=MudmatParams(enable_mudmat=True, thickness_z=0.16),
            policy=CompilePolicyParams(lod="lod1", seabed_patch_size_m=8.0),
            custom_params={"pump_can_radius_m": 0.42, "pump_can_height_m": 1.85, "twin_spacing_x_m": 1.50},
        )


if __name__ == "__main__":
    spec = SubseaBoosterSkidAsset.default_spec()
    asset = create_asset(spec)
    out = Path(__file__).resolve().parent.parent / "dist_demo/custom_booster"
    v, f, ir = asset.compile_manifold_mesh()
    bundle = export_stl_bundle(str(out), v, f, ir)
    (out / "booster_twin_01_step.py").write_text(emit_build123d_script(ir), encoding="utf-8")
    (out / "booster_twin_01_comsol.java").write_text(emit_comsol_java_method(ir), encoding="utf-8")
    print(
        "Custom BOOSTER_SKID validation passed:", bundle["validation"]["passed_all_gates"],
        "| Faces:", bundle["validation"]["topology"]["faces"],
    )
