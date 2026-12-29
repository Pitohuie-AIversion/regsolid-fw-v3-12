"""
Unified Command-Line Interface for `regsolid_fw` v3.12.0 (`P0-02`, `P1-09`, `P1-10`, `P2-03`, `P2-06`, `P2-07`):
  python -m regsolid_fw.cli build --config configs/dvxt_detailed_valves_flanges.json --out dist/
  python -m regsolid_fw.cli build-scene --scene-config configs/scenes/xmas_tree_cluster_scene.json --out dist/scene/
  python -m regsolid_fw.cli sweep --preset DVXT --count 8 --out dist/sweep/
  python -m regsolid_fw.cli import-cad --stl vendor_dirty.stl --input-unit auto --out dist/imported.json
  python -m regsolid_fw.cli build-field --out dist/field/
  python -m regsolid_fw.cli list-assets
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

from .schema import AssetControlSpec
from .ir import sanitize_file_stem
from .registry import create_asset, list_registered_assets
from .sampler import generate_halton_specs, PRESET_HALTON_RANGES
from .backends import export_stl_bundle, emit_build123d_script, emit_comsol_java_method
from .backends.comsol_java import resolve_comsol_java_class_name
from .importer import read_stl, import_dirty_mesh_to_spec
from .field import compile_and_audit_field, export_field_stl_bundle, load_field_config_json
from .terrain import BathymetryField
from .scene_generator import SubseaSceneSpec, SubseaTreeSceneGenerator


def build_single(spec: AssetControlSpec, out_dir: Path, all_lods: bool = False, strict: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    asset = create_asset(spec)
    lods = ["lod1", "lod2", "lod3"] if all_lods else [spec.policy.lod]
    results = {}
    # Publish the group only after every requested LOD has been checked.
    with tempfile.TemporaryDirectory(prefix=".build-", dir=out_dir) as stage:
        staging = Path(stage)
        try:
            for lod in lods:
                v, f, ir = asset.compile_manifold_mesh(lod_override=lod)
                res = export_stl_bundle(
                    stage, v, f, ir, strict=strict,
                    min_feature_threshold_m=0.85 * spec.policy.min_feature_m,
                )
                results[lod] = res["validation"]
                if not results[lod]["passed_all_gates"]:
                    continue
                stem = f"{sanitize_file_stem(ir.asset_id)}_{lod.lower()}"
                java_cls = resolve_comsol_java_class_name(ir)
                (staging / f"{stem}_step.py").write_text(emit_build123d_script(ir), encoding="utf-8")
                (staging / f"{java_cls}.java").write_text(
                    emit_comsol_java_method(ir, class_name=java_cls), encoding="utf-8"
                )
            if all(r["passed_all_gates"] for r in results.values()):
                for artifact in staging.iterdir():
                    if artifact.is_file():
                        artifact.replace(out_dir / artifact.name)
        finally:
            for failure in (staging / "_diagnostics_failed").glob("*.json"):
                destination = out_dir / "_diagnostics_failed"
                destination.mkdir(exist_ok=True)
                failure.replace(destination / failure.name)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="regsolid_fw v3.12: Parametric Subsea Xmas Tree Scene Geometry CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-assets", help="List all registered parametric equipment modules")

    p_build = sub.add_parser("build", help="Compile a single equipment JSON recipe into STL, STEP script, and COMSOL Java")
    p_build.add_argument("--config", required=True, help="Path to JSON control parameter file")
    p_build.add_argument("--out", default="dist", help="Output directory")
    p_build.add_argument("--all-lods", action="store_true", help="Compile LOD1, LOD2, and LOD3 simultaneously")
    p_build.add_argument("--no-strict", action="store_true", help="Allow diagnostic export even when geometry gates fail")

    p_scn = sub.add_parser(
        "build-scene",
        help="Compile, validate collisions & port mating, route connecting pipelines, and export a subsea Xmas tree scene",
    )
    p_scn.add_argument(
        "--scene-config",
        default=None,
        help="Path to SubseaSceneSpec JSON (omit to build the default 9-unit Xmas tree cluster scene)",
    )
    p_scn.add_argument("--out", default="dist/xmas_tree_scene", help="Output directory for STLs, STEP, COMSOL Java & audit JSON")
    p_scn.add_argument("--lod", default=None, choices=["lod1", "lod2", "lod3"], help="Optional uniform LOD override across all scene units")
    p_scn.add_argument(
        "--comsol-version",
        default="6.4",
        choices=["6.4", "6.2", "6.0", "cross_version"],
        help="Target COMSOL Java API compatibility level (default: 6.4)",
    )
    p_scn.add_argument("--no-preview", action="store_true", help="Skip rendering matplotlib engineering preview PNG")
    p_scn.add_argument("--no-strict", action="store_true", help="Return diagnostics on failure. No formal export, exit 2")

    p_sweep = sub.add_parser("sweep", help="Generate Halton quasi-Monte-Carlo parametric cohort")
    p_sweep.add_argument("--preset", default="DVXT", choices=sorted(PRESET_HALTON_RANGES.keys()))
    p_sweep.add_argument("--count", type=int, default=8)
    p_sweep.add_argument("--out", default="dist/sweep")

    p_imp = sub.add_parser("import-cad", help="Reverse-compile a raw dirty Binary or ASCII STL into an AssetControlSpec JSON")
    p_imp.add_argument("--stl", required=True, help="Input Binary or ASCII STL path")
    p_imp.add_argument(
        "--kind",
        default="auto",
        choices=[
            "auto", "DVXT", "HXT", "WELLHEAD", "MANIFOLD", "UTA",
            "PLEM", "SPOOL_JUMPER", "FLOWLINE_SPOOL", "SEABED_CABLE_CORRIDOR",
        ],
        help="Target equipment archetype (default: auto)",
    )
    p_imp.add_argument(
        "--input-unit",
        default="auto",
        choices=["auto", "m", "cm", "mm"],
        help="Input STL coordinate unit (default: auto multi-feature inference)",
    )
    p_imp.add_argument("--out", required=True, help="Output JSON parameter file path")

    p_fld = sub.add_parser("build-field", help="Compile and export undulating-terrain subsea production field STLs & COMSOL Java")
    p_fld.add_argument("--field-config", default=None, help="Optional custom field layout JSON path")
    p_fld.add_argument("--roi-x", type=float, default=0.0, help="AUV ROI focus X coordinate (m)")
    p_fld.add_argument("--roi-y", type=float, default=14.0, help="AUV ROI focus Y coordinate (m)")
    p_fld.add_argument("--flow-deg", type=float, default=25.0, help="Ambient ocean current direction (deg ENU)")
    p_fld.add_argument("--slope-x", type=float, default=None, help="Optional seabed X slope (dz/dx)")
    p_fld.add_argument("--slope-y", type=float, default=None, help="Optional seabed Y slope (dz/dy)")
    p_fld.add_argument("--ridge-amp", type=float, default=None, help="Optional seabed Gaussian ridge amplitude (m)")
    p_fld.add_argument("--wave-amp", type=float, default=None, help="Optional seabed ripple wave amplitude (m)")
    p_fld.add_argument("--datum-z", type=float, default=None, help="Optional seabed datum Z offset (m)")
    p_fld.add_argument("--no-strict", action="store_true", help="Also print failure diagnostics. No formal export, exit 2")
    p_fld.add_argument("--out", default="dist/field", help="Output directory for field STLs, Java & JSON audit")

    cluster = sub.add_parser("build-cluster", help="Build and audit a parametric subsea cluster (occ extra)")
    cluster.add_argument("--config", required=True)
    cluster.add_argument("--out", required=True)
    args = parser.parse_args()
    try:
        if args.cmd == "build-cluster":
            from .cluster import build_cluster
            build_cluster(Path(args.config), Path(args.out))
        elif args.cmd == "list-assets":
            print("Registered equipment modules:", ", ".join(list_registered_assets()))
        elif args.cmd == "build":
            spec = AssetControlSpec.from_json_file(args.config)
            out_p = Path(args.out)
            res = build_single(spec, out_p, all_lods=args.all_lods, strict=not args.no_strict)
            print(json.dumps(res, indent=2, ensure_ascii=False))
            if not all(r["passed_all_gates"] for r in res.values()):
                sys.exit(2)
        elif args.cmd == "build-scene":
            sc_spec = (
                SubseaSceneSpec.from_json_file(args.scene_config)
                if args.scene_config
                else SubseaTreeSceneGenerator.default_xmas_tree_cluster_scene()
            )
            if args.lod is not None:
                sc_spec.lod_policy.mode = "uniform"
                sc_spec.lod_policy.default_lod = args.lod
                for u in sc_spec.units:
                    u.lod_override = None
                for pl in sc_spec.pipelines:
                    pl.lod_override = None
            gen = SubseaTreeSceneGenerator(sc_spec)
            rep = gen.export_bundle(
                args.out,
                comsol_target_version=args.comsol_version,
                export_per_unit_stls=True,
                render_preview=not args.no_preview,
                strict=not args.no_strict,
            )
            if not rep["scene_passed_all_checks"]:
                raise ValueError(f"Scene blocked, see {rep['audit_report_path']}")
            print(
                f"Scene '{rep['scene_id']}' exported -> {args.out} | passed={rep['scene_passed_all_checks']}, "
                f"units={rep['unit_count']}, 3D_collisions={rep['inter_unit_3d_intersections']}, "
                f"max_port_res_mm={rep.get('max_port_pos_residual_m', 0.0)*1000:.3f}, "
                f"cells={rep['graded_elements']:,} (est {rep['estimated_ram_graded_gb']} GB)"
            )
        elif args.cmd == "sweep":
            if args.count < 1:
                raise ValueError("--count must be >= 1")
            out_p = Path(args.out)
            out_p.mkdir(parents=True, exist_ok=True)
            specs = generate_halton_specs(preset=args.preset, count=args.count)
            summary = []
            for sp in specs:
                stem = sanitize_file_stem(sp.asset_id)
                (out_p / f"{stem}_params.json").write_text(sp.to_json(), encoding="utf-8")
                rep = build_single(sp, out_p, all_lods=False, strict=True)[sp.policy.lod]
                summary.append({
                    "asset_id": sp.asset_id,
                    "params_file": f"{stem}_params.json",
                    "passed": rep["passed_all_gates"],
                    "faces": rep["topology"]["faces"],
                    "x_area_m2": rep["orthographic_blockage"]["x_frontal"]["projected_solid_area_m2"],
                    "comsol_cells": rep["comsol_sst_estimate"]["volume_elements"],
                })
            (out_p / "sweep_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Generated & verified {len(summary)} parametric variants in {out_p}")
        elif args.cmd == "import-cad":
            vr, fr = read_stl(args.stl)
            imp = import_dirty_mesh_to_spec(vr, fr, asset_kind=args.kind, input_unit=args.input_unit)
            out_f = Path(args.out)
            out_f.parent.mkdir(parents=True, exist_ok=True)
            out_f.write_text(imp["spec"].to_json(), encoding="utf-8")
            print(
                f"Imported dirty STL -> {out_f} | kind={imp['detected_asset_kind']}, unit={imp['detected_input_unit']} "
                f"(conf={imp['unit_confidence']:.2f}), wings={imp['detected_wing_count']}, "
                f"X-IoU={imp['x_iou']:.4f}, Err={imp['x_net_area_err_pct']:.2f}%"
            )
        elif args.cmd == "build-field":
            out_p = Path(args.out)
            out_p.mkdir(parents=True, exist_ok=True)
            custom_units, cfg_terrain = load_field_config_json(args.field_config) if args.field_config else (None, None)
            bf_base = cfg_terrain or BathymetryField()
            # P2-03: Preserve wave_amp_m and datum_offset_z_m from field-config when CLI overrides slope/ridge!
            if any(v is not None for v in (args.slope_x, args.slope_y, args.ridge_amp, args.wave_amp, args.datum_z)):
                bf_base = BathymetryField(
                    slope_x=bf_base.slope_x if args.slope_x is None else args.slope_x,
                    slope_y=bf_base.slope_y if args.slope_y is None else args.slope_y,
                    ridge_amp_m=bf_base.ridge_amp_m if args.ridge_amp is None else args.ridge_amp,
                    wave_amp_m=bf_base.wave_amp_m if args.wave_amp is None else args.wave_amp,
                    datum_offset_z_m=bf_base.datum_offset_z_m if args.datum_z is None else args.datum_z,
                )
            frep = compile_and_audit_field(
                units=custom_units, roi_xy=(args.roi_x, args.roi_y), flow_dir_deg=args.flow_deg, terrain=bf_base
            )
            if frep["violations"]:
                diag_dir = out_p / "_diagnostics_failed"
                diag_dir.mkdir(parents=True, exist_ok=True)
                clean_fail = {k: v for k, v in frep.items() if k not in ("world_meshes", "unit_irs", "whole_field_comsol_java", "whole_field_step_py", "terrain")}
                (diag_dir / "field_failed_audit.json").write_text(json.dumps(clean_fail, indent=2, ensure_ascii=False), encoding="utf-8")
                if args.no_strict:
                    print(json.dumps(clean_fail, indent=2, ensure_ascii=False))
                raise ValueError("build-field blocked: " + "; ".join(frep["violations"]))

            stl_rel = export_field_stl_bundle(str(out_p), frep, terrain=bf_base, relative_paths_in_return=True)
            (out_p / "BuildWholeFieldCOMSOL.java").write_text(frep["whole_field_comsol_java"], encoding="utf-8")
            (out_p / "build_whole_field_step.py").write_text(frep["whole_field_step_py"], encoding="utf-8")
            clean_rep = {k: v for k, v in frep.items() if k not in ("world_meshes", "unit_irs", "footprint_boxes", "whole_field_comsol_java", "whole_field_step_py", "terrain")}
            clean_rep["exported_stls"] = stl_rel
            (out_p / "field_18unit_audit.json").write_text(json.dumps(clean_rep, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"Field audit written: {clean_rep['unit_count']} units, seabed_valid={clean_rep['seabed_domain_valid']}, "
                f"{clean_rep['graded_elements']:,} cells (est {clean_rep['estimated_ram_graded_gb']} GB)"
            )
    except (ValueError, KeyError, FileNotFoundError, FloatingPointError) as exc:
        print(f"[regsolid_fw ERROR] {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
