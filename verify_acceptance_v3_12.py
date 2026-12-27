#!/usr/bin/env python3
"""G1–G7 Python regressions and opt-in STEP + COMSOL geometry/mesh evidence.
The legacy all_7_gates_passed flag covers Python only. See --require-full.
"""
import argparse
import ast
import importlib.metadata
import json
import os
import re
import platform
import sys
import tempfile
from pathlib import Path
import numpy as np

ROOT_FW = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_FW / "src"))

from regsolid_fw import (
    __version__,
    AssetControlSpec,
    WingSlotSpec,
    create_asset,
    validate_compiled_ir,
    generate_halton_specs,
    compile_and_audit_field,
    run_4tier_dvxt_cfd_benchmark,
    read_stl,
    SubseaTreeSceneGenerator,
)
from regsolid_fw.field import field_gate_violations
from regsolid_fw.target_evidence import EXTERNAL, aggregate, digest, record_command, run_external_checks, utc_now
from regsolid_fw.kernel_manifold import audit_manifold, write_binary_stl
from regsolid_fw.presets import (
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
from regsolid_fw.backends import export_stl_bundle, emit_build123d_script, emit_comsol_java_method
from regsolid_fw.backends.comsol_java import resolve_comsol_java_class_name
from regsolid_fw.reference_cad import synthesize_detailed_dvxt_reference


def render_v3_12_atlas(out_png: Path, cfd_res: dict, c2_sweep: list, halton_pts: list, field_rep: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 3, figsize=(16.2, 10.2), dpi=165)
    fig.patch.set_facecolor("#F4F7F9")
    fig.suptitle(
        "regsolid_fw v3.12 参数化规则实体开发框架 · 七门禁诊断与三维粘性尾流等效图谱 (代理LBM基准)",
        fontsize=14.0, fontweight="bold", color="#0F172A", y=0.975,
    )

    xs, ys = cfd_res["xs_m"], cfd_res["ys_m"]
    extent = [float(xs[0]), float(xs[-1]), float(ys[0]), float(ys[-1])]

    ax = axes[0, 0]
    im0 = ax.imshow(cfd_res["slice_z242_raw"].T, origin="lower", extent=extent, cmap="coolwarm", vmin=-0.15, vmax=1.18, aspect="auto")
    ax.set_title("G5-a 合成高细参考 CAD 框体层流场 $u_x / U_\\infty$\n三维 D3Q19 粘性绕流切片 (z = 2.42 m)", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("流向 X (m)", fontsize=9)
    ax.set_ylabel("横向 Y (m)", fontsize=9)
    plt.colorbar(im0, ax=ax, fraction=0.045, pad=0.03)

    ax = axes[0, 1]
    im1 = ax.imshow(cfd_res["slice_z242_lod1"].T, origin="lower", extent=extent, cmap="coolwarm", vmin=-0.15, vmax=1.18, aspect="auto")
    ax.set_title(
        f"G5-b 编译单壳规则实体框体层流场 $u_x / U_\\infty$\n尾流全局 RMSE = {cfd_res['rmse_lod1_vs_raw_wake_pct']:.2f}%",
        fontsize=9.8, fontweight="bold",
    )
    ax.set_xlabel("流向 X (m)", fontsize=9)
    ax.set_ylabel("横向 Y (m)", fontsize=9)
    plt.colorbar(im1, ax=ax, fraction=0.045, pad=0.03)

    ax = axes[0, 2]
    ax.set_facecolor("#FFFFFF")
    ax.plot(ys, cfd_res["profile_far_raw"], color="#0F172A", lw=2.2, label="合成高细参考 CAD")
    ax.plot(ys, cfd_res["profile_far_lod1"], color="#0D9488", lw=2.0, ls="--", label=f"LOD-1 规则实体 (RMSE {cfd_res['rmse_lod1_vs_raw_wake_pct']:.2f}%)")
    ax.plot(ys, cfd_res["profile_far_lod2"], color="#0284C7", lw=1.7, ls="-.", label=f"LOD-2 尾流骨架 (RMSE {cfd_res['rmse_lod2_vs_lod1_farwake_pct']:.2f}%)")
    ax.plot(ys, cfd_res["profile_far_lod3"], color="#D97706", lw=1.8, ls=":", label=f"LOD-3 自动动量汇 (RMSE {cfd_res['rmse_lod3_vs_lod1_farwake_pct']:.2f}%)")
    ax.set_title("G5-c 下游尾流速度亏损剖面对比 (x = +3.84 m)", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("横向坐标 Y (m)", fontsize=9)
    ax.set_ylabel("归一化流速 $u_x / U_\\infty$", fontsize=9)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(fontsize=8.0, loc="lower right")

    ax = axes[1, 0]
    ax.set_facecolor("#FFFFFF")
    brs = [d["blockage"] for d in c2_sweep]
    ax.plot(brs, [d["c2x"] for d in c2_sweep], "o-", color="#0F766E", lw=2.0, label="自动推导 $C_{2x}$")
    ax.plot(brs, [d["c2y"] for d in c2_sweep], "s--", color="#2563EB", lw=1.8, label="自动推导 $C_{2y}$")
    ax.plot(brs, [d["c2z"] for d in c2_sweep], "^:", color="#B45309", lw=1.8, label="自动推导 $C_{2z}$")
    ax.set_title("G4 参数联动自动推导 LOD-3 阻力张量单调性", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("core_blockage_ratio", fontsize=9)
    ax.set_ylabel("Forchheimer $C_2$ (1/m)", fontsize=9)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(fontsize=8.5)

    ax = axes[1, 1]
    ax.set_facecolor("#FFFFFF")
    sc = ax.scatter(
        [p["span_x"] for p in halton_pts],
        [p["x_area"] for p in halton_pts],
        c=[p["c2x"] for p in halton_pts],
        cmap="viridis",
        s=52, edgecolors="#0F172A", linewidths=0.7,
    )
    cb = plt.colorbar(sc, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("自动标定 $C_{2x}$ (1/m)", fontsize=8.5)
    ax.set_title("G2 32组Halton控制参数空间压测", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("span_x (m)", fontsize=9)
    ax.set_ylabel("迎流投影面积 $A_x$ ($m^2$)", fontsize=9)
    ax.grid(True, ls="--", alpha=0.35)

    ax = axes[1, 2]
    from regsolid_fw.terrain import BathymetryField
    bf = BathymetryField()
    gx = np.linspace(-38, 56, 90)
    gy = np.linspace(-42, 28, 70)
    Z_bed = bf.elevation_grid(gx, gy)
    cf = ax.contourf(gx, gy, Z_bed.T, levels=14, cmap="ocean", alpha=0.82)
    plt.colorbar(cf, ax=ax, fraction=0.045, pad=0.03, label="海床高程 z_bed (m)")
    lod_colors = {"lod1": "#10B981", "lod2": "#38BDF8", "lod3": "#F59E0B"}
    for u in field_rep["units"]:
        c = lod_colors[u["assigned_lod"]]
        if "jumper_endpoints_xy" in u:
            p0, p1 = u["jumper_endpoints_xy"]
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=c, lw=2.4, ls="-", zorder=4)
        ax.scatter([u["x_m"]], [u["y_m"]], c=c, s=72, edgecolors="#FFFFFF", linewidths=0.9, zorder=5)
        ax.text(u["x_m"], u["y_m"] + 2.1, u["unit_id"], color="#FFFFFF", fontsize=7.2, ha="center", zorder=6)
    ax.set_xlim(-38, 56)
    ax.set_ylim(-42, 28)
    ax.set_title(
        f"G6 起伏海床 18 单元产区 (最大缝={field_rep['max_terrain_under_skirt_gap_m']*1000:.3f} mm · 互穿={field_rep['inter_unit_3d_intersections']})\n"
        f"估算网格 {field_rep['graded_elements']/1e6:.2f}M · 估算内存 {field_rep['estimated_ram_graded_gb']:.1f} GB",
        fontsize=9.6, fontweight="bold",
    )
    ax.set_xlabel("东向 X (m)", fontsize=9)
    ax.set_ylabel("北向 Y (m)", fontsize=9)

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.945])
    fig.savefig(out_png, dpi=165)
    plt.close(fig)


GATE_NAMES = (
    "G1_all_archetypes_single_shell_zero_self_isect",
    "G2_32sample_halton_fuzzing",
    "G3_cli_reverse_synthetic_dirty_stl_import",
    "G4_auto_forchheimer_c2_monotonicity",
    "G5_3d_lbm_surrogate_viscous_wake_equivalence",
    "G6_undulating_terrain_field_and_physically_mated_scene",
    "G7_multi_backend_and_cli_closed_loop",
)
LEDGER = "acceptance_ledger_v3_12.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def default_scene_ok(report):
    links = report["pipeline_connections"]
    return (
        report["scene_passed_all_checks"] is True and not report["violations"]
        and report["unit_count"] == len(report["units"]) == 9 and report["lod_counts"]["lod3"] > 0
        and not field_gate_violations(report)
        and len(links) == 2 and {c["link_id"] for c in links} == {"JMP-XT-MAN", "FL-MAN-PLEM"}
        and report["max_port_pos_residual_m"] <= 0.001
        and all(c["connection_status"] == "CONNECTED" and c["connection_mode"] == "physical_mate"
                and c["compiled_pipe_count"] == c["pipe_count"]
                and all(c[f"local_face_{end}"]["passed"] is True
                        and len(c[f"local_face_{end}"]["samples"]) == 5
                        and c[f"mesh_surface_gap_{end}_m"] <= 0.002 for end in ("from", "to"))
                for c in links)
    )


def negative_blocked(out, returncode):
    audit = out / "_diagnostics_failed" / "scene_failed_audit.json"
    if returncode != 2 or not audit.is_file() or any(p.name != "_diagnostics_failed" for p in out.iterdir()):
        return False
    data = read_json(audit)
    return (data["scene_passed_all_checks"] is False and data["violations"]
            and data["inter_unit_3d_intersections"] > 0 and not data["within_configured_budget"]
            and any(c["connection_status"] == "RESERVED" for c in data["pipeline_connections"]))


def java_shape(path):
    code = path.read_text(encoding="utf-8")
    classes = re.findall(r"^public\s+class\s+(\w+)\s*\{", code, flags=re.M)
    return classes == [path.stem] and code.count("{") == code.count("}")


def run_gate_g7(root_dir: Path, inject_fail: bool = False, *, evidence_dir=None,
                run_external=False, timeout_s=3600) -> dict:
    """Keep the legacy entry point. Use a unique workspace for CLI and target evidence."""
    root_dir = Path(root_dir).resolve()
    run = Path(tempfile.mkdtemp(prefix="g7-", dir=evidence_dir)).resolve()
    env = {**os.environ, "PYTHONPATH": str(root_dir / "src"), "PYTHONIOENCODING": "utf-8"}
    commands, spans = {}, {}
    stl_key = "stl_readback_2manifold"
    step_key = "step_script_ast_syntax"
    java_key = "comsol_java_static_class_and_syntax"  # Legacy name, lexical checks only.
    layers = dict.fromkeys((stl_key, step_key, java_key, *EXTERNAL), "NOT_RUN")
    build, scene, field = run / "out_build", run / "out_scene", run / "out_field"
    sweep, imported, negative = run / "out_sweep", run / "imported.json", run / "negative"
    single = "dvxt_detailed_01_lod1"
    single_stl = build / f"{single}.stl"
    cfg = root_dir / "configs"
    scene_data = {}

    def cli(label, args, verify):
        argv = [sys.executable, "-m", "regsolid_fw.cli", *map(str, args)]
        result = commands[label] = record_command(run, label, argv, root_dir, timeout_s, env)
        try:
            rc = result["returncode"]
            result["passed"] = bool((rc == 0 or label == "negative_failure_blocking") and verify(result))
        except Exception as exc:
            result.update(passed=False, reason=f"{type(exc).__name__}: {exc}")
        result["status"] = "PASS" if result["passed"] else "FAIL"

    def list_ok(record):
        names = (run / record["stdout"]).read_text(encoding="utf-8")
        return all(re.search(r"\b" + k + r"\b", names) for k in (
            "DVXT", "HXT", "WELLHEAD", "MANIFOLD", "UTA", "PLEM", "SPOOL_JUMPER",
            "FLOWLINE_SPOOL", "SEABED_CABLE_CORRIDOR"))

    def build_ok(_):
        for level in (1, 2, 3):
            stem = f"dvxt_detailed_01_lod{level}"
            for suffix in (".stl", "_step.py", "_ir.json"):
                if (build / (stem + suffix)).stat().st_size == 0:
                    return False
            if not read_json(build / (stem + "_validation.json"))["passed_all_gates"]:
                return False
            if not java_shape(build / f"Build_DVXT_DETAILED_01_LOD{level}.java"):
                return False
        return True

    def scene_ok(_):
        scene_data.update(read_json(scene / "scene_audit_report.json"))
        return default_scene_ok(scene_data)

    def field_ok(_):
        report = read_json(field / "field_18unit_audit.json")
        return (report["field_passed_all_checks"] is True and report["unit_count"] == 18
                and not field_gate_violations(report)
                and all((field / file).stat().st_size > 0 for file in (
                    "whole_field_solids_lod12.stl", "whole_field_porous_lod3.stl",
                    "bathymetry_seabed_terrain.stl", "BuildWholeFieldCOMSOL.java", "build_whole_field_step.py")))

    def sweep_ok(_):
        rows = read_json(sweep / "sweep_summary.json")
        return len(rows) == 2 and all(row["passed"] is True and row["faces"] > 0 for row in rows)

    cli("list-assets", ["list-assets"], list_ok)
    cli("build", ["build", "--config", cfg / "dvxt_detailed_valves_flanges.json",
                  "--all-lods", "--out", build], build_ok)
    cli("build-scene", ["build-scene", "--comsol-version", "cross_version", "--no-preview", "--out", scene], scene_ok)
    cli("build-field", ["build-field", "--out", field], field_ok)
    cli("sweep", ["sweep", "--preset", "PLEM", "--count", 2, "--out", sweep], sweep_ok)
    cli("import-cad", ["import-cad", "--stl", single_stl, "--input-unit", "m", "--out", imported],
        lambda _: read_json(imported)["asset_kind"] == "DVXT")
    cli("negative_failure_blocking", ["build-scene", "--scene-config",
        cfg / "scenes/negative_validation_failure_injection_scene.json", "--no-preview", "--out", negative],
        lambda r: negative_blocked(negative, r["returncode"]))

    def readback():
        for folder, stem in ((build, single), (scene, "whole_field_solids_lod12"),
                             (scene, "whole_field_porous_lod3"), (scene, "bathymetry_seabed_terrain")):
            v, f = read_stl(str(folder / f"{stem}.stl"))
            topology = audit_manifold(v, f)
            if not topology["is_2manifold"] or (folder == build and topology["shell_count"] != 1):
                return False
            spans[stem] = np.ptp(v, axis=0).tolist()
        # STEP cutter extends 1.5 m beyond each domain edge and has a different floor.
        spans["bathymetry_seabed_terrain"] = [v + 3.0 for v in spans["bathymetry_seabed_terrain"][:2]]
        return True

    def step_static():
        for script in (build / f"{single}_step.py", scene / "build_whole_field_step.py"):
            code = script.read_text(encoding="utf-8")
            ast.parse(code)
            if "UNIT_SCALE_M_TO_OCCT_MM = float(M)" not in code or "import_step(" not in code:
                return False
        return True

    def java_static():
        return all(java_shape(path) for path in (
            build / "Build_DVXT_DETAILED_01_LOD1.java", scene / "BuildSubseaSceneCOMSOL.java",
            scene / "BuildWholeFieldCOMSOL.java", field / "BuildWholeFieldCOMSOL.java"))

    errors = {}
    for key, check in ((stl_key, readback), (step_key, step_static), (java_key, java_static)):
        try:
            layers[key] = "PASS" if check() else "FAIL"
        except Exception as exc:
            layers[key] = "FAIL"
            errors[key] = f"{type(exc).__name__}: {exc}"
    passed = bool(not inject_fail and len(commands) == 7 and all(c["passed"] for c in commands.values())
                  and all(layers[k] == "PASS" for k in (stl_key, step_key, java_key)))
    if run_external and passed:
        external = run_external_checks(run, scene_data["units"], spans, timeout_s)
        for key in EXTERNAL:
            layers[key] = external[key]["status"]
    else:
        reason = "Python G7 failed" if not passed else "Target checks not requested or earlier Python gate failed"
        external = {key: {"status": "NOT_RUN", "reason": reason} for key in EXTERNAL}
    return {
        "passed": passed, "status": "PASS" if passed else "FAIL",
        "cli_commands_tested": commands, "backend_verification_layers": layers,
        "layer_errors": errors, "external_evidence": external,
        "evidence_directory": run.name if evidence_dir else str(run),
        "files_sha256": {p.relative_to(run).as_posix(): digest(p) for p in sorted(run.rglob("*")) if p.is_file()},
    }


def _gate_1(dist_dir, atlas, timeout_s):
    # Gate 1: All 9 Registered Archetypes + Detailed Tree + Oblique 3-Wing Single-Shell Zero Self-Intersections
    dvxt_sp = VerticalXmasTreeAsset.default_spec("DVXT_STD_01")
    dvxt_det_sp = VerticalXmasTreeAsset.detailed_tree_spec("DVXT_DETAILED_01")
    oblique_sp = VerticalXmasTreeAsset.default_spec("DVXT_OBLIQUE_3W")
    oblique_sp.wings = [
        WingSlotSpec("w0", azimuth_deg=0.0, anchor_z=1.08, lateral_offset_m=0.0, reach_m=1.18, arm_topology="dual_truss", payload_kind="connector_box", payload_size_m=0.36, payload_height_m=0.68),
        WingSlotSpec("w120", azimuth_deg=120.0, anchor_z=1.10, lateral_offset_m=0.0, reach_m=1.16, arm_topology="single_with_hanger", payload_kind="choke_cylinder", payload_size_m=0.38, payload_height_m=1.08),
        WingSlotSpec("w240", azimuth_deg=240.0, anchor_z=1.10, lateral_offset_m=0.0, reach_m=1.16, arm_topology="single_with_hanger", payload_kind="choke_cylinder", payload_size_m=0.38, payload_height_m=1.08),
    ]
    specs_g1 = [
        dvxt_sp,
        dvxt_det_sp,
        oblique_sp,
        HorizontalXmasTreeAsset.default_spec("HXT_COMPACT_01"),
        SubseaWellheadAsset.default_spec("WELLHEAD_PGB_01"),
        SubseaManifoldAsset.default_spec("MANIFOLD_4S_01"),
        TerminationAssemblyAsset.default_spec("UTA_PLET_01"),
        PipelineEndManifoldAsset.default_spec("PLEM_SKID_01"),
        RigidSpoolJumperAsset.default_spec("JUMPER_3P_01"),
        SeabedFlowlineSpoolAsset.default_spec("FLOWLINE_SPOOL_01"),
        SeabedCableCorridorAsset.default_spec("CABLE_BERM_01"),
    ]
    g1_audits = {}
    g1_code_checks_ok = True
    for sp in specs_g1:
        asset = create_asset(sp)
        asset.calibrate_lod3_forchheimer()
        for lod in ("lod1", "lod2", "lod3"):
            v, f, ir = asset.compile_manifold_mesh(lod_override=lod)
            bundle = export_stl_bundle(str(dist_dir / sp.asset_id.lower()), v, f, ir, strict=True,
                                       min_feature_threshold_m=0.85 * sp.policy.min_feature_m)
            g1_audits[f"{sp.asset_id}/{lod}"] = bundle["validation"]
            ast.parse(emit_build123d_script(ir))
        ir3 = ir
        j_cls = resolve_comsol_java_class_name(ir3)
        j3 = emit_comsol_java_method(ir3, class_name=j_cls)
        if ("sqrt(u^2+v^2+w^2)" not in j3) or (j3.count("{") != j3.count("}")) or (f"public class {j_cls}" not in j3):
            g1_code_checks_ok = False

    g1_pass = bool(
        g1_code_checks_ok
        and len(g1_audits) == 33
        and all(
            r["passed_all_gates"]
            and r["topology"]["self_intersections"] == 0
            and r["topology"]["shell_count"] == 1
            and r["topology"]["open_edges"] == 0
            and r["topology"]["non_manifold_edges"] == 0
            for r in g1_audits.values()
        )
    )
    return {
        "passed": g1_pass,
        "archetypes_verified": list(g1_audits.keys()),
    }


def _gate_2(dist_dir, atlas, timeout_s):
    # Gate 2: 32-Sample Halton Multi-Parameter Fuzzing
    cohort_32 = generate_halton_specs("DVXT", count=32, seed=2026)
    halton_pts = []
    g2_ok = 0
    for sp in cohort_32:
        ast_i = create_asset(sp)
        cal_i = ast_i.calibrate_lod3_forchheimer()
        vh, fh, irh = ast_i.compile_manifold_mesh()
        rh = validate_compiled_ir(vh, fh, irh, min_feature_threshold_m=0.85 * sp.policy.min_feature_m)
        if rh["passed_all_gates"] and rh["topology"]["self_intersections"] == 0:
            g2_ok += 1
        halton_pts.append({
            "span_x": sp.envelope.span_x,
            "x_area": rh["orthographic_blockage"]["x_frontal"]["projected_solid_area_m2"],
            "c2x": cal_i["c2_inv_m"][0],
        })
    g2_pass = bool(len(halton_pts) == g2_ok == 32)
    atlas["halton_pts"] = halton_pts
    return {
        "passed": g2_pass,
        "passed_count": f"{g2_ok}/32",
    }


def _gate_3(dist_dir, atlas, timeout_s):
    # Gate 3: CLI `import-cad` Blind Dirty-STL Reverse Parameter Extraction (Synthetic Reference CAD)
    dirty_sp = VerticalXmasTreeAsset.default_spec("DIRTY_BLIND")
    dirty_sp.envelope.span_x = 2.28
    dirty_sp.envelope.span_y = 1.86
    dirty_sp.wings[0].reach_m = 1.26
    dirty_sp.wings[1].reach_m = round(0.96 * 1.26, 4)
    v_dirty, f_dirty, _ = synthesize_detailed_dvxt_reference(dirty_sp)
    dirty_stl_path = dist_dir / "blind_synthetic_dirty_52k.stl"
    fitted_json_path = dist_dir / "blind_imported_spec.json"
    write_binary_stl(str(dirty_stl_path), v_dirty, f_dirty)

    cmd_res = record_command(
        dist_dir, "g3_import",
        [sys.executable, "-m", "regsolid_fw.cli", "import-cad", "--stl", str(dirty_stl_path),
         "--out", str(fitted_json_path)], ROOT_FW, timeout_s,
        {**os.environ, "PYTHONPATH": str(ROOT_FW / "src"), "PYTHONIOENCODING": "utf-8"},
    )
    if cmd_res["returncode"] != 0 or not fitted_json_path.is_file():
        return {"passed": False, "command": cmd_res}
    imported_spec = AssetControlSpec.from_json_file(str(fitted_json_path))
    g3_pass = bool(
        imported_spec.asset_kind == "DVXT"
        and imported_spec.wings
        and abs(imported_spec.envelope.span_x - 2.28) <= 0.08
        and abs(imported_spec.wings[0].reach_m - 1.26) <= 0.08
    )
    return {
        "passed": g3_pass,
        "reference_source": "synthetic_52k_detailed_dvxt_cad (not vendor manufacturing CAD)",
        "true_span_x": 2.28,
        "imported_span_x": imported_spec.envelope.span_x,
        "true_wing_reach": 1.26,
        "imported_wing_reach": imported_spec.wings[0].reach_m if imported_spec.wings else 0.0,
        "command": cmd_res,
    }


def _gate_4(dist_dir, atlas, timeout_s):
    # Gate 4: Parameter-Coupled Auto-Forchheimer Tensor Monotonicity
    c2_sweep = []
    for br in (0.18, 0.30, 0.43, 0.56, 0.68):
        sp_c = VerticalXmasTreeAsset.default_spec()
        sp_c.core.core_blockage_ratio = br
        cal = create_asset(sp_c).calibrate_lod3_forchheimer()
        c2_sweep.append({"blockage": br, "c2x": cal["c2_inv_m"][0], "c2y": cal["c2_inv_m"][1], "c2z": cal["c2_inv_m"][2]})
    c2x_vals = [d["c2x"] for d in c2_sweep]
    g4_pass = bool(all(c2x_vals[i + 1] > c2x_vals[i] for i in range(len(c2x_vals) - 1)))
    atlas["c2_sweep"] = c2_sweep
    return {
        "passed": g4_pass,
        "c2x_curve_inv_m": c2x_vals,
    }


def _gate_5(dist_dir, atlas, timeout_s):
    # Gate 5: 3D Viscous Crossflow (D3Q19 LES-LBM Surrogate) Wake Equivalence Benchmark
    dvxt_sp = VerticalXmasTreeAsset.default_spec("DVXT_STD_01")
    v_ref_std, f_ref_std, _ = synthesize_detailed_dvxt_reference(dvxt_sp)
    dvxt_asset = create_asset(dvxt_sp)
    cal_std = dvxt_asset.calibrate_lod3_forchheimer()
    v_l1, f_l1, _ = dvxt_asset.compile_manifold_mesh(lod_override="lod1")
    v_l2, f_l2, _ = dvxt_asset.compile_manifold_mesh(lod_override="lod2")
    v_l3, f_l3, _ = dvxt_asset.compile_manifold_mesh(lod_override="lod3")

    cfd_res = run_4tier_dvxt_cfd_benchmark(
        v_ref_std, f_ref_std, v_l1, f_l1, v_l2, f_l2, v_l3, f_l3, cal_std["c2_inv_m"]
    )
    g5_pass = bool(
        cfd_res["seabed_z0_max_velocity"] == 0.0
        and cfd_res["centerline_farwake_ux_lod1"] < 0.85
        and cfd_res["rmse_lod1_vs_raw_wake_pct"] <= 4.0
        and cfd_res["rmse_lod2_vs_lod1_farwake_pct"] <= 6.5
        and cfd_res["rmse_lod3_vs_lod1_farwake_pct"] <= 6.5
    )
    atlas["cfd_res"] = cfd_res
    return {
        "passed": g5_pass,
        "modeling_scope": cfd_res["modeling_scope"],
        "grid": cfd_res["grid_shape"],
        "seabed_z0_max_velocity": cfd_res["seabed_z0_max_velocity"],
        "mass_conservation_drift_pct": cfd_res["mass_conservation_drift_pct"],
        "centerline_farwake_ux_lod1": cfd_res["centerline_farwake_ux_lod1"],
        "rmse_lod1_vs_raw_wake_pct": cfd_res["rmse_lod1_vs_raw_wake_pct"],
        "rmse_lod2_vs_lod1_farwake_pct": cfd_res["rmse_lod2_vs_lod1_farwake_pct"],
        "rmse_lod3_vs_lod1_farwake_pct": cfd_res["rmse_lod3_vs_lod1_farwake_pct"],
    }


def _gate_6(dist_dir, atlas, timeout_s):
    # Gate 6: Undulating Terrain-Seated 18-Unit Field + 9-Unit Physically Mated Cluster Scene & NUMA Budget
    field_rep = compile_and_audit_field()
    scene_rep = SubseaTreeSceneGenerator(SubseaTreeSceneGenerator.default_xmas_tree_cluster_scene()).build_and_validate(strict=False)
    g6_pass = bool(
        field_rep["unit_count"] == 18
        and len(field_rep["jumper_clearance_details"]) == 4
        and not field_gate_violations(field_rep)
        and field_rep["seabed_domain_valid"]
        and field_rep["min_jumper_seabed_clearance_m"] >= 1.5
        and field_rep["max_jumper_endpoint_gap_m"] <= 1.5
        and field_rep["footprint_collisions"] == 0
        and field_rep["inter_unit_3d_intersections"] == 0
        and field_rep["max_terrain_under_skirt_gap_m"] <= 0.001
        and field_rep["fits_48core_numa_62gb"]
        and field_rep["mesh_reduction_pct"] >= 70.0
        and default_scene_ok(scene_rep)
        and scene_rep["max_port_pos_residual_m"] <= 0.001
    )
    atlas["field_rep"] = field_rep
    return {
        "passed": g6_pass,
        "field_violations": field_gate_violations(field_rep),
        "scene_violations": scene_rep["violations"],
        "field_units": field_rep["unit_count"],
        "field_posttrim_under_skirt_gap_mm": field_rep["max_terrain_under_skirt_gap_mm"],
        "scene_9unit_max_port_residual_mm": round(scene_rep["max_port_pos_residual_m"] * 1000.0, 4),
        "collisions": field_rep["footprint_collisions"],
        "inter_unit_3d_intersections": field_rep["inter_unit_3d_intersections"],
        "graded_elements_estimated": field_rep["graded_elements"],
        "estimated_ram_gb": field_rep["estimated_ram_graded_gb"],
        "is_ram_analytical_estimate": True,
    }


def summarize(gates):
    """The two legacy summary flags cover Python. Full status also requires all external checks."""
    states = []
    for name in GATE_NAMES:
        gate = gates[name]
        status = gate["status"]
        if gate["passed"] is not (status == "PASS"):
            raise ValueError(f"Inconsistent gate status and passed flag: {name}")
        states.append(status)
    python_status = aggregate(states)
    layers = gates[GATE_NAMES[-1]]["backend_verification_layers"]
    full = aggregate([python_status, *(layers[key] for key in EXTERNAL)])
    return {
        "python_7_gates_passed": python_status == "PASS",
        "all_7_gates_passed": python_status == "PASS",
        "all_7_gates_runtime_status": python_status,
        "full_target_engineering_acceptance_status": full,
    }


def exit_status(ledger, require_full):
    if not ledger["python_7_gates_passed"] or ledger["full_target_engineering_acceptance_status"] == "FAIL":
        return 1
    if require_full and ledger["full_target_engineering_acceptance_status"] != "PASS":
        return 2
    return 0


def package_versions():
    versions = {}
    for name in ("numpy", "scipy", "shapely", "matplotlib", "build123d", "cadquery-ocp"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def write_ledger(out, run, ledger):
    summary = summarize(ledger["gates"])
    if not ledger["completed"]:
        for key in ("all_7_gates_runtime_status", "full_target_engineering_acceptance_status"):
            if summary[key] == "PASS":
                summary[key] = "NOT_RUN"
        summary.update(all_7_gates_passed=False, python_7_gates_passed=False)
    ledger.update(summary)
    text = json.dumps(ledger, ensure_ascii=False, indent=2, allow_nan=False)
    for directory in (run, out):
        tmp = directory / (run.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(directory / LEDGER)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", "--out", default=str(ROOT_FW / "dist_demo"))
    parser.add_argument("--inject-fail-gate", choices=[f"G{i}" for i in range(1, 8)])
    parser.add_argument("--require-full", action="store_true",
                        help="Run STEP, comsolcompile and comsol batch after Python gates. Require all to pass.")
    parser.add_argument("--timeout-s", type=int, default=3600, help="Timeout per child process")
    args = parser.parse_args(argv)
    if args.timeout_s <= 0:
        parser.error("--timeout-s must be positive")
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=out))
    gates = {name: {"status": "NOT_RUN", "passed": False} for name in GATE_NAMES}
    gates[GATE_NAMES[-1]]["backend_verification_layers"] = dict.fromkeys(EXTERNAL, "NOT_RUN")
    inputs = [Path(__file__).resolve(), *(ROOT_FW / "src/regsolid_fw").rglob("*.py"),
              *(ROOT_FW / "configs").rglob("*.json")]
    ledger = {
        "framework_version": __version__, "started_utc": utc_now(), "run_directory": run.name,
        "execution_mode": "REQUIRE_FULL" if args.require_full else "PYTHON_ONLY",
        "scope": "Geometry and mesh only. Excludes solver convergence, manufacturing and certification.",
        "injected_failure": args.inject_fail_gate, "gates": gates, "completed": False,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "packages": package_versions()},
        "input_sha256": {p.relative_to(ROOT_FW).as_posix(): digest(p) for p in sorted(inputs)},
    }
    write_ledger(out, run, ledger)
    atlas = {}
    tasks = (_gate_1, _gate_2, _gate_3, _gate_4, _gate_5, _gate_6)
    for i, name in enumerate(GATE_NAMES):
        inject = args.inject_fail_gate == f"G{i+1}"
        try:
            if i < len(tasks):
                result = tasks[i](run, atlas, args.timeout_s)
            else:
                ready = all(gates[k]["status"] == "PASS" for k in GATE_NAMES[:-1])
                result = run_gate_g7(ROOT_FW, inject_fail=inject, evidence_dir=run,
                                     run_external=args.require_full and ready, timeout_s=args.timeout_s)
            if inject:
                result.update(passed=False, reason="Injected failure")
            result["status"] = "PASS" if result["passed"] is True else "FAIL"
            json.dumps(result, allow_nan=False)
            gates[name] = result
        except Exception as exc:
            gates[name].update(status="FAIL", passed=False, reason=f"{type(exc).__name__}: {exc}")
        write_ledger(out, run, ledger)

    # Visualization is supplemental. A plotting error must not erase acceptance evidence.
    if len(atlas) == 4:
        try:
            atlas_path = run / "regsolid_v3_12_acceptance_atlas.png"
            render_v3_12_atlas(atlas_path, **atlas)
            ledger["atlas"] = {"status": "PASS", "file": atlas_path.name}
        except Exception as exc:
            ledger["atlas"] = {"status": "FAIL", "reason": str(exc)}
    else:
        ledger["atlas"] = {"status": "NOT_RUN"}
    ledger.update(completed=True, finished_utc=utc_now())
    ledger.update(summarize(gates))
    ledger["exit_code"] = exit_status(ledger, args.require_full)
    write_ledger(out, run, ledger)
    print(json.dumps(ledger, ensure_ascii=True, indent=2))
    return ledger["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
