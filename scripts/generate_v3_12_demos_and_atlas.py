#!/usr/bin/env python3
"""
Target-Machine Demo Scene & 8-View Engineering Inspection Atlas Generator (`regsolid_fw` v3.12.0).

Generates:
1. All 5 representative demo scenes under `dist_scenes_v3_12/` (4 positive scenes + 1 quarantined negative scene).
2. An 8-panel high-resolution engineering inspection atlas (`regsolid_v3_12_8view_engineering_inspection.png`)
   covering all 8 required visual inspections in Section 十二:
   - View 1: 默认九单元三维总览 (3D 9-unit cluster assembly)
   - View 2: XY 俯视端口与路线 (XY planform port-mating & pipeline routing)
   - View 3: XZ 立面净空与嵌固 (XZ elevation clearance & seabed embedment)
   - View 4: 四个接头局部放大 (4-joint flange mating zoom-in with measured mm residuals)
   - View 5: 详细采油树阀门与法兰局部放大 (Detailed DVXT 5 exposed gate/ball/choke valves & API flanges)
   - View 6: BERM-UMB 与起伏海床贴地局部放大 (Subdivided BERM-UMB conformal seabed seating zoom-in)
   - View 7: LOD1 / LOD2 / LOD3 对比 (Tri-LOD geometry progression)
   - View 8: 碰撞与断开失败检测示意 (Negative collision & disconnected-port failure quarantine view)
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from regsolid_fw import (
    SubseaSceneSpec,
    SubseaTreeSceneGenerator,
    VerticalXmasTreeAsset,
    create_asset,
)


def render_8view_inspection_atlas(default_rep: dict, neg_rep: dict, out_png: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(20.0, 11.2), dpi=170)
    fig.patch.set_facecolor("#F8FAFC")
    fig.suptitle(
        "regsolid_fw v3.12 海底采油树场景八视图工程几何审查图集 (场景网格与审计报告)",
        fontsize=14.5, fontweight="bold", color="#0F172A", y=0.975,
    )
    lod_pal = {"lod1": "#0D9488", "lod2": "#0284C7", "lod3": "#D97706"}
    bf = default_rep["terrain"]
    x0, x1, y0, y1 = default_rep["domain_box_xy_m"]

    # 1. 3D 9-unit overview
    ax1 = fig.add_subplot(2, 4, 1, projection="3d")
    gx, gy = np.linspace(x0, x1, 32), np.linspace(y0, y1, 24)
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    ax1.plot_surface(GX, GY, bf.elevation_grid(gx, gy), cmap="ocean", alpha=0.25, linewidth=0)
    for _uid, lod, vw, fw in default_rep["world_meshes"]:
        st = max(1, len(fw) // 700)
        ax1.add_collection3d(Poly3DCollection(vw[fw[::st]], facecolor=lod_pal[lod], edgecolor="#0F172A", linewidths=0.08, alpha=0.85))
    ax1.view_init(elev=25, azim=-54)
    ax1.set_title("1. 默认九单元三维总览", fontsize=9.8, fontweight="bold")

    # 2. XY Planform Port & Routing
    ax2 = fig.add_subplot(2, 4, 2)
    Z2 = bf.elevation_grid(gx, gy)
    ax2.contourf(gx, gy, Z2.T, levels=12, cmap="GnBu", alpha=0.68)
    for (_uid, lod, vw, _fw) in default_rep["world_meshes"]:
        b0, b1 = vw[:, :2].min(axis=0), vw[:, :2].max(axis=0)
        ax2.add_patch(plt.Rectangle((b0[0], b0[1]), b1[0] - b0[0], b1[1] - b0[1], facecolor=lod_pal[lod], edgecolor="#0F172A", alpha=0.55))
    for c in default_rep["pipeline_connections"]:
        p0, p1 = c["host_from_port_enu_m"], c["host_to_port_enu_m"]
        ax2.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#047857", lw=2.2)
        ax2.scatter([p0[0], p1[0]], [p0[1], p1[1]], color="#059669", s=26, zorder=6)
    ax2.set_xlim(x0, x1); ax2.set_ylim(y0, y1)
    ax2.set_title("2. XY 俯视端口物理对接与管道路由", fontsize=9.8, fontweight="bold")

    # 3. XZ Elevation Clearance & Embedment
    ax3 = fig.add_subplot(2, 4, 3)
    xs_l = np.linspace(x0, x1, 100)
    ax3.plot(xs_l, [bf.elevation(float(v), 0.0) for v in xs_l], color="#334155", lw=2.0)
    for (_uid, lod, vw, _fw) in default_rep["world_meshes"]:
        ax3.add_patch(plt.Rectangle((float(vw[:, 0].min()), float(vw[:, 2].min())), float(vw[:, 0].max() - vw[:, 0].min()), float(vw[:, 2].max() - vw[:, 2].min()), facecolor=lod_pal[lod], edgecolor="#0F172A", alpha=0.50))
    ax3.set_title(f"3. XZ 立面嵌固与桥下净空 (min={default_rep['min_jumper_seabed_clearance_m']:.2f}m)", fontsize=9.5, fontweight="bold")

    # 4. 4-Joint Flange Mating Residuals Zoom-In
    ax4 = fig.add_subplot(2, 4, 4)
    labels_4, pos_mm, mesh_mm = [], [], []
    for c in default_rep["pipeline_connections"]:
        labels_4.extend([f"{c['link_id']}→{c['from_unit']}", f"{c['link_id']}→{c['to_unit']}"])
        pos_mm.extend([c["port_pos_residual_from_m"] * 1000.0, c["port_pos_residual_to_m"] * 1000.0])
        mesh_mm.extend([c["mesh_surface_gap_from_m"] * 1000.0, c["mesh_surface_gap_to_m"] * 1000.0])
    x_idx = np.arange(len(labels_4))
    ax4.bar(x_idx - 0.16, pos_mm, width=0.30, color="#0D9488", label="端口面中心残差 (mm)")
    ax4.bar(x_idx + 0.16, mesh_mm, width=0.30, color="#0284C7", label="STL网格表面间距 (mm)")
    policy = default_rep["validation_policy"]
    pos_limit = 1000 * policy["max_port_pos_residual_m"]
    mesh_limit = 1000 * policy["max_port_mesh_gap_m"]
    ax4.axhline(pos_limit, color="#0D9488", ls="--", label=f"位置限值 {pos_limit:g} mm")
    ax4.axhline(mesh_limit, color="#0284C7", ls=":", label=f"网格限值 {mesh_limit:g} mm")
    ax4.set_xticks(x_idx); ax4.set_xticklabels(labels_4, rotation=18, fontsize=7.5)
    ax4.set_ylim(0.0, 1.25 * max(pos_limit, mesh_limit, *pos_mm, *mesh_mm, 0.01))
    ax4.legend(fontsize=7.5)
    ax4.set_title(f"4. {len(labels_4)} 个接头的端面位置与局部网格间隙", fontsize=9.5, fontweight="bold")

    # 5. Detailed DVXT 5 Exposed Valves & Flanges Zoom-In
    ax5 = fig.add_subplot(2, 4, 5, projection="3d")
    vt1, ft1, _ = create_asset(VerticalXmasTreeAsset.detailed_tree_spec("XT_ZOOM")).compile_manifold_mesh("lod1")
    ax5.add_collection3d(Poly3DCollection(vt1[ft1], facecolor="#0D9488", edgecolor="#0F172A", linewidths=0.10, alpha=0.88))
    ax5.set_xlim(-1.6, 1.6); ax5.set_ylim(-1.4, 1.4); ax5.set_zlim(0.0, 3.6)
    ax5.view_init(elev=18, azim=-38)
    ax5.set_title("5. 详细采油树五阀(闸/球/节流)与法兰外露放大", fontsize=9.3, fontweight="bold")

    # 6. Subdivided BERM-UMB Conformal Seabed Seating Zoom-In
    ax6 = fig.add_subplot(2, 4, 6)
    berm_vw = [vw for (uid, _l, vw, _fw) in default_rep["world_meshes"] if uid == "BERM-UMB"][0]
    xb = np.linspace(-21.0, -8.0, 80)
    zb_bed = [bf.elevation(float(x), -13.5) for x in xb]
    ax6.plot(xb, zb_bed, color="#0F172A", lw=2.2, label="起伏海床 z_bed(x, y=-13.5m)")
    bot_pts = berm_vw[np.abs(berm_vw[:, 1] + 13.5) <= 0.9]
    ax6.scatter(bot_pts[:, 0], bot_pts[:, 2], s=8, color="#D97706", alpha=0.75, label="细分后 BERM-UMB 顶点")
    ax6.legend(fontsize=7.8)
    ax6.set_title(f"6. BERM-UMB 细分贴地放大 (最大缝={default_rep['max_terrain_under_skirt_gap_mm']:.3f}mm)", fontsize=9.3, fontweight="bold")

    # 7. Tri-LOD Comparison
    ax7 = fig.add_subplot(2, 4, 7)
    ast_cmp = create_asset(VerticalXmasTreeAsset.detailed_tree_spec("XT_LOD_CMP"))
    lod_faces = [len(ast_cmp.compile_manifold_mesh(l)[1]) for l in ("lod1", "lod2", "lod3")]
    ax7.bar(["LOD-1\n(高精实体+法兰)", "LOD-2\n(尾流钝体骨架)", "LOD-3\n(各向异性多孔域)"], lod_faces, color=["#0D9488", "#0284C7", "#D97706"])
    for i, fc in enumerate(lod_faces):
        ax7.text(i, fc + 60, f"{fc} tris", ha="center", fontsize=8.5, fontweight="bold")
    ax7.set_ylim(0, max(lod_faces) * 1.18)
    ax7.set_title("7. LOD1 / LOD2 / LOD3 几何细节层级对比", fontsize=9.5, fontweight="bold")

    # 8. Negative Collision & Disconnected Failure Detection
    ax8 = fig.add_subplot(2, 4, 8)
    for (_uid, _lod, vw, _fw), u in zip(neg_rep["world_meshes"], neg_rep["units"]):
        b0, b1 = vw[:, :2].min(axis=0), vw[:, :2].max(axis=0)
        bad = any(u["unit_id"] in (p["unit_a"], p["unit_b"]) for p in neg_rep["collision_pairs_3d"])
        ax8.add_patch(plt.Rectangle((b0[0], b0[1]), b1[0] - b0[0], b1[1] - b0[1], facecolor="#FCA5A5" if bad else "#CBD5E1", edgecolor="#B91C1C" if bad else "#334155", lw=1.6, alpha=0.68))
        ax8.text(0.5 * (b0[0] + b1[0]), 0.5 * (b0[1] + b1[1]), u["unit_id"], fontsize=7.5, ha="center", fontweight="bold")
    ax8.set_xlim(-4.0, 17.0); ax8.set_ylim(-5.0, 5.0)
    ax8.set_title(f"8. 碰撞与预留断开阻断示意 ({len(neg_rep['violations'])} 项违规已拦截)", fontsize=9.3, fontweight="bold", color="#991B1B")

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.94])
    fig.savefig(out_png, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "dist_scenes_v3_12")
    out_root = parser.parse_args().out
    out_root.mkdir(parents=True, exist_ok=True)
    scenes_dir = ROOT / "configs/scenes"

    positive_scenes = [
        "xmas_tree_cluster_scene.json",
        "flat_seabed_single_tree_comsol_scene.json",
        "sloped_seabed_asymmetric_twin_jumper_scene.json",
        "millimeter_input_unit_scene.json",
    ]
    default_rep_full = None
    for s_name in positive_scenes:
        sc = SubseaSceneSpec.from_json_file(str(scenes_dir / s_name))
        gen = SubseaTreeSceneGenerator(sc)
        target = out_root / sc.scene_id.lower()
        gen.export_bundle(str(target), comsol_target_version="cross_version", strict=True)
        if s_name == "xmas_tree_cluster_scene.json":
            default_rep_full = gen.build_and_validate(comsol_target_version="cross_version", strict=True)
        print(f"[OK] Exported positive scene: {sc.scene_id} -> {target}")

    neg_sc = SubseaSceneSpec.from_json_file(str(scenes_dir / "negative_validation_failure_injection_scene.json"))
    neg_gen = SubseaTreeSceneGenerator(neg_sc)
    neg_target = out_root / neg_sc.scene_id.lower()
    try:
        neg_gen.export_bundle(str(neg_target), strict=True)
        raise RuntimeError("Negative failure-injection scene unexpectedly passed strict export!")
    except ValueError as exc:
        diag = neg_target / "_diagnostics_failed" / "scene_failed_audit.json"
        if not diag.is_file() or any(p.name != "_diagnostics_failed" for p in neg_target.iterdir()):
            raise
        report = json.loads(diag.read_text(encoding="utf-8"))
        if report["scene_passed_all_checks"] or not report["violations"] or not any(
                c["connection_status"] == "RESERVED" for c in report["pipeline_connections"]):
            raise
        print(f"[OK] Quarantined negative scene as expected: {exc}")
    neg_rep_full = neg_gen.build_and_validate(strict=False)

    atlas_path = out_root / "regsolid_v3_12_8view_engineering_inspection.png"
    render_8view_inspection_atlas(default_rep_full, neg_rep_full, atlas_path)
    print(f"[OK] Rendered 8-view engineering inspection atlas -> {atlas_path}")


if __name__ == "__main__":
    main()
