#!/usr/bin/env python3
"""
End-to-End Python Example: Parametric Subsea Xmas Tree Scene Assembly, Port-Routed Pipelines,
3D Collision Verification & Multi-Backend COMSOL / STEP / STL Export.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from regsolid_fw import SubseaTreeSceneGenerator


def main() -> None:
    scene_spec = SubseaTreeSceneGenerator.default_xmas_tree_cluster_scene()
    generator = SubseaTreeSceneGenerator(scene_spec)
    out_dir = ROOT / "dist_scene_demo"
    report = generator.export_bundle(
        str(out_dir),
        comsol_target_version="cross_version",
        export_per_unit_stls=True,
        render_preview=True,
        strict=True,
    )
    print(f"Scene ID              : {report['scene_id']}")
    print(f"Coordinate / Units    : {report['coordinate_frame']} | {report['unit_system']}")
    print(f"Total Units & LODs    : {report['unit_count']} units -> {report['lod_counts']}")
    print(f"2D / 3D Collisions    : {report['footprint_collisions']} / {report['inter_unit_3d_intersections']}")
    print(f"Max Seabed Skirt Gap  : {report['max_terrain_under_skirt_gap_m'] * 1000.0:.2f} mm")
    print(f"Pipeline Connections  : {len(report['pipeline_connections'])} routed links")
    print(f"Estimated COMSOL Mesh : {report['graded_elements']:,} cells ({report['estimated_ram_graded_gb']} GB)")
    print(f"Audit JSON            : {report['audit_report_path']}")


if __name__ == "__main__":
    main()
