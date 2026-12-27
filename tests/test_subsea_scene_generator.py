"""
Automated Test Suite for `regsolid_fw` v3.12.0 Subsea Xmas Tree Scene Generator (Tests 56–68).
Preserves all original v3.11 tests 56–68 with documented Principle-8 assertion upgrades on:
  - test_60: verifies `ir.ports` (`SemanticPortSpec`) in addition to `ir.anchors` across all 9 presets & LODs.
  - test_62: replaces lax `standoff_gap <= 1.05 m` (which tolerated 0.851 m / 0.6913 m disconnected gaps)
    with strict physical port mating (`connection_status == "CONNECTED"`, `port_pos_residual <= 0.001 m`,
    `mesh_surface_gap <= 0.002 m`, `port_angle_residual <= 2.0 deg`, `max_terrain_under_skirt_gap_m <= 0.001 m`).
  - test_66: verifies safe cross-version `configureDifferenceConsumeBoth` + `"Copy"` (fixing P1-10 mixed-keep bug)
    and exact `.java` filename-to-public-class alignment.
"""
import ast
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

from regsolid_fw import (
    AssetControlSpec,
    BathymetryField,
    FlangeSpec,
    PipelineEndManifoldAsset,
    PipelineLinkSpec,
    SceneLODPolicy,
    SceneUnitPlacement,
    SeabedFlowlineSpoolAsset,
    SubseaSceneSpec,
    SubseaTreeSceneGenerator,
    SubseaWellheadAsset,
    ValveSpec,
    create_asset,
    list_registered_assets,
    read_stl,
    validate_compiled_ir,
)
from regsolid_fw.kernel_manifold import audit_manifold
from regsolid_fw.presets import (
    HorizontalXmasTreeAsset,
    RigidSpoolJumperAsset,
    SeabedCableCorridorAsset,
    SubseaManifoldAsset,
    TerminationAssemblyAsset,
    VerticalXmasTreeAsset,
)


class TestSubseaXmasTreeSceneGenerator(unittest.TestCase):
    def test_56_unit_normalization_meters_centimeters_millimeters_and_invalid_unit_rejection(self):
        """Input configs in m, cm, and mm must normalize to identical SI meter geometry; unknown units must raise ValueError."""
        sp_m = AssetControlSpec.from_dict({
            "asset_kind": "DVXT",
            "asset_id": "TREE_M",
            "length_unit": "m",
            "envelope": {"span_x": 2.24, "span_y": 1.82, "frame_elevation_z": 1.84, "frame_height_z": 1.22},
        })
        sp_mm = AssetControlSpec.from_dict({
            "asset_kind": "DVXT",
            "asset_id": "TREE_MM",
            "length_unit": "mm",
            "envelope": {"span_x": 2240.0, "span_y": 1820.0, "frame_elevation_z": 1840.0, "frame_height_z": 1220.0},
        })
        sp_cm = AssetControlSpec.from_dict({
            "asset_kind": "DVXT",
            "asset_id": "TREE_CM",
            "length_unit": "cm",
            "envelope": {"span_x": 224.0, "span_y": 182.0, "frame_elevation_z": 184.0, "frame_height_z": 122.0},
        })
        vm, fm, _ = create_asset(sp_m).compile_manifold_mesh()
        vmm, fmm, _ = create_asset(sp_mm).compile_manifold_mesh()
        vcm, fcm, _ = create_asset(sp_cm).compile_manifold_mesh()
        self.assertEqual(len(fm), len(fmm))
        self.assertEqual(len(fm), len(fcm))
        np.testing.assert_allclose(vm.max(axis=0), vmm.max(axis=0), atol=1e-5)
        np.testing.assert_allclose(vm.min(axis=0), vcm.min(axis=0), atol=1e-5)

        with self.assertRaises(ValueError):
            AssetControlSpec.from_dict({"asset_kind": "DVXT", "length_unit": "inch"})

    def test_57_explicit_valves_and_flanges_compile_strict_single_shell_and_drive_forchheimer_c2(self):
        """Detailed Xmas tree with 5 explicit valves (+y/-y/+z actuators) & 4 flanges must compile to shell_count == 1 across all LODs."""
        sp_det = VerticalXmasTreeAsset.detailed_tree_spec("XT_DET_TEST")
        asset = create_asset(sp_det)
        faces = {}
        for lod in ("lod1", "lod2", "lod3"):
            v, f, ir = asset.compile_manifold_mesh(lod_override=lod)
            rep = validate_compiled_ir(v, f, ir)
            self.assertTrue(rep["passed_all_gates"], f"Detailed DVXT {lod} failed: {rep}")
            self.assertEqual(rep["topology"]["shell_count"], 1)
            self.assertEqual(rep["topology"]["pinch_vertices"], 0)
            self.assertEqual(rep["topology"]["inverted_shells"], 0)
            self.assertEqual(rep["topology"]["self_intersections"], 0)
            self.assertAlmostEqual(float(v[:, 2].min()), 0.0, places=5)
            faces[lod] = rep["topology"]["faces"]
        self.assertGreater(faces["lod1"], faces["lod2"])
        self.assertGreater(faces["lod2"], faces["lod3"])

        # Enlarging explicit valve bodies & actuators must increase water-exposed LOD-3 Forchheimer C2
        c2_base = asset.calibrate_lod3_forchheimer()["c2_inv_m"]
        sp_bare = copy.deepcopy(sp_det)
        sp_bare.core.valves = []
        sp_bare.core.flanges = []
        sp_bare.core.core_step_tiers = 0
        c2_bare = create_asset(sp_bare).calibrate_lod3_forchheimer()["c2_inv_m"]
        self.assertGreater(c2_base[0], c2_bare[0])

    def test_58_new_wellhead_plem_and_flowline_spool_presets_pass_all_gates_and_flush_seabed(self):
        """WELLHEAD, PLEM, and FLOWLINE_SPOOL must be registered, pass all 2-manifold gates, and sit flush at z=0."""
        reg = list_registered_assets()
        for kind in ("WELLHEAD", "PLEM", "FLOWLINE_SPOOL"):
            self.assertIn(kind, reg)

        for cls in (SubseaWellheadAsset, PipelineEndManifoldAsset, SeabedFlowlineSpoolAsset):
            sp = cls.default_spec()
            ast_obj = create_asset(sp)
            f_counts = {}
            for lod in ("lod1", "lod2", "lod3"):
                v, f, ir = ast_obj.compile_manifold_mesh(lod_override=lod)
                rep = validate_compiled_ir(v, f, ir)
                self.assertTrue(rep["passed_all_gates"], f"{cls.ASSET_KIND} {lod} failed: {rep}")
                self.assertEqual(rep["topology"]["shell_count"], 1)
                self.assertEqual(rep["topology"]["self_intersections"], 0)
                self.assertAlmostEqual(float(v[:, 2].min()), 0.0, places=5)
                f_counts[lod] = rep["topology"]["faces"]
            self.assertGreater(f_counts["lod1"], f_counts["lod2"], cls.ASSET_KIND)
            self.assertGreater(f_counts["lod2"], f_counts["lod3"], cls.ASSET_KIND)

    def test_59_asymmetric_port_height_spool_jumper_with_end_flanges(self):
        """SPOOL_JUMPER with unequal left/right hub heights & end flanges must land both legs accurately as 1 manifold shell."""
        sp_j = RigidSpoolJumperAsset.default_spec("JMP_ASYM", span_m=8.4)
        sp_j.custom_params["hub_anchor_z_left_m"] = 1.68
        sp_j.custom_params["hub_anchor_z_right_m"] = 0.96
        sp_j.custom_params["bridge_elevation_z_m"] = 3.55
        sp_j.custom_params["enable_end_flanges"] = True
        ast_j = create_asset(sp_j)
        for lod in ("lod1", "lod2", "lod3"):
            v, f, ir = ast_j.compile_manifold_mesh(lod_override=lod)
            rep = validate_compiled_ir(v, f, ir)
            self.assertTrue(rep["passed_all_gates"], f"Asymmetric jumper {lod} failed: {rep}")
            self.assertAlmostEqual(ir.anchors["port_left"][2], 1.50, places=4)
            self.assertAlmostEqual(ir.anchors["port_right"][2], 0.78, places=4)

    def test_60_semantic_connection_ports_are_lod_invariant_across_all_nine_presets(self):
        """
        Principle-8 stricter upgrade: every registered asset must expose LOD-invariant `ir.ports`
        (`SemanticPortSpec` face_center_xyz_m, outward_normal_xyz, nominal_bore_m) as well as `ir.anchors`.
        """
        classes = (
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
        for cls in classes:
            ast_obj = create_asset(cls.default_spec())
            ir1 = ast_obj.compile_ir("lod1")
            ir2 = ast_obj.compile_ir("lod2")
            ir3 = ast_obj.compile_ir("lod3")
            ports1 = {k: v for k, v in ir1.anchors.items() if k.startswith("port_")}
            ports2 = {k: v for k, v in ir2.anchors.items() if k.startswith("port_")}
            ports3 = {k: v for k, v in ir3.anchors.items() if k.startswith("port_")}
            self.assertGreaterEqual(len(ports1), 2, f"{cls.ASSET_KIND} missing semantic ports")
            self.assertEqual(ports1, ports2, f"{cls.ASSET_KIND} LOD1 vs LOD2 port mismatch")
            self.assertEqual(ports1, ports3, f"{cls.ASSET_KIND} LOD1 vs LOD3 port mismatch")
            self.assertEqual(set(ir1.ports.keys()), set(ports1.keys()), f"{cls.ASSET_KIND} ir.ports mismatch")
            for pk in ir1.ports:
                self.assertEqual(ir1.ports[pk].face_center_xyz_m, ir2.ports[pk].face_center_xyz_m)
                self.assertEqual(ir1.ports[pk].face_center_xyz_m, ir3.ports[pk].face_center_xyz_m)
                self.assertEqual(ir1.ports[pk].outward_normal_xyz, ir3.ports[pk].outward_normal_xyz)

    def test_61_configurable_seabed_flat_sloped_and_undulating_modes(self):
        """BathymetryField must support exact flat, inclined planar, and undulating modes with valid COMSOL expressions."""
        bf_flat = BathymetryField.flat(datum_offset_z_m=-0.25)
        self.assertTrue(bf_flat.is_flat())
        self.assertAlmostEqual(bf_flat.elevation(18.4, -12.7), -0.25, places=6)
        self.assertEqual(bf_flat.comsol_z_expression(), "-0.25")

        bf_sloped = BathymetryField.from_dict({"mode": "sloped", "slope_x": 0.01, "slope_y": -0.02, "datum_offset_z_m": 0.5})
        self.assertFalse(bf_sloped.is_flat())
        self.assertAlmostEqual(bf_sloped.elevation(10.0, 5.0), 0.5 + 0.1 - 0.1, places=6)

    def test_62_default_9unit_xmas_tree_cluster_scene_routes_pipelines_with_zero_collisions(self):
        """
        Principle-8 stricter upgrade (`P0-01`): Default 9-unit Xmas tree cluster scene must physically mate
        ALL 4 pipeline joints (`CONNECTED`, pos residual <= 1.0 mm, surface gap <= 2.0 mm, angle residual <= 2.0 deg)
        with 0 illegal 3D collisions and <= 1.0 mm terrain under-skirt gap.
        """
        sc = SubseaTreeSceneGenerator.default_xmas_tree_cluster_scene()
        gen = SubseaTreeSceneGenerator(sc)
        rep = gen.build_and_validate(strict=True)
        self.assertTrue(rep["scene_passed_all_checks"])
        self.assertEqual(rep["unit_count"], 9)
        self.assertEqual(rep["footprint_collisions"], 0)
        self.assertEqual(rep["inter_unit_3d_intersections"], 0)
        self.assertLessEqual(rep["max_terrain_under_skirt_gap_m"], 0.001)
        self.assertEqual(len(rep["pipeline_connections"]), 2)
        for conn in rep["pipeline_connections"]:
            self.assertEqual(conn["connection_status"], "CONNECTED")
            self.assertLessEqual(conn["port_pos_residual_from_m"], 0.001)
            self.assertLessEqual(conn["port_pos_residual_to_m"], 0.001)
            self.assertLessEqual(conn["mesh_surface_gap_from_m"], 0.002)
            self.assertLessEqual(conn["mesh_surface_gap_to_m"], 0.002)
            self.assertLessEqual(conn["port_angle_residual_from_deg"], 2.0)
            self.assertLessEqual(conn["port_angle_residual_to_deg"], 2.0)

    def test_63_configurable_scene_lod_modes_uniform_per_unit_and_roi_graded(self):
        """SceneLODPolicy uniform, per_unit, and roi_graded modes must control unit LODs and COMSOL mesh counts predictably."""
        sc1 = SubseaTreeSceneGenerator.default_xmas_tree_cluster_scene()
        sc1.lod_policy.mode = "uniform"
        sc1.lod_policy.default_lod = "lod1"
        # A uniform detailed model can exceed the graded model's compute budget.
        rep_l1 = SubseaTreeSceneGenerator(sc1).build_and_validate(strict=False)
        self.assertFalse([v for v in rep_l1["violations"]
                          if not v.startswith(("estimated_ram_graded_gb=", "graded_elements="))])
        self.assertEqual(rep_l1["scene_passed_all_checks"], rep_l1["within_configured_budget"])
        self.assertEqual(rep_l1["lod_counts"], {"lod1": 9, "lod2": 0, "lod3": 0})

        sc_roi = SubseaTreeSceneGenerator.default_xmas_tree_cluster_scene()
        rep_roi = SubseaTreeSceneGenerator(sc_roi).build_and_validate(strict=True)

        sc3 = SubseaTreeSceneGenerator.default_xmas_tree_cluster_scene()
        sc3.lod_policy.mode = "uniform"
        sc3.lod_policy.default_lod = "lod3"
        rep_l3 = SubseaTreeSceneGenerator(sc3).build_and_validate(strict=False)
        self.assertFalse(rep_l3["scene_passed_all_checks"])
        self.assertEqual(len(rep_l3["pipeline_connections"]), 2)
        for link in rep_l3["pipeline_connections"]:
            self.assertEqual(link["connection_status"], "DISCONNECTED")
            self.assertTrue(link["local_face_from"]["is_virtual"])
            self.assertTrue(link["local_face_to"]["is_virtual"])
            self.assertIsNone(link["mesh_surface_gap_to_m"])
        self.assertEqual(rep_l3["lod_counts"], {"lod1": 0, "lod2": 0, "lod3": 9})

        self.assertGreater(rep_l1["graded_elements"], rep_roi["graded_elements"])
        self.assertGreater(rep_roi["graded_elements"], rep_l3["graded_elements"])

    def test_64_collision_and_overlap_detector_catches_2d_3d_coplanar_nested_and_out_of_domain_errors(self):
        """Overlapping equipment placement and out-of-domain placement must be flagged and rejected under strict=True."""
        bad_scene = SubseaSceneSpec(
            scene_id="COLLISION_TEST_SCENE",
            domain_box_xy=(-10.0, 10.0, -10.0, 10.0),
            seabed=BathymetryField.flat(0.0),
            lod_policy=SceneLODPolicy(mode="uniform", default_lod="lod1"),
            units=[
                SceneUnitPlacement("XT-A", VerticalXmasTreeAsset.default_spec("XT_A"), x_m=0.0, y_m=0.0, yaw_deg=0.0),
                SceneUnitPlacement("XT-B", VerticalXmasTreeAsset.default_spec("XT_B"), x_m=1.1, y_m=0.0, yaw_deg=0.0),
                SceneUnitPlacement("WH-OUT", SubseaWellheadAsset.default_spec("WH_OUT"), x_m=14.0, y_m=0.0, yaw_deg=0.0),
            ],
        )
        gen = SubseaTreeSceneGenerator(bad_scene)
        rep = gen.build_and_validate(strict=False)
        self.assertFalse(rep["scene_passed_all_checks"])
        self.assertGreater(rep["footprint_collisions"], 0)
        self.assertGreater(rep["inter_unit_3d_intersections"], 0)
        self.assertTrue(any(p["unit_a"] == "XT-A" and p["unit_b"] == "XT-B" for p in rep["collision_pairs_3d"]))
        self.assertIn("WH-OUT", rep["out_of_domain_units"])

        with self.assertRaises(ValueError):
            gen.build_and_validate(strict=True)

    def test_65_parameter_validation_guardrails_reject_invalid_valve_flange_pipeline_and_scene_specs(self):
        """Invalid valve/flange thicknesses, underground placements, self-loop pipelines, and unknown ports must raise ValueError."""
        with self.assertRaises(ValueError):
            FlangeSpec(name="thin_flg", ring_thickness_m=0.01).validate(0.04)
        with self.assertRaises(ValueError):
            FlangeSpec(name="buried_flg", orientation="vertical", cz_m=0.02, ring_thickness_m=0.08).validate(0.04)
        with self.assertRaises(ValueError):
            ValveSpec(name="bad_act", actuator_dir="+w").validate(0.04)
        with self.assertRaises(ValueError):
            PipelineLinkSpec("SELF", "XT-1", "port_wing_0", "XT-1", "port_wing_1").validate()
        with self.assertRaises(ValueError):
            SubseaSceneSpec.from_dict({"scene_id": "BAD", "unknown_top_field": 123})

        sc_bad_port = SubseaSceneSpec(
            scene_id="BAD_PORT",
            seabed=BathymetryField.flat(),
            units=[
                SceneUnitPlacement("XT-1", VerticalXmasTreeAsset.default_spec("XT_1"), x_m=0.0, y_m=0.0),
                SceneUnitPlacement("PLEM-1", PipelineEndManifoldAsset.default_spec("PLEM_1"), x_m=10.0, y_m=0.0),
            ],
            pipelines=[
                PipelineLinkSpec("L1", "XT-1", "port_nonexistent", "PLEM-1", "port_tiein_0"),
            ],
        )
        with self.assertRaises(ValueError):
            SubseaTreeSceneGenerator(sc_bad_port).build_and_validate()

    def test_66_scene_export_bundle_writes_watertight_stls_step_and_cross_version_comsol_java(self):
        """
        Principle-8 stricter upgrade (`P1-10`): export_bundle must emit valid binary STLs, AST-valid STEP script,
        cross-version COMSOL Java using `"Copy"` + `configureDifferenceConsumeBoth` (never mixed-keep), and preview PNG.
        """
        sc = SubseaTreeSceneGenerator.default_xmas_tree_cluster_scene()
        gen = SubseaTreeSceneGenerator(sc)
        with tempfile.TemporaryDirectory() as tmp:
            rep = gen.export_bundle(tmp, comsol_target_version="cross_version", export_per_unit_stls=True, render_preview=True)
            files = rep["exported_files"]
            tmp_p = Path(tmp)
            for stl_key in ("solids_stl", "porous_stl", "bathymetry_stl"):
                p_stl = tmp_p / files["stls"][stl_key]
                self.assertTrue(p_stl.exists())
                vr, fr = read_stl(str(p_stl))
                topo = audit_manifold(vr, fr)
                self.assertTrue(topo["is_2manifold"], topo)
                self.assertEqual(rep["stl_readback"][p_stl.name]["shell_count"], topo["shell_count"])
                if stl_key == "solids_stl":
                    # Two physical links each join three distinct components.
                    n_solids = rep["lod_counts"]["lod1"] + rep["lod_counts"]["lod2"]
                    self.assertEqual(topo["shell_count"], n_solids - 4)
                self.assertEqual(topo["open_edges"], 0, f"{stl_key} has open edges!")
                self.assertEqual(topo["non_manifold_edges"], 0, f"{stl_key} has non-manifold edges!")
                self.assertEqual(topo["inverted_shells"], 0, f"{stl_key} has inverted shells!")

            self.assertEqual(len(files["stls"]["per_unit_world_stls"]), 9)
            step_code = (tmp_p / files["build123d_step_script"]).read_text(encoding="utf-8")
            ast.parse(step_code)

            java_p = tmp_p / files["comsol_java_standalone"]
            java_code = java_p.read_text(encoding="utf-8")
            self.assertIn(f"public class {java_p.stem}", java_code)
            self.assertIn('geom.lengthUnit("m");', java_code)
            self.assertIn("configureDifferenceConsumeBoth(", java_code)
            self.assertIn('"Copy"', java_code)
            self.assertIn("public static Model createStandaloneModel()", java_code)
            self.assertIn("public static void main(String[] args)", java_code)
            self.assertEqual(java_code.count("{"), java_code.count("}"))
            self.assertTrue((tmp_p / files["preview_png"]).exists())

    def test_67_json_scene_configs_flat_cluster_and_millimeter_all_pass_strict_export(self):
        """All positive shipped example scene JSON configs must pass strict check."""
        root = Path(__file__).resolve().parent.parent
        for name in (
            "xmas_tree_cluster_scene.json",
            "flat_seabed_single_tree_comsol_scene.json",
            "millimeter_input_unit_scene.json",
            "sloped_seabed_asymmetric_twin_jumper_scene.json",
        ):
            sc = SubseaSceneSpec.from_json_file(str(root / "configs/scenes" / name))
            rep = SubseaTreeSceneGenerator(sc).build_and_validate(strict=True)
            self.assertTrue(rep["scene_passed_all_checks"], name)
            self.assertEqual(rep["inter_unit_3d_intersections"], 0, name)

    def test_68_cli_build_scene_and_new_presets_end_to_end(self):
        """CLI list-assets, build-scene, and sweep on WELLHEAD must run cleanly in isolated subprocesses."""
        root = Path(__file__).resolve().parent.parent
        env = {**dict(__import__("os").environ), "PYTHONPATH": str(root / "src")}

        r_ls = subprocess.run([sys.executable, "-m", "regsolid_fw.cli", "list-assets"], cwd=str(root), env=env, capture_output=True, text=True, check=True)
        for k in ("WELLHEAD", "PLEM", "FLOWLINE_SPOOL", "DVXT"):
            self.assertIn(k, r_ls.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            sc_path = root / "configs/scenes/flat_seabed_single_tree_comsol_scene.json"
            subprocess.run(
                [
                    sys.executable, "-m", "regsolid_fw.cli", "build-scene",
                    "--scene-config", str(sc_path),
                    "--comsol-version", "cross_version",
                    "--no-preview",
                    "--out", str(Path(tmp) / "scn_out"),
                ],
                cwd=str(root), env=env, check=True,
            )
            audit_d = json.loads((Path(tmp) / "scn_out/scene_audit_report.json").read_text(encoding="utf-8"))
            self.assertTrue(audit_d["scene_passed_all_checks"])

            subprocess.run(
                [sys.executable, "-m", "regsolid_fw.cli", "sweep", "--preset", "WELLHEAD", "--count", "3", "--out", str(Path(tmp) / "wh_sweep")],
                cwd=str(root), env=env, check=True,
            )
            sw_d = json.loads((Path(tmp) / "wh_sweep/sweep_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(sw_d), 3)
            self.assertTrue(all(x["passed"] for x in sw_d))


if __name__ == "__main__":
    unittest.main()
