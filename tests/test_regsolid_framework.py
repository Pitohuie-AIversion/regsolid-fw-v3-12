"""
Automated Unit & Regression Test Suite for `regsolid_fw` v3.12.0 (Core 55 Regression Tests).
Preserves all original v3.11 tests 01–55 with documented Principle-8 assertion upgrades on:
  - test_01: version updated to "3.12.0" and expanded to check all 9 registered archetypes.
  - test_17, test_36, test_41: upgraded from pre-trim rounded `== 0.0` (which masked <= 1e-5 m and
    skipped post-trim LOD-3 interior chords) to unrounded post-trim vertex+edge+barycenter
    seabed conformality (`<= 0.001` m = 1.0 mm) + porous sub-seabed burial (`<= 0.001` m).

Run via:
    PYTHONPATH=src python3 -m unittest discover -s tests -v
"""
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from regsolid_fw import (
    __version__,
    AssetControlSpec,
    WingSlotSpec,
    create_asset,
    list_registered_assets,
    validate_compiled_ir,
    generate_halton_specs,
)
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


class TestRegSolidFramework(unittest.TestCase):
    def test_01_registry_contains_all_six_archetypes_and_version(self):
        """Principle-8 upgrade: verify v3.12.0 and all 9 registered subsea archetypes (superset of original 6)."""
        self.assertEqual(__version__, "3.12.0")
        reg = list_registered_assets()
        for expected in (
            "DVXT",
            "HXT",
            "WELLHEAD",
            "MANIFOLD",
            "UTA",
            "PLEM",
            "SPOOL_JUMPER",
            "FLOWLINE_SPOOL",
            "SEABED_CABLE_CORRIDOR",
        ):
            self.assertIn(expected, reg)

    def test_02_guardrail_rejects_sub_threshold_sliver_and_undersized_seabed_patch(self):
        bad_spec = VerticalXmasTreeAsset.default_spec()
        bad_spec.frame.beam_width = 0.015
        with self.assertRaises(ValueError):
            bad_spec.validate()

        bad_overlap = VerticalXmasTreeAsset.default_spec()
        bad_overlap.policy.union_overlap_m = 0.0001
        with self.assertRaises(ValueError):
            bad_overlap.validate()

        bad_patch = HorizontalXmasTreeAsset.default_spec()
        bad_patch.policy.seabed_patch_size_m = 2.0  # Smaller than 2.65 + 0.24 m mudmat!
        with self.assertRaises(ValueError):
            bad_patch.validate()

    def test_03_all_six_presets_compile_strict_2manifold_across_all_lods(self):
        specs = [
            VerticalXmasTreeAsset.default_spec(),
            HorizontalXmasTreeAsset.default_spec(),
            SubseaManifoldAsset.default_spec(),
            TerminationAssemblyAsset.default_spec(),
            RigidSpoolJumperAsset.default_spec(),
            SeabedCableCorridorAsset.default_spec(),
        ]
        for sp in specs:
            asset = create_asset(sp)
            faces_by_lod = {}
            for lod in ("lod1", "lod2", "lod3"):
                v, f, ir = asset.compile_manifold_mesh(lod_override=lod)
                rep = validate_compiled_ir(v, f, ir)
                self.assertTrue(rep["passed_all_gates"], f"{sp.asset_kind} {lod} failed validation: {rep}")
                self.assertEqual(rep["topology"]["open_edges"], 0)
                self.assertEqual(rep["topology"]["non_manifold_edges"], 0)
                self.assertEqual(rep["topology"]["self_intersections"], 0)
                faces_by_lod[lod] = rep["topology"]["faces"]
            self.assertGreater(faces_by_lod["lod1"], faces_by_lod["lod2"], sp.asset_kind)
            self.assertGreater(faces_by_lod["lod2"], faces_by_lod["lod3"], sp.asset_kind)

    def test_04_control_parameters_monotonically_drive_geometry(self):
        sp_narrow = VerticalXmasTreeAsset.default_spec()
        sp_narrow.wings[0].reach_m = 0.85
        sp_narrow.wings[1].reach_m = 0.85
        v1, _, ir1 = create_asset(sp_narrow).compile_manifold_mesh()

        sp_wide = VerticalXmasTreeAsset.default_spec()
        sp_wide.wings[0].reach_m = 1.48
        sp_wide.wings[1].reach_m = 1.48
        v2, _, _ = create_asset(sp_wide).compile_manifold_mesh()

        self.assertGreater(float(v2[:, 0].max() - v2[:, 0].min()) - float(v1[:, 0].max() - v1[:, 0].min()), 1.0)
        self.assertAlmostEqual(ir1.anchors["riser_top"][2], 3.487, places=3)

    def test_05_halton_parameter_sweep_supports_all_six_registered_presets(self):
        for preset in ("DVXT", "HXT", "MANIFOLD", "UTA", "SPOOL_JUMPER", "SEABED_CABLE_CORRIDOR"):
            cohort = generate_halton_specs(preset=preset, count=4, seed=99)
            self.assertEqual(len(cohort), 4)
            for sp in cohort:
                v, f, ir = create_asset(sp).compile_manifold_mesh()
                rep = validate_compiled_ir(v, f, ir)
                self.assertTrue(rep["passed_all_gates"], f"Halton {preset} {sp.asset_id} failed: {rep}")

    def test_06_backends_emit_valid_stl_step_and_comsol_java(self):
        sp = VerticalXmasTreeAsset.default_spec()
        v, f, ir = create_asset(sp).compile_manifold_mesh()
        with tempfile.TemporaryDirectory() as tmp:
            bundle = export_stl_bundle(tmp, v, f, ir)
            self.assertTrue(Path(bundle["stl_path"]).exists())
            step_py = emit_build123d_script(ir)
            compile(step_py, "<step_script>", "exec")
            java_src = emit_comsol_java_method(ir)
            self.assertIn('set("intbnd", false)', java_src)
            self.assertIn('"WorkPlane"', java_src)

    def test_07_datum_z_vertical_shift_rigidity_across_all_six_presets(self):
        all_classes = (
            VerticalXmasTreeAsset,
            HorizontalXmasTreeAsset,
            SubseaManifoldAsset,
            TerminationAssemblyAsset,
            RigidSpoolJumperAsset,
            SeabedCableCorridorAsset,
        )
        for cls in all_classes:
            sp0 = cls.default_spec()
            sp_shift = cls.default_spec()
            sp_shift.envelope.datum_z = 1.65
            for lod in ("lod1", "lod2", "lod3"):
                v0, _, _ = create_asset(sp0).compile_manifold_mesh(lod_override=lod)
                vs, _, _ = create_asset(sp_shift).compile_manifold_mesh(lod_override=lod)
                self.assertAlmostEqual(float(vs[:, 2].min() - v0[:, 2].min()), 1.65, places=4, msg=f"{cls.ASSET_KIND} {lod}")
                self.assertAlmostEqual(float(vs[:, 2].max() - v0[:, 2].max()), 1.65, places=4, msg=f"{cls.ASSET_KIND} {lod}")

    def test_08_compile_ir_lod3_auto_calibrates_and_invalidates_cache_on_mutation(self):
        """Regression: mutating spec in-place on an existing asset must invalidate cached C2."""
        sp = VerticalXmasTreeAsset.default_spec()
        sp.core.core_blockage_ratio = 0.20
        asset = create_asset(sp)
        ir_low = asset.compile_ir(lod_override="lod3")
        c2_low = list(ir_low.forchheimer_c2_inv_m)

        # Mutate spec IN PLACE on the same asset instance!
        asset.spec.core.core_blockage_ratio = 0.66
        ir_high = asset.compile_ir(lod_override="lod3")
        c2_high = list(ir_high.forchheimer_c2_inv_m)

        self.assertGreater(c2_high[0], c2_low[0])

    def test_09_comsol_java_auto_propagates_ir_datum_z_without_manual_arg(self):
        """Regression: emit_comsol_java_method(ir) must read ir.datum_z automatically."""
        sp = VerticalXmasTreeAsset.default_spec()
        sp.envelope.datum_z = 0.78
        _, _, ir1 = create_asset(sp).compile_manifold_mesh(lod_override="lod1")
        j1 = emit_comsol_java_method(ir1)
        self.assertIn('set("quickz", 0.78)', j1)
        self.assertIn('new double[]{x0, y0, 0.78}', j1)

    def test_10_ascii_stl_bom_and_shifted_vendor_origin_import(self):
        from regsolid_fw.importer import read_stl, import_dirty_mesh_to_spec
        sp = VerticalXmasTreeAsset.default_spec()
        v, f, _ = create_asset(sp).compile_manifold_mesh(lod_override="lod2")
        v_off = v + [125.0, -42.0, -4.5]
        lines = ["\ufeffsolid vendor_ascii_tree"]
        for tri in v_off[f]:
            lines.append("  facet normal 0 0 1\n    outer loop")
            for pt in tri:
                lines.append(f"      vertex {pt[0]:.5f} {pt[1]:.5f} {pt[2]:.5f}")
            lines.append("    endloop\n  endfacet")
        lines.append("endsolid vendor_ascii_tree")
        with tempfile.TemporaryDirectory() as tmp:
            asc_p = Path(tmp) / "vendor_ascii.stl"
            asc_p.write_text("\n".join(lines), encoding="utf-8")
            vr, fr = read_stl(str(asc_p))
            self.assertEqual(len(fr), len(f))
            imp = import_dirty_mesh_to_spec(vr, fr)
            self.assertAlmostEqual(imp["origin_offset_xyz_m"][2], -4.5, places=2)
            self.assertEqual(imp["detected_wing_count"], 2)
            self.assertGreater(imp["x_iou"], 0.85)

    def test_11_single_wing_dirty_stl_import_does_not_hallucinate_second_wing(self):
        """Regression: importing single-wing asymmetric DVXT must detect 1 wing, not 2."""
        from regsolid_fw.importer import import_dirty_mesh_to_spec
        cfg_p = Path(__file__).resolve().parent.parent / "configs/dvxt_single_wing_asymmetric.json"
        sp_1w = AssetControlSpec.from_json_file(str(cfg_p))
        v1w, f1w, _ = create_asset(sp_1w).compile_manifold_mesh()
        imp = import_dirty_mesh_to_spec(v1w, f1w)
        self.assertEqual(imp["detected_wing_count"], 1)
        self.assertEqual(len(imp["spec"].wings), 1)
        self.assertGreater(imp["y_iou"], 0.93)

    def test_12_step_build123d_rotates_oblique_wing_boxes(self):
        """Regression: emit_build123d_script must apply Rotation(0, 0, yaw_deg) on oblique primitives."""
        sp = VerticalXmasTreeAsset.default_spec("OBLIQUE_STEP")
        sp.wings = [WingSlotSpec("w120", azimuth_deg=120.0, anchor_z=1.10, reach_m=1.16)]
        _, _, ir = create_asset(sp).compile_manifold_mesh()
        step_src = emit_build123d_script(ir)
        compile(step_src, "<oblique_step>", "exec")
        body = step_src.split("def build_brep")[1]
        self.assertIn("Rotation(0, 0, yaw_deg)", body)

    def test_13_spool_jumper_lod3_preserves_open_seabed_corridor_under_bridge(self):
        """Regression: SPOOL_JUMPER LOD-3 must remain an overhead U-arch (z_min > 0.8 m), not a ground dam."""
        sp = RigidSpoolJumperAsset.default_spec()
        v3, f3, ir3 = create_asset(sp).compile_manifold_mesh(lod_override="lod3")
        rep3 = validate_compiled_ir(v3, f3, ir3)
        self.assertTrue(rep3["passed_all_gates"])
        self.assertGreater(float(v3[:, 2].min()), 0.85)
        mid_pts = v3[abs(v3[:, 0]) < 2.0]
        if len(mid_pts) > 0:
            self.assertGreater(float(mid_pts[:, 2].min()), 3.0)

    def test_14_seabed_cable_corridor_lod3_retains_cutout_and_embedment(self):
        """Regression: SEABED_CABLE_CORRIDOR LOD-3 must emit its rectangular seabed cutout and root embedment."""
        sp = SeabedCableCorridorAsset.default_spec()
        sp.envelope.datum_z = 0.30
        sp.envelope.embed_depth_m = 0.25
        v3, _, ir3 = create_asset(sp).compile_manifold_mesh(lod_override="lod3")
        self.assertEqual(len(ir3.seabed_cutouts), 1)
        self.assertAlmostEqual(float(v3[:, 2].min()), 0.05, places=4)

    def test_15_oblique_and_single_wing_dvxt_lod3_follow_wing_azimuths(self):
        """Regression: LOD-3 porous wing lobes must match actual wing azimuths rather than hardcoded +-X."""
        sp_1w = VerticalXmasTreeAsset.default_spec()
        sp_1w.wings = [WingSlotSpec("only_left", azimuth_deg=180.0, anchor_z=1.10, reach_m=1.25)]
        v_1w, _, _ = create_asset(sp_1w).compile_manifold_mesh(lod_override="lod3")
        self.assertLess(float(v_1w[:, 0].min()), -1.35)
        self.assertAlmostEqual(float(v_1w[:, 0].max()), 0.5 * sp_1w.envelope.span_x, places=2)

    def test_16_mudmat_top_anchor_invariant_under_embed_depth(self):
        """Regression: mudmat_top anchor Z must equal datum_z + thickness_z regardless of embed_depth_m."""
        sp = HorizontalXmasTreeAsset.default_spec()
        sp.envelope.datum_z = 0.50
        sp.envelope.embed_depth_m = 0.40
        _, _, ir = create_asset(sp).compile_manifold_mesh()
        self.assertAlmostEqual(ir.anchors["mudmat_top"][2], 0.50 + sp.mudmat.thickness_z, places=4)

    def test_17_whole_field_seabed_valid_and_comsol_geom_run_precedes_volume_force(self):
        """
        Regression (Principle-8 stricter upgrade): 18-unit field must have seabed_domain_valid=True,
        unrounded post-trim vertex+edge+barycenter conformality gap <= 1.0 mm, illegal porous burial <= 1.0 mm,
        and run geom.run() BEFORE VolumeForce.
        """
        from regsolid_fw.field import compile_and_audit_field
        frep = compile_and_audit_field()
        self.assertTrue(frep["seabed_domain_valid"])
        self.assertEqual(frep["seated_units_with_cutout"], 14)
        self.assertLessEqual(frep["max_terrain_under_skirt_gap_m"], 0.001)
        self.assertLessEqual(frep["max_illegal_porous_burial_m"], 0.001)
        self.assertGreater(frep["min_jumper_seabed_clearance_m"], 2.0)
        java_code = frep["whole_field_comsol_java"]
        idx_run = java_code.index("geom.run();")
        idx_vf = java_code.index(".applyLod3VolumeForce(")
        self.assertLess(idx_run, idx_vf, "geom.run() must execute before applyLod3VolumeForce in COMSOL 6.4!")

    def test_18_custom_booster_skid_example_plugin_datum_z_invariance(self):
        """Regression: examples/extend_custom_booster_skid.py must preserve rigid datum_z shift."""
        ex_path = Path(__file__).resolve().parent.parent / "examples/extend_custom_booster_skid.py"
        spec_mod = importlib.util.spec_from_file_location("ext_booster", str(ex_path))
        mod = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(mod)
        sp0 = mod.SubseaBoosterSkidAsset.default_spec()
        sp1 = mod.SubseaBoosterSkidAsset.default_spec()
        sp1.envelope.datum_z = 1.25
        v0, _, _ = create_asset(sp0).compile_manifold_mesh()
        v1, f1, ir1 = create_asset(sp1).compile_manifold_mesh()
        rep1 = validate_compiled_ir(v1, f1, ir1)
        self.assertTrue(rep1["passed_all_gates"])
        self.assertAlmostEqual(float(v1[:, 2].min() - v0[:, 2].min()), 1.25, places=4)
        self.assertAlmostEqual(float(v1[:, 2].max() - v0[:, 2].max()), 1.25, places=4)

        import numpy as np
        from regsolid_fw import count_self_intersections
        v_bad = np.array([
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.6, 0.6, -1.0],
            [0.6, 0.6,  1.0],
        ], dtype=np.float64)
        f_bad = np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int32)
        self.assertEqual(count_self_intersections(v_bad, f_bad), 1)

    def test_19_strict_single_shell_across_all_presets_configs_and_lods(self):
        """Regression: EVERY preset and JSON config across LOD-1/2/3 must compile to shell_count == 1 (zero floating islands)."""
        for cls in (
            VerticalXmasTreeAsset,
            HorizontalXmasTreeAsset,
            SubseaWellheadAsset,
            SubseaManifoldAsset,
            TerminationAssemblyAsset,
            PipelineEndManifoldAsset,
            RigidSpoolJumperAsset,
            SeabedFlowlineSpoolAsset,
            SeabedCableCorridorAsset,
        ):
            ast = create_asset(cls.default_spec())
            for lod in ("lod1", "lod2", "lod3"):
                v, f, ir = ast.compile_manifold_mesh(lod_override=lod)
                rep = validate_compiled_ir(v, f, ir)
                self.assertEqual(rep["topology"]["shell_count"], 1, f"{cls.ASSET_KIND} {lod} has floating islands!")
                self.assertTrue(rep["passed_all_gates"])

        cfg_dir = Path(__file__).resolve().parent.parent / "configs"
        for cfg in sorted(cfg_dir.glob("*.json")):
            ast = create_asset(AssetControlSpec.from_json_file(str(cfg)))
            for lod in ("lod1", "lod2", "lod3"):
                v, f, ir = ast.compile_manifold_mesh(lod_override=lod)
                rep = validate_compiled_ir(v, f, ir)
                self.assertEqual(rep["topology"]["shell_count"], 1, f"{cfg.name} {lod} has floating islands!")

    def test_20_forchheimer_c2_invariant_under_datum_z_and_underground_embed_depth(self):
        """Regression: underground seabed root burial (embed_depth_m) must NOT dilute above-seabed Forchheimer C2."""
        sp0 = VerticalXmasTreeAsset.default_spec()
        c2_flat = create_asset(sp0).calibrate_lod3_forchheimer()["c2_inv_m"]

        sp_buried = VerticalXmasTreeAsset.default_spec()
        sp_buried.envelope.datum_z = 2.45
        sp_buried.envelope.embed_depth_m = 0.95
        c2_buried = create_asset(sp_buried).calibrate_lod3_forchheimer()["c2_inv_m"]

        self.assertEqual(c2_flat, c2_buried)

    def test_21_hxt_seabed_cutout_consistency_and_nested_cutout_pruning(self):
        """Regression: HXT must prune nested wellhead circle inside mudmat and keep equal cutout area across LOD-1/2/3."""
        ast = create_asset(HorizontalXmasTreeAsset.default_spec())
        areas = []
        for lod in ("lod1", "lod2", "lod3"):
            v, f, ir = ast.compile_manifold_mesh(lod_override=lod)
            self.assertEqual(len(ir.seabed_cutouts), 1, f"HXT {lod} should have 1 deduplicated outer mudmat cutout")
            self.assertEqual(ir.seabed_cutouts[0].shape, "rect")
            rep = validate_compiled_ir(v, f, ir)
            areas.append(rep["seabed_z0"]["cutout_area_m2"])
        self.assertAlmostEqual(areas[0], areas[1], places=4)
        self.assertAlmostEqual(areas[1], areas[2], places=4)
        self.assertGreater(areas[0], 7.0)

    def test_22_whole_field_comsol_java_builds_bathymetry_subtracts_solids_and_retains_lod3(self):
        """Regression: BuildWholeFieldCOMSOL.java must emit ParametricSurface bathymetry, Difference for LOD-1/2, and VolumeForce for LOD-3."""
        from regsolid_fw.field import compile_and_audit_field
        frep = compile_and_audit_field()
        jcode = frep["whole_field_comsol_java"]
        self.assertIn('"bathymetry_seabed", "ParametricSurface"', jcode)
        self.assertIn('"fluid_minus_solids", "Difference"', jcode)
        self.assertIn("cuttersAndObstacles.add(tag_0);", jcode)
        self.assertIn("cuttersAndObstacles.add(tag_1);", jcode)
        self.assertNotIn("cuttersAndObstacles.add(tag_3);", jcode)
        self.assertLess(jcode.index('"fluid_minus_solids"'), jcode.index("geom.run();"))
        self.assertLess(jcode.index("geom.run();"), jcode.index("Unit_03_DVXT_A4.applyLod3VolumeForce"))

    def test_23_overlapping_frustum_frustum_boolean_union_is_strict_2manifold(self):
        """Regression: overlapping non-coaxial cones/frustums in ZSlabExactCSG must compile with 0 bad edges & 0 self-intersections."""
        from regsolid_fw.kernel_csg import ZSlabExactCSG, count_self_intersections
        from regsolid_fw.kernel_manifold import audit_manifold
        csg = ZSlabExactCSG()
        csg.add_lathe_profile(0.0, 0.0, [(0.0, 0.50), (1.0, 0.25)], segments=24)
        csg.add_lathe_profile(0.30, 0.0, [(0.0, 0.50), (1.0, 0.25)], segments=24)
        v, f = csg.build_manifold()
        topo = audit_manifold(v, f)
        self.assertTrue(topo["is_2manifold"], f"Overlapping frustums failed 2-manifold: {topo}")
        self.assertEqual(topo["shell_count"], 1)
        self.assertEqual(topo["open_edges"], 0)
        self.assertEqual(topo["non_manifold_edges"], 0)
        self.assertEqual(count_self_intersections(v, f), 0)

    def test_24_forchheimer_c2_no_packed_bed_singularity_on_solid_cable_berm(self):
        """Regression: solid SEABED_CABLE_CORRIDOR embankment must NOT blow up to 30-70 1/m via 1/eps^2 singularity."""
        for cls in (
            VerticalXmasTreeAsset,
            HorizontalXmasTreeAsset,
            SubseaManifoldAsset,
            TerminationAssemblyAsset,
            RigidSpoolJumperAsset,
            SeabedCableCorridorAsset,
        ):
            cal = create_asset(cls.default_spec()).calibrate_lod3_forchheimer()
            for c2_axis in cal["c2_inv_m"]:
                self.assertGreater(c2_axis, 0.10, cls.ASSET_KIND)
                self.assertLess(c2_axis, 8.00, f"{cls.ASSET_KIND} C2 blew up: {cal}")

    def test_25_multi_archetype_dirty_stl_auto_import_and_inverted_normals(self):
        """Regression: import_dirty_mesh_to_spec(asset_kind='auto') must classify & fit DVXT, HXT, MANIFOLD, UTA and inside-out STLs."""
        from regsolid_fw.importer import import_dirty_mesh_to_spec
        for cls in (VerticalXmasTreeAsset, HorizontalXmasTreeAsset, SubseaManifoldAsset):
            v, f, _ = create_asset(cls.default_spec()).compile_manifold_mesh(lod_override="lod1")
            f_in = f[:, [0, 2, 1]].copy() if cls is HorizontalXmasTreeAsset else f
            imp = import_dirty_mesh_to_spec(v + [15.0, -9.0, 2.0], f_in, asset_kind="auto")
            self.assertEqual(imp["detected_asset_kind"], cls.ASSET_KIND)
            self.assertGreater(imp["x_iou"], 0.88, f"{cls.ASSET_KIND} X-IoU too low: {imp}")
            self.assertGreater(imp["y_iou"], 0.88, f"{cls.ASSET_KIND} Y-IoU too low: {imp}")

    def test_26_whole_field_comsol_java_deletes_subsoil_trims_lod3_and_omits_floating_workplanes(self):
        """Regression: BuildWholeFieldCOMSOL.java must suppress flat WorkPlanes, delete underground subsoil, and trim seated LOD-3 roots."""
        from regsolid_fw.field import compile_and_audit_field
        frep = compile_and_audit_field()
        jcode = frep["whole_field_comsol_java"]
        calls = [line for line in jcode.splitlines() if ".buildGeometry(geom," in line]
        self.assertEqual(len(calls), frep["unit_count"])
        self.assertTrue(all(line.endswith(", false);") for line in calls))
        self.assertIn('"del_subsoil_upper", "DeleteEntities"', jcode)
        self.assertLess(jcode.index('geom.run("del_subsoil_upper");'), jcode.index("soil.removeAll(previous);"))
        self.assertLess(jcode.index("if (soil.size() != 1)"), jcode.index("String subsoilTag = soil.get(0);"))
        self.assertIn("cuttersAndObstacles.add(subsoilTag);", jcode)
        self.assertIn('geom.feature("u03_porous_trim").selection("input2").set(new String[]{subsoilTag});', jcode)
        self.assertIn('"u03_porous_trim", "Difference"', jcode)
        self.assertIn('geom.feature("u03_porous_trim").set("selresultshow", "dom");', jcode)
        self.assertIn('"u03_porous_trim", 180.0);', jcode)

    def test_27_comsol_java_uses_exact_64_api_property_names_and_domain_init(self):
        """Regression: COMSOL 6.4 PartitionObjects, DeleteEntities, and Difference must use exact API property names."""
        from regsolid_fw.field import compile_and_audit_field
        jcode = compile_and_audit_field()["whole_field_comsol_java"]
        self.assertIn('geom.feature("subsoil_part").set("keepinput", false);', jcode)
        self.assertIn('geom.feature("subsoil_part").set("keeptool", false);', jcode)
        self.assertNotIn('geom.feature("subsoil_part").set("keep",', jcode)
        self.assertIn('geom.feature("del_subsoil_upper").selection("input").init(3);', jcode)
        self.assertIn('.set("keepadd", false);', jcode)
        self.assertIn('.set("keepsubtracted", true);', jcode)
        self.assertNotIn('u03_porous_trim").set("keepinput"', jcode)

    def test_28_schema_guardrails_reject_negative_radii_bad_lod_and_json_key_typos(self):
        """Regression: invalid wing reach, payload size, lod string, negative radii, and JSON typos must raise ValueError."""
        for bad_dict in (
            {"asset_kind": "DVXT", "wings": [{"reach_m": -1.5}]},
            {"asset_kind": "DVXT", "wings": [{"payload_size_m": -0.2}]},
            {"asset_kind": "DVXT", "policy": {"lod": "lod99"}},
            {"asset_kind": "HXT", "mudmat": {"enable_mudmat": True, "thickness_z": -0.5}},
            {"asset_kind": "DVXT", "core": {"enable_axial_column": True, "wellhead_radius": -0.3}},
            {"asset_kind": "DVXT", "envelop_typo": {"span_x": 2.0}},
        ):
            with self.assertRaises(ValueError, msg=f"Failed to reject {bad_dict}"):
                AssetControlSpec.from_dict(bad_dict)

    def test_29_disabled_frame_omits_ghost_upper_cage_in_lod3(self):
        """Regression: when frame.enable_frame is False, LOD-3 must not emit a wide span_x * span_y upper cage box."""
        sp = VerticalXmasTreeAsset.default_spec("NO_FRAME_TREE")
        sp.frame.enable_frame = False
        sp.core.core_step_tiers = 0
        sp.wings = []
        v3, f3, ir3 = create_asset(sp).compile_manifold_mesh(lod_override="lod3")
        rep3 = validate_compiled_ir(v3, f3, ir3)
        self.assertTrue(rep3["passed_all_gates"])
        up_pts = v3[v3[:, 2] > 2.0]
        self.assertLess(float(up_pts[:, 0].max() - up_pts[:, 0].min()), 0.80)

    def test_30_cli_build_field_exports_world_stls_and_supports_custom_field_json(self):
        """Regression: regsolid build-field must accept custom JSON field layouts + ROI flags and write world STL files."""
        from regsolid_fw.field import default_18unit_production_field, save_field_layout_json
        from regsolid_fw.importer import read_stl
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            cfg_f = Path(tmp) / "custom_4unit_field.json"
            out_d = Path(tmp) / "field_out"
            mini_units = default_18unit_production_field()[:4]
            save_field_layout_json(str(cfg_f), mini_units)
            subprocess.run(
                [
                    sys.executable, "-m", "regsolid_fw.cli", "build-field",
                    "--field-config", str(cfg_f),
                    "--roi-x", "-18.0", "--roi-y", "14.0", "--flow-deg", "45.0",
                    "--out", str(out_d),
                ],
                cwd=str(root),
                env={**dict(__import__("os").environ), "PYTHONPATH": str(root / "src")},
                check=True,
            )
            self.assertTrue((out_d / "whole_field_solids_lod12.stl").exists())
            self.assertTrue((out_d / "whole_field_porous_lod3.stl").exists())
            self.assertTrue((out_d / "bathymetry_seabed_terrain.stl").exists())
            self.assertTrue((out_d / "BuildWholeFieldCOMSOL.java").exists())
            self.assertIn("public class BuildWholeFieldCOMSOL {",
                          (out_d / "BuildWholeFieldCOMSOL.java").read_text(encoding="utf-8"))
            vs, fs = read_stl(str(out_d / "whole_field_solids_lod12.stl"))
            self.assertGreater(len(fs), 1000)

    def test_31_comsol_bathymetry_surface_strictly_wider_than_subsoil_and_ocean_blocks(self):
        """Regression: bathymetry_seabed ParametricSurface must exceed subsoil_raw XY bounds so PartitionObjects cuts completely."""
        import re
        from regsolid_fw.field import compile_and_audit_field
        jcode = compile_and_audit_field()["whole_field_comsol_java"]
        pmin1 = float(re.search(r'set\("parmin1", ([-+0-9.]+)\)', jcode).group(1))
        pmax1 = float(re.search(r'set\("parmax1", ([-+0-9.]+)\)', jcode).group(1))
        pmin2 = float(re.search(r'set\("parmin2", ([-+0-9.]+)\)', jcode).group(1))
        pmax2 = float(re.search(r'set\("parmax2", ([-+0-9.]+)\)', jcode).group(1))
        sub_sz = re.search(r'"subsoil_raw"\)\.set\("size", new double\[\]\{([0-9.]+), ([0-9.]+),', jcode)
        sub_sx, sub_sy = float(sub_sz.group(1)), float(sub_sz.group(2))
        self.assertGreater(pmax1 - pmin1, sub_sx + 1.0)
        self.assertGreater(pmax2 - pmin2, sub_sy + 1.0)

    def test_32_all_four_field_jumpers_connect_closely_to_wellheads_and_manifolds(self):
        """Regression: JMP-N1/N2 and JMP-S1/S2 must align with tree wing porches & manifold tie-in hubs (endpoint gap <= 1.5 m)."""
        from regsolid_fw.field import compile_and_audit_field
        frep = compile_and_audit_field()
        self.assertLessEqual(frep["max_jumper_endpoint_gap_m"], 1.5, f"Jumper disconnected in mud: {frep['max_jumper_endpoint_gap_m']} m")

    def test_33_exported_bathymetry_seabed_terrain_stl_is_watertight_closed_2manifold(self):
        """Regression: bathymetry_seabed_terrain.stl must be a closed 2-manifold solid slab (0 open edges), and porous LOD-3 trimmed."""
        from regsolid_fw.field import compile_and_audit_field, export_field_stl_bundle
        from regsolid_fw.importer import read_stl
        from regsolid_fw.kernel_manifold import audit_manifold
        from regsolid_fw.terrain import BathymetryField
        frep = compile_and_audit_field()
        bf = BathymetryField()
        with tempfile.TemporaryDirectory() as tmp:
            paths = export_field_stl_bundle(tmp, frep, terrain=bf)
            vb, fb = read_stl(paths["bathymetry_stl"])
            topo_b = audit_manifold(vb, fb)
            self.assertTrue(topo_b["is_2manifold"], f"Bathymetry STL not watertight 2-manifold: {topo_b}")
            self.assertEqual(topo_b["open_edges"], 0)
            self.assertEqual(topo_b["shell_count"], 1)

            vp, _ = read_stl(paths["porous_stl"])
            # Compare to the STL's discretized top surface at the audited extent.
            z_bed_p = bf.discretized_elevation_array(vp[:, :2], tuple(frep["domain_box_xy_m"]))
            max_burial = max(zb - zv for zb, zv in zip(z_bed_p, vp[:, 2]))
            self.assertLessEqual(max_burial, 1e-3)

    def test_34_sub_group_json_field_typo_raises_value_error_and_whole_field_step_compiles(self):
        """Regression: misspelled sub-dict JSON keys must raise ValueError, and build_whole_field_step.py must have valid syntax."""
        from regsolid_fw.field import compile_and_audit_field
        with self.assertRaises(ValueError):
            AssetControlSpec.from_dict({"asset_kind": "DVXT", "envelope": {"span_z_typo": 3.0}})
        frep = compile_and_audit_field()
        compile(frep["whole_field_step_py"], "<whole_field_step>", "exec")
        self.assertIn("whole_field_solids_lod12.step", frep["whole_field_step_py"])

    def test_35_zero_inter_unit_3d_mesh_intersections_across_entire_18unit_field(self):
        """Regression: combined whole-field solids STL and porous LOD-3 STL must have 0 pairwise 3D intersections."""
        from regsolid_fw import count_self_intersections
        from regsolid_fw.field import compile_and_audit_field, export_field_stl_bundle
        from regsolid_fw.importer import read_stl
        frep = compile_and_audit_field()
        self.assertEqual(frep["inter_unit_3d_intersections"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            paths = export_field_stl_bundle(tmp, frep)
            for key in ("solids_stl", "porous_stl", "bathymetry_stl"):
                v, f = read_stl(paths[key])
                self.assertEqual(count_self_intersections(v, f), 0, f"{key} has 3D intersections!")

    def test_36_steep_custom_bathymetry_preserves_strict_2manifold_on_porous_stl(self):
        """
        Regression (Principle-8 stricter upgrade): steep custom BathymetryField must keep post-trim
        vertex+edge+barycenter conformality gap <= 1.0 mm, leave <= 1.0 mm burial, and never fold porous_stl triangles.
        """
        from regsolid_fw import count_self_intersections
        from regsolid_fw.terrain import BathymetryField
        from regsolid_fw.field import (
            compile_and_audit_field, default_18unit_production_field, export_field_stl_bundle,
        )
        from regsolid_fw.importer import read_stl
        from regsolid_fw.kernel_manifold import audit_manifold
        bf_steep = BathymetryField(slope_x=0.02, slope_y=-0.015, ridge_amp_m=1.6)
        frep = compile_and_audit_field(terrain=bf_steep)
        self.assertLessEqual(frep["max_terrain_under_skirt_gap_m"], 0.001)
        self.assertLessEqual(frep["max_illegal_porous_burial_m"], 0.001)
        self.assertEqual(frep["inter_unit_3d_intersections"], 0)
        # The legacy field has fixed jumper elevations. A positive bridge
        # clearance must not hide a buried end on this taller ridge.
        jmp = next(d for d in frep["jumper_clearance_details"] if d["jumper_id"] == "JMP-N2")
        self.assertGreater(jmp["min_seabed_clearance_m"], 0.0)
        self.assertLess(jmp["min_full_mesh_seabed_clearance_m"], 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "min_full_mesh_seabed_clearance_m"):
                export_field_stl_bundle(tmp, frep)
            self.assertFalse(list(Path(tmp).glob("*.stl")))
            self.assertTrue((Path(tmp) / "_diagnostics_failed/field_export_blocked.json").is_file())

        # Lift only the four free-standing jumpers in the positive fixture.
        # All seated equipment, terrain, and numerical limits stay unchanged.
        units = default_18unit_production_field()
        for unit in units:
            if unit.is_jumper:
                unit.spec.envelope.datum_z += 2.0
        frep = compile_and_audit_field(units=units, terrain=bf_steep)
        self.assertLessEqual(frep["max_terrain_under_skirt_gap_m"], 0.001)
        self.assertLessEqual(frep["max_illegal_porous_burial_m"], 0.001)
        self.assertEqual(frep["inter_unit_3d_intersections"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            paths = export_field_stl_bundle(tmp, frep)
            vp, fp = read_stl(paths["porous_stl"])
            topo_p = audit_manifold(vp, fp)
            self.assertTrue(topo_p["is_2manifold"], f"Steep porous_stl folded: {topo_p}")
            self.assertEqual(topo_p["degenerate_faces"], 0)
            self.assertEqual(topo_p["oriented_conflicts"], 0)
            self.assertEqual(count_self_intersections(vp, fp), 0)
            z_bed_p = bf_steep.discretized_elevation_array(vp[:, :2], tuple(frep["domain_box_xy_m"]))
            self.assertLessEqual(max(zb - zv for zb, zv in zip(z_bed_p, vp[:, 2])), 1e-3)

    def test_37_whole_field_step_separates_solid_obstacles_from_porous_lod3_zones(self):
        """Regression: build_whole_field_step.py must export separate solids_lod12.step and porous_lod3.step compounds."""
        from regsolid_fw.field import compile_and_audit_field
        step_src = compile_and_audit_field()["whole_field_step_py"]
        compile(step_src, "<whole_field_step_v37>", "exec")
        self.assertIn("whole_field_solids_lod12.step", step_src)
        self.assertIn("whole_field_porous_lod3.step", step_src)
        self.assertNotIn("whole_field_assembly.step", step_src)

    def test_38_comsol_rotate_explicitly_disables_keep_duplicate(self):
        """Regression: COMSOL 6.4 Rotate feature must explicitly set keep=false so unrotated ghost copies never remain."""
        sp = VerticalXmasTreeAsset.default_spec()
        _, _, ir = create_asset(sp).compile_manifold_mesh()
        j_src = emit_comsol_java_method(ir)
        self.assertIn('geom.feature(rotTag).set("keep", false);', j_src)

    def test_39_comsol_java_datum_z_override_shifts_primitives_and_sets_cartesian_axistype(self):
        """Regression: emit_comsol_java_method(ir, datum_z=3.5) must shift all primitives by +3.5 m and set axistype=cartesian."""
        import re
        sp = VerticalXmasTreeAsset.default_spec()
        _, _, ir0 = create_asset(sp).compile_manifold_mesh(lod_override="lod1")
        j_src = emit_comsol_java_method(ir0, datum_z=3.5)
        pos_zs = [
            float(m.group(1))
            for m in re.finditer(r'set\("pos", new double\[\]\{x0 \+ \([^)]+\), y0 \+ \([^)]+\), ([-+0-9.]+)\}\)', j_src)
        ]
        self.assertGreater(len(pos_zs), 5)
        self.assertGreaterEqual(min(pos_zs), 3.49)
        self.assertIn('.set("axistype", "cartesian");', j_src)

    def test_40_whole_field_comsol_difference_uses_keepadd_and_keepsubtracted_never_keep(self):
        """Regression: fluid_minus_solids 3D Difference in BuildWholeFieldCOMSOL.java must use keepadd/keepsubtracted, not keep."""
        from regsolid_fw.field import compile_and_audit_field
        j_wf = compile_and_audit_field()["whole_field_comsol_java"]
        self.assertIn('geom.feature("fluid_minus_solids").set("keepadd", false);', j_wf)
        self.assertIn('geom.feature("fluid_minus_solids").set("keepsubtracted", false);', j_wf)
        self.assertNotIn('geom.feature("fluid_minus_solids").set("keep",', j_wf)

    def test_41_extended_mudmat_on_steep_slope_has_zero_actual_vertex_under_skirt_gap(self):
        """
        Regression (Principle-8 stricter upgrade): wide mudmat margins on steep terrain must seat with
        <= 1.0 mm post-audit under-skirt gap across vertices, edge midpoints, and triangle barycenters.
        """
        from regsolid_fw.terrain import BathymetryField
        from regsolid_fw.field import PlacedFieldUnit, compile_and_audit_field
        sp_m = HorizontalXmasTreeAsset.default_spec("HXT_WIDE_MUDMAT")
        sp_m.mudmat.margin_x = 1.80
        sp_m.mudmat.margin_y = 1.50
        sp_m.policy.seabed_patch_size_m = 10.0
        bf_steep = BathymetryField(slope_x=0.12, slope_y=-0.10, ridge_amp_m=1.8)
        frep = compile_and_audit_field(units=[PlacedFieldUnit("HXT-M1", sp_m, 0.0, 0.0, 35.0)], terrain=bf_steep)
        self.assertLessEqual(frep["max_terrain_under_skirt_gap_m"], 0.001)
        vw = frep["world_meshes"][0][2]
        min_bed_at_verts = min(bf_steep.elevation(float(x), float(y)) for x, y in vw[:, :2])
        self.assertLessEqual(float(vw[:, 2].min()), min_bed_at_verts + 1e-6)

    def test_42_winged_low_profile_hxt_lod3_and_no_core_elevated_frame_single_shell(self):
        """Regression: winged HXT must preserve wing lobes in LOD-3, and elevated no-core frames must compile to shell_count == 1."""
        sp_h = HorizontalXmasTreeAsset.default_spec("HXT_WINGED")
        sp_h.wings = [WingSlotSpec("w_hxt", azimuth_deg=0.0, anchor_z=0.85, reach_m=1.75, arm_topology="direct_pad", payload_kind="choke_cylinder", payload_size_m=0.38, payload_height_m=0.95)]
        ast_h = create_asset(sp_h)
        v3, f3, ir3 = ast_h.compile_manifold_mesh(lod_override="lod3")
        rep3 = validate_compiled_ir(v3, f3, ir3)
        self.assertTrue(rep3["passed_all_gates"])
        self.assertGreater(float(v3[:, 0].max() - v3[:, 0].min()), 3.25)

        sp_nc = VerticalXmasTreeAsset.default_spec("ELEVATED_NO_CORE")
        sp_nc.core.enable_axial_column = False
        ast_nc = create_asset(sp_nc)
        for lod in ("lod1", "lod2", "lod3"):
            vn, fn, irn = ast_nc.compile_manifold_mesh(lod_override=lod)
            repn = validate_compiled_ir(vn, fn, irn)
            self.assertTrue(repn["passed_all_gates"], f"ELEVATED_NO_CORE failed at {lod}: {repn['topology']}")
            self.assertEqual(repn["topology"]["shell_count"], 1)

    def test_43_schema_validates_side_shields_cantilever_shifts_jumper_params_and_null_json(self):
        """Regression: invalid side_shields keys/ratios, extreme cantilever shifts, and bad jumper heights must raise ValueError; null JSON keys coalesce."""
        from regsolid_fw import CantileverPanelSpec
        for bad in (
            {"asset_kind": "DVXT", "frame": {"side_shields": {"front_bad": 0.5}}},
            {"asset_kind": "DVXT", "frame": {"side_shields": {"+x": 1.6}}},
            {"asset_kind": "DVXT", "frame": {"cantilever_panels": [{"face": "-x", "shift_vertical": 0.90}]}},
            {"asset_kind": "DVXT", "frame": {"cantilever_panels": [{"face": "-x", "shift_along_face": 0.85}]}},
            {"asset_kind": "SPOOL_JUMPER", "custom_params": {"bridge_elevation_z_m": 1.20, "hub_anchor_z_m": 1.15}},
        ):
            with self.assertRaises(ValueError, msg=f"Failed to reject {bad}"):
                AssetControlSpec.from_dict(bad)
        sp_ok = VerticalXmasTreeAsset.default_spec("CP_EDGE_OK")
        sp_ok.frame.cantilever_panels = [CantileverPanelSpec(face="-x", outward_offset_m=0.14, width_ratio=0.18, height_ratio=0.22, shift_along_face=0.42, shift_vertical=0.38)]
        vo, fo, iro = create_asset(sp_ok).compile_manifold_mesh()
        self.assertEqual(validate_compiled_ir(vo, fo, iro)["topology"]["shell_count"], 1)
        sp_null = AssetControlSpec.from_dict({"asset_kind": "DVXT", "wings": None, "custom_params": None})
        self.assertEqual(len(sp_null.wings), 0)

    def test_44_importer_handles_millimeter_cad_units_and_90deg_rotated_vendor_stl(self):
        """Regression: import_dirty_mesh_to_spec must auto-scale mm STLs without MemoryError and detect 90-deg rotated vendor meshes."""
        import numpy as np
        from regsolid_fw.importer import import_dirty_mesh_to_spec
        v_m, f_m, _ = create_asset(TerminationAssemblyAsset.default_spec()).compile_manifold_mesh(lod_override="lod1")
        v_mm_rot = np.empty_like(v_m)
        v_mm_rot[:, 0] = (-v_m[:, 1] + 12.0) * 1000.0
        v_mm_rot[:, 1] = (v_m[:, 0] - 8.0) * 1000.0
        v_mm_rot[:, 2] = (v_m[:, 2] + 3.5) * 1000.0
        imp = import_dirty_mesh_to_spec(v_mm_rot, f_m, asset_kind="auto")
        self.assertEqual(imp["detected_input_unit"], "mm")
        self.assertEqual(imp["detected_vendor_yaw_deg"], 90.0)
        self.assertEqual(imp["detected_asset_kind"], "UTA")
        self.assertGreater(imp["x_iou"], 0.90)
        self.assertGreater(imp["y_iou"], 0.90)

    def test_45_zslab_csg_heals_1d_horizontal_pinch_edges_and_0d_corner_pinches(self):
        """Regression: boxes kissing along a 1D Z-plane edge or 0D Z-corner must heal to strict 2-manifold (0 bad edges, 0 pinch vertices)."""
        from regsolid_fw.kernel_csg import ZSlabExactCSG, count_self_intersections
        from regsolid_fw.kernel_manifold import audit_manifold
        csg_edge = ZSlabExactCSG()
        csg_edge.add_box(0.5, 0.5, 0.5, 1.0, 1.0, 1.0)
        csg_edge.add_box(1.5, 0.5, 1.5, 1.0, 1.0, 1.0)
        ve, fe = csg_edge.build_manifold()
        te = audit_manifold(ve, fe)
        self.assertTrue(te["is_2manifold"], f"1D Z-edge kiss failed 2-manifold: {te}")
        self.assertEqual(te["pinch_vertices"], 0)
        self.assertEqual(count_self_intersections(ve, fe), 0)

        csg_pt = ZSlabExactCSG()
        csg_pt.add_box(0.5, 0.5, 0.5, 1.0, 1.0, 1.0)
        csg_pt.add_box(1.5, 1.5, 1.5, 1.0, 1.0, 1.0)
        vp, fp = csg_pt.build_manifold()
        tp = audit_manifold(vp, fp)
        self.assertTrue(tp["is_2manifold"], f"0D Z-corner kiss failed 2-manifold: {tp}")
        self.assertEqual(tp["pinch_vertices"], 0)

    def test_46_zslab_csg_subdivides_tall_cone_overlapping_extrude_box_order_independently(self):
        """Regression: an extrude box overlapping the lower skirt of a tall frustum must stay connected (shell_count == 1)."""
        from regsolid_fw.kernel_csg import ZSlabExactCSG, count_self_intersections
        from regsolid_fw.kernel_manifold import audit_manifold
        csg = ZSlabExactCSG()
        csg.add_lathe_profile(0.0, 0.0, [(0.0, 0.65), (1.20, 0.18)], segments=24)
        csg.add_box(0.58, 0.0, 0.25, 0.24, 0.24, 0.50)
        v, f = csg.build_manifold()
        topo = audit_manifold(v, f)
        self.assertTrue(topo["is_2manifold"])
        self.assertEqual(topo["shell_count"], 1)
        self.assertEqual(count_self_intersections(v, f), 0)

    def test_47_audit_manifold_rejects_0d_bowtie_pinch_vertex_and_inverted_subshell(self):
        """Regression: audit_manifold must catch 0D bowtie pinch vertices and inside-out subshells in multi-shell meshes."""
        import numpy as np
        from regsolid_fw.kernel_csg import ZSlabExactCSG
        from regsolid_fw.kernel_manifold import _weld_and_orient_mesh, audit_manifold, concat_disjoint_components
        ca = ZSlabExactCSG(); ca.add_box(0.0, 0.0, 0.0, 1.0, 1.0, 1.0); va, fa = ca.build_manifold()
        cb = ZSlabExactCSG(); cb.add_box(1.0, 1.0, 1.0, 1.0, 1.0, 1.0); vb, fb = cb.build_manifold()
        vw, fw = _weld_and_orient_mesh(np.vstack([va, vb]), np.vstack([fa, fb + len(va)]))
        t_pinch = audit_manifold(vw, fw)
        self.assertFalse(t_pinch["is_2manifold"])
        self.assertGreater(t_pinch["pinch_vertices"], 0)
        self.assertEqual(t_pinch["shell_count"], 2)

        vc, fc = concat_disjoint_components([(va * 3.0, fa), (vb + 5.0, fb[:, [0, 2, 1]])])
        t_inv = audit_manifold(vc, fc)
        self.assertFalse(t_inv["is_2manifold"])
        self.assertEqual(t_inv["inverted_shells"], 1)

    def test_48_importer_recovers_all_four_quadrant_rotations_0_90_180_270_deg(self):
        """Regression: import_dirty_mesh_to_spec must detect 0, 90, 180, and 270 deg vendor CAD orientations with high IoU."""
        import numpy as np
        from regsolid_fw.importer import import_dirty_mesh_to_spec
        v_u, f_u, _ = create_asset(TerminationAssemblyAsset.default_spec()).compile_manifold_mesh(lod_override="lod1")
        for yaw in (0.0, 90.0, 180.0, 270.0):
            rad = np.radians(yaw)
            vr = v_u.copy()
            vr[:, 0] = v_u[:, 0] * np.cos(rad) - v_u[:, 1] * np.sin(rad)
            vr[:, 1] = v_u[:, 0] * np.sin(rad) + v_u[:, 1] * np.cos(rad)
            imp = import_dirty_mesh_to_spec(vr, f_u, asset_kind="auto")
            self.assertEqual(imp["detected_asset_kind"], "UTA")
            self.assertEqual(imp["detected_vendor_yaw_deg"], yaw)
            self.assertGreater(imp["y_iou"], 0.94, f"UTA yaw={yaw} failed Y-IoU: {imp}")

    def test_49_comsol_dynamic_ztop_headspace_and_cli_custom_terrain_flags(self):
        """Regression: steep high terrain must expand COMSOL buildAll zTop dynamically, and CLI build-field must accept --slope-x/--ridge-amp."""
        import re
        from regsolid_fw.terrain import BathymetryField
        from regsolid_fw.field import compile_and_audit_field, default_18unit_production_field, save_field_layout_json
        bf_high = BathymetryField(slope_x=0.22, slope_y=-0.14, ridge_amp_m=2.4)
        frep = compile_and_audit_field(terrain=bf_high)
        max_z = max(float(vw[:, 2].max()) for (_id, _l, vw, _fw) in frep["world_meshes"])
        m_ztop = re.search(r"buildFluidDomainAndPhysics\(model, compTag, geomTag, spfTag, ([0-9.]+)\);", frep["whole_field_comsol_java"])
        self.assertIsNotNone(m_ztop)
        self.assertGreaterEqual(float(m_ztop.group(1)), max_z + 5.0)

        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            cfg_f = Path(tmp) / "field_with_terrain.json"
            out_d = Path(tmp) / "out_cli_steep"
            save_field_layout_json(
                str(cfg_f), default_18unit_production_field()[:3],
                terrain=BathymetryField(slope_x=0.03, slope_y=-0.02, ridge_amp_m=1.1,
                                        wave_amp_m=0.13, datum_offset_z_m=0.35),
            )
            subprocess.run(
                [
                    sys.executable, "-m", "regsolid_fw.cli", "build-field",
                    "--field-config", str(cfg_f), "--ridge-amp", "1.4", "--out", str(out_d),
                ],
                cwd=str(root),
                env={**dict(__import__("os").environ), "PYTHONPATH": str(root / "src")},
                check=True,
            )
            j_cli = (out_d / "BuildWholeFieldCOMSOL.java").read_text(encoding="utf-8")
            self.assertIn("1.4*exp(", j_cli)
            self.assertIn("0.03*s1", j_cli)
            self.assertIn("(-0.02)*s2", j_cli)
            self.assertIn("0.13*sin(", j_cli)
            self.assertIn(" + (0.35)", j_cli)

    def test_50_cfd_benchmark_is_invariant_to_nonzero_datum_z(self):
        """Regression: _voxelize_on_fixed_domain and CFD benchmark must be bit-for-bit invariant under datum_z shifts."""
        from regsolid_fw.cfd_harness import _voxelize_on_fixed_domain
        sp0 = VerticalXmasTreeAsset.default_spec("DVXT_Z0")
        sp2 = VerticalXmasTreeAsset.default_spec("DVXT_Z2")
        sp2.envelope.datum_z = 2.75
        v0, f0, _ = create_asset(sp0).compile_manifold_mesh(lod_override="lod1")
        v2, f2, _ = create_asset(sp2).compile_manifold_mesh(lod_override="lod1")
        m0 = _voxelize_on_fixed_domain(v0, f0, (-2.16, -2.64, float(v0[:, 2].min())), (76, 44, 40), 0.12)
        m2 = _voxelize_on_fixed_domain(v2, f2, (-2.16, -2.64, float(v2[:, 2].min())), (76, 44, 40), 0.12)
        self.assertTrue((m0 == m2).all())

    def test_51_count_self_intersections_detects_coplanar_aligned_overlaps_and_nested_solids(self):
        """Regression: 50%-overlapping same-height cubes and 100%-nested cubes must be flagged (> 0), while flush contact stays 0."""
        from regsolid_fw.kernel_csg import ZSlabExactCSG, count_self_intersections
        from regsolid_fw.kernel_manifold import concat_disjoint_components
        ca = ZSlabExactCSG(); ca.add_box(0.5, 0.5, 0.5, 1.0, 1.0, 1.0); va, fa = ca.build_manifold()
        cb = ZSlabExactCSG(); cb.add_box(1.0, 0.5, 0.5, 1.0, 1.0, 1.0); vb, fb = cb.build_manifold()
        cc = ZSlabExactCSG(); cc.add_box(0.5, 0.5, 0.5, 0.4, 0.4, 0.4); vc, fc = cc.build_manifold()
        cd = ZSlabExactCSG(); cd.add_box(1.5, 0.5, 0.5, 1.0, 1.0, 1.0); vd, fd = cd.build_manifold()

        self.assertGreater(count_self_intersections(*concat_disjoint_components([(va, fa), (vb, fb)])), 0)
        self.assertGreater(count_self_intersections(*concat_disjoint_components([(va, fa), (vc, fc)])), 0)
        self.assertEqual(count_self_intersections(*concat_disjoint_components([(va, fa), (vd, fd)])), 0)

    def test_52_mudmat_and_cable_berm_sit_flush_at_z0_with_zero_3mm_sub_datum_lip_or_cutout_sliver(self):
        """Regression: at datum_z=0, embed_depth_m=0, all seated presets across LOD-1/2/3 must have exact z_min == 0.00000 m and match cutout XY."""
        for cls in (
            VerticalXmasTreeAsset,
            HorizontalXmasTreeAsset,
            SubseaManifoldAsset,
            TerminationAssemblyAsset,
            SeabedCableCorridorAsset,
        ):
            for lod in ("lod1", "lod2", "lod3"):
                v, _, ir = create_asset(cls.default_spec()).compile_manifold_mesh(lod_override=lod)
                self.assertAlmostEqual(float(v[:, 2].min()), 0.0, places=5, msg=f"{cls.ASSET_KIND} {lod} protruded below z=0!")
                if cls in (HorizontalXmasTreeAsset, SubseaManifoldAsset, TerminationAssemblyAsset, SeabedCableCorridorAsset):
                    c = ir.seabed_cutouts[0]
                    base_v = v[v[:, 2] <= 1e-4]
                    self.assertAlmostEqual(float(base_v[:, 0].max() - base_v[:, 0].min()), c.params["sx"], places=4)
                    self.assertAlmostEqual(float(base_v[:, 1].max() - base_v[:, 1].min()), c.params["sy"], places=4)

    def test_53_importer_auto_classifies_and_fits_all_six_archetypes_including_jumper_and_cable_berm(self):
        """Regression: import_dirty_mesh_to_spec(asset_kind='auto') must classify and fit SPOOL_JUMPER and SEABED_CABLE_CORRIDOR."""
        from regsolid_fw.importer import import_dirty_mesh_to_spec
        for cls in (RigidSpoolJumperAsset, SeabedCableCorridorAsset):
            v, f, _ = create_asset(cls.default_spec()).compile_manifold_mesh(lod_override="lod1")
            imp = import_dirty_mesh_to_spec(v + [4.0, -3.0, 0.0], f, asset_kind="auto")
            self.assertEqual(imp["detected_asset_kind"], cls.ASSET_KIND)
            self.assertGreater(imp["x_iou"], 0.90, f"{cls.ASSET_KIND} X-IoU low: {imp}")
            self.assertGreater(imp["y_iou"], 0.90, f"{cls.ASSET_KIND} Y-IoU low: {imp}")

    def test_54_single_wing_choke_dvxt_recovers_all_four_quadrant_rotations_0_90_180_270(self):
        """Regression: single-wing choke DVXT rotated 0/90/180/270 deg must recover exact yaw and choke_cylinder payload."""
        import numpy as np
        from regsolid_fw.importer import import_dirty_mesh_to_spec
        root = Path(__file__).resolve().parent.parent
        sp_1w = AssetControlSpec.from_json_file(str(root / "configs/dvxt_single_wing_asymmetric.json"))
        v1, f1, _ = create_asset(sp_1w).compile_manifold_mesh(lod_override="lod1")
        for yaw in (0.0, 90.0, 180.0, 270.0):
            rad = np.radians(yaw)
            vr = v1.copy()
            vr[:, 0] = v1[:, 0] * np.cos(rad) - v1[:, 1] * np.sin(rad)
            vr[:, 1] = v1[:, 0] * np.sin(rad) + v1[:, 1] * np.cos(rad)
            imp = import_dirty_mesh_to_spec(vr, f1, asset_kind="auto")
            self.assertEqual(imp["detected_vendor_yaw_deg"], yaw)
            self.assertEqual(len(imp["spec"].wings), 1)
            self.assertEqual(imp["spec"].wings[0].payload_kind, "choke_cylinder")
            self.assertGreater(imp["y_iou"], 0.92)

    def test_55_special_character_asset_id_sanitizes_cleanly_across_stl_step_and_java_backends(self):
        """Regression: asset_id with spaces, slashes, quotes, or leading digits must emit valid Python STEP, Java, and STL filenames."""
        sp = VerticalXmasTreeAsset.default_spec("1st/Well 'A'#02")
        v, f, ir = create_asset(sp).compile_manifold_mesh(lod_override="lod1")
        step_py = emit_build123d_script(ir)
        compile(step_py, "<sanitized_step>", "exec")
        j_src = emit_comsol_java_method(ir)
        self.assertIn("public class Build_1st_Well__A__02_LOD1", j_src)
        with tempfile.TemporaryDirectory() as tmp:
            res = export_stl_bundle(tmp, v, f, ir)
            self.assertTrue(Path(res["stl_path"]).exists())
            self.assertEqual(Path(res["stl_path"]).parent, Path(tmp))


if __name__ == "__main__":
    unittest.main()
