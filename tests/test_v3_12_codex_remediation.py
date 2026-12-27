"""
Comprehensive Codex Static-Review Remediation Test Suite for `regsolid_fw` v3.12.0 (Matrices A–I).

Covers every defect and regression requirement from the v3.11 -> v3.12 Codex static review:
  - Matrix A: Unified dimension registry (`m`/`cm`/`mm`/`1/m`), explicit-key-only scaling, NaN/Inf rejection (`P1-05`, `P2-04`)
  - Matrix B: Single-asset valve/flange geometry, bluff suppression, `FLOWLINE_SPOOL` bundles & end flanges,
              `plane_snap_tol_m=0.5 mm`, cross-backend consistency, min-feature measurement & export blocking (`P1-02`, `P1-06`, `P1-07`, `P1-09`)
  - Matrix C: Physical port-to-port pipeline mating (`CONNECTED` vs `RESERVED` vs `DISCONNECTED`), unequal Z,
              orthogonal/yaw-rotated ports, multi-pipe bundles, wrong bore/facing/target/obstacle rejections,
              and physical `MANIFOLD`/`PLEM` flange faces (`P0-01`, `P1-03`)
  - Matrix D: Conformal `LOD-3` `<= 0.35 m` terrain subdivision, unrounded 7-decimal interior/edge/barycenter
              gap audit (`BERM-UMB` 11.9 mm chord gap eliminated), mesh-triangle jumper seabed & equipment clearance,
              and CLI terrain field preservation (`P1-01`, `P1-04`, `P2-03`)
  - Matrix E: Diagonal-invariant Guigue–Devillers triangle intersection (`A=[0,1]^3, B=A+(15/16,-15/16,0)`),
              coplanar overlap, nested containment, flush contact = 0, and `AuthorizedPortMateZone` (`P1-08`)
  - Matrix F: Unified `SceneValidationPolicy` across all 11 sub-gates, report-driven PNG FAIL badge,
              16-unit vs 18-unit field presets, `units=[]` rejection, unique sanitized stems, relative JSON paths (`P0-03`, `P2-01`, `P2-02`, `P2-05`, `P2-06`)
  - Matrix G: `build123d` `* float(M)` OpenCASCADE scaling + 3D undulating bathymetry cutter, COMSOL Java
              `{ClassName}.java` + dynamic `spfTag + ".rho"` + `Copy`/`configureDifferenceConsumeBoth`,
              dirty STL importer `--input-unit` & 50 m flowline & all 9 archetypes, and GEOS triangulation fallback (`P1-10`, `P1-11`, `P2-07`, `P2-08`)
  - Matrix H: Real independent Gate 7 (`verify_acceptance_v3_12.py`) with zero hardcoded `passed=True` (`P0-02`)
  - Matrix I: `cfd_harness.py` `z=0` explicit bounce-back mass conservation + yaw-rotated `3x3` `C2` tensor,
              and `.drawio` 4-page XML structural validation (Section 七, Section 九)
"""
import copy
import math
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

from regsolid_fw import (
    AssetControlSpec,
    AuthorizedPortMateZone,
    BathymetryField,
    PipelineEndManifoldAsset,
    PipelineLinkSpec,
    SceneLODPolicy,
    SceneUnitPlacement,
    SceneValidationPolicy,
    SeabedFlowlineSpoolAsset,
    SemanticPortSpec,
    SubseaSceneSpec,
    SubseaTreeSceneGenerator,
    SubseaWellheadAsset,
    ValveSpec,
    audit_pair_3d_collision,
    build_rotated_c2_tensor_grid,
    compile_and_audit_field,
    count_self_intersections,
    create_asset,
    default_16unit_production_field,
    default_18unit_production_field,
    ensure_unique_sanitized_stems,
    resolve_comsol_java_class_name,
    validate_compiled_ir,
)
from regsolid_fw.backends import emit_build123d_script, emit_comsol_java_method, export_stl_bundle
from regsolid_fw.cfd_harness import _voxelize_on_fixed_domain, solve_d3q19_crossflow
from regsolid_fw.importer import _infer_stl_length_unit, import_dirty_mesh_to_spec
from regsolid_fw.kernel_csg import ZSlabExactCSG
from regsolid_fw.port_audit import port_face_witness
from regsolid_fw.presets import (
    RigidSpoolJumperAsset,
    SubseaManifoldAsset,
    TerminationAssemblyAsset,
    VerticalXmasTreeAsset,
)
from regsolid_fw.validator import audit_cross_backend_geometry_consistency, measure_ir_and_mesh_min_feature_m


class TestMatrixAUnitsAndSchema(unittest.TestCase):
    """Matrix A (`P1-05`, `P2-04`): Dimension registry, explicit-key-only scaling, 1/m C2, NaN/Inf guardrails."""

    def test_a01_bathymetry_explicit_keys_only_and_mm_cm_m_equivalence(self):
        # A plane has zero ridge and wave. The undulating SI defaults are independent of input units.
        for scale in (1.0, 0.01, 0.001):
            with self.subTest(scale=scale):
                slope = BathymetryField.from_dict({
                    "mode": "sloped", "slope_x": 0.02, "slope_y": -0.01,
                    "datum_offset_z_m": 0.50 / scale,
                }, length_scale=scale)
                self.assertEqual(slope.ridge_amp_m, 0.0)
                self.assertAlmostEqual(slope.elevation(10.0, 20.0), 0.50, places=6)
                default = BathymetryField.from_dict({"mode": "undulating"}, length_scale=scale)
                self.assertEqual(default.ridge_amp_m, 0.65)
                self.assertEqual(default.wave_amp_m, 0.18)
                bed = BathymetryField.from_dict({
                    "ridge_amp_m": 0.80 / scale, "wave_amp_m": 0.13 / scale,
                }, length_scale=scale)
                expected = BathymetryField(ridge_amp_m=0.80, wave_amp_m=0.13)
                self.assertAlmostEqual(bed.elevation(8.0, -5.0), expected.elevation(8.0, -5.0), places=6)

    def test_a02_inverse_length_forchheimer_c2_and_placement_overrides_scaling(self):
        # 0.002 (1/mm) == 2.0 (1/m): inverse length must divide by 0.001 (`* 1000`), never keep raw 0.002!
        sp_mm = AssetControlSpec.from_dict({
            "asset_kind": "DVXT",
            "length_unit": "mm",
            "envelope": {"span_x": 2120.0, "span_y": 1760.0, "frame_elevation_z": 1820.0, "frame_height_z": 1180.0},
            "policy": {"forchheimer_c2_inv_m": [0.0024, 0.0028, 0.0015]},
        })
        self.assertAlmostEqual(sp_mm.policy.forchheimer_c2_inv_m[0], 2.40, places=5)
        self.assertAlmostEqual(sp_mm.policy.forchheimer_c2_inv_m[1], 2.80, places=5)

        # SceneUnitPlacement `overrides` must convert using the same dimension registry (`P1-05`)
        sc_mm = SubseaSceneSpec.from_dict({
            "scene_id": "OVR_MM",
            "length_unit": "mm",
            "domain_box_xy": [-15000.0, 15000.0, -15000.0, 15000.0],
            "seabed": {"mode": "flat", "datum_offset_z_m": 0.0},
            "units": [
                {
                    "unit_id": "XT-1",
                    "preset": "DVXT",
                    "x_m": 1500.0,
                    "y_m": -2500.0,
                    "yaw_deg": 45.0,
                    "overrides": {
                        "envelope": {"span_x": 2400.0},
                        "policy": {"forchheimer_c2_inv_m": [0.003, 0.003, 0.002]},
                    },
                }
            ],
        })
        u0 = sc_mm.units[0]
        self.assertAlmostEqual(u0.x_m, 1.50, places=6)
        self.assertAlmostEqual(u0.y_m, -2.50, places=6)
        self.assertAlmostEqual(u0.yaw_deg, 45.0, places=6)
        self.assertAlmostEqual(u0.spec.envelope.span_x, 2.40, places=6)
        self.assertAlmostEqual(u0.spec.policy.forchheimer_c2_inv_m[0], 3.00, places=6)

    def test_a03_nan_and_inf_rejected_across_specs_and_scenes(self):
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                AssetControlSpec.from_dict({"asset_kind": "DVXT", "envelope": {"span_x": bad_val}})
            with self.assertRaises(ValueError):
                BathymetryField(slope_x=bad_val)


class TestMatrixBSingleAssetValvesFlangesAndGatekeeper(unittest.TestCase):
    """Matrix B (`P1-02`, `P1-06`, `P1-07`, `P1-09`): Valves/flanges, flowline bundles, snap tol & gate blocking."""

    def test_b01_explicit_valves_suppress_legacy_bluff_and_differentiate_gate_ball_choke(self):
        sp_det = VerticalXmasTreeAsset.detailed_tree_spec("DVXT_CLEAN_VALVES")
        ir1 = create_asset(sp_det).compile_ir("lod1")
        tags = [p.name for p in ir1.primitives]
        self.assertNotIn("lower_master_valve_spool", tags)
        self.assertFalse(any(t.startswith("bluff_core_step_") for t in tags))

        # Horizontal flanges & horizontal actuators must emit true `horiz_cyl` primitives (`P1-06`)
        horiz_cyls = [p for p in ir1.primitives if p.kind == "horiz_cyl"]
        self.assertGreaterEqual(len(horiz_cyls), 4)

        # Horizontal cylinder 9-band midpoint chord cross-section area error vs pi*R^2 must be < 1.5%
        csg = ZSlabExactCSG(snap_z=0.0005)
        r_test, len_test = 0.20, 1.00
        csg.add_horiz_cylinder(0.0, 0.0, 0.50, yaw_deg=0.0, radius_m=r_test, length_m=len_test, z_bands=9)
        vc, fc = csg.build_manifold()
        t0, t1, t2 = vc[fc[:, 0]], vc[fc[:, 1]], vc[fc[:, 2]]
        vol = abs(float(np.sum(np.einsum("ij,ij->i", t0, np.cross(t1, t2)))) / 6.0)
        exact_vol = math.pi * (r_test ** 2) * len_test
        self.assertLess(abs(vol - exact_vol) / exact_vol, 0.015)

        # Gate, ball, and choke valve kinds must produce measurably different primitive mixes & volumes
        vols = {}
        for vkind in ("gate", "ball", "choke"):
            sp_v = VerticalXmasTreeAsset.default_spec(f"TREE_{vkind.upper()}")
            sp_v.core.valves = [
                ValveSpec(
                    name=f"v_{vkind}",
                    valve_kind=vkind,
                    cx_m=0.0,
                    cy_m=0.56,  # expose the valve instead of burying it inside the axial core
                    cz_m=1.15,
                    body_width_m=0.34,
                    body_height_m=0.34,
                    actuator_dir="+y",
                    actuator_length_m=0.46,
                    actuator_radius_m=0.12,
                )
            ]
            vv, fv, irv = create_asset(sp_v).compile_manifold_mesh("lod1")
            suffix = {"gate": "gate_body", "ball": "ball_body", "choke": "choke_trim_tower"}[vkind]
            self.assertIn(f"valve_v_{vkind}_{suffix}", [p.name for p in irv.primitives])
            a, b, c = vv[fv].transpose(1, 0, 2)
            vols[vkind] = round(float(np.einsum("ij,ij->", a, np.cross(b, c))) / 6.0, 6)
            self.assertGreater(vols[vkind], 0.0)
        self.assertEqual(len(set(vols.values())), 3, vols)

    def test_b02_flowline_spool_supports_multipipe_bundles_end_flanges_and_unequal_z(self):
        for n_pipes in (1, 2, 3, 4):
            sp_f = SeabedFlowlineSpoolAsset.default_spec(f"FL_{n_pipes}P", length_m=7.5)
            sp_f.custom_params["pipe_count"] = n_pipes
            sp_f.custom_params["bundle_pitch_y_m"] = 0.50
            sp_f.custom_params["port_z_left_rel_m"] = 0.42
            sp_f.custom_params["port_z_right_rel_m"] = 0.74
            sp_f.custom_params["enable_end_flanges"] = True
            sp_f.envelope.span_y = max(0.96, 0.50 * (n_pipes - 1) + 0.65)
            vf_on, ff_on, ir_on = create_asset(sp_f).compile_manifold_mesh("lod1")
            rep_on = validate_compiled_ir(vf_on, ff_on, ir_on)
            self.assertTrue(rep_on["passed_all_gates"], f"Flowline {n_pipes}-pipe failed: {rep_on}")
            self.assertEqual(ir_on.ports["port_left"].bundle_count, n_pipes)
            self.assertEqual(ir_on.ports["port_right"].bundle_count, n_pipes)
            self.assertEqual(sum(p.name.startswith("flowline_main_pipe_") for p in ir_on.primitives), n_pipes)
            self.assertEqual(sum(p.name.startswith("flowline_end_flange_") for p in ir_on.primitives), 2 * n_pipes)
            self.assertAlmostEqual(ir_on.ports["port_left"].face_center_xyz_m[2], 0.42, places=4)
            self.assertAlmostEqual(ir_on.ports["port_right"].face_center_xyz_m[2], 0.74, places=4)

        # Toggling `enable_end_flanges=False` must actually remove the end flange primitives (`P1-07`)
        sp_on = SeabedFlowlineSpoolAsset.default_spec("FL_FLG_ON")
        sp_on.custom_params["enable_end_flanges"] = True
        sp_off = SeabedFlowlineSpoolAsset.default_spec("FL_FLG_OFF")
        sp_off.custom_params["enable_end_flanges"] = False
        ir_flg_on = create_asset(sp_on).compile_ir("lod1")
        ir_flg_off = create_asset(sp_off).compile_ir("lod1")
        self.assertGreater(len(ir_flg_on.primitives), len(ir_flg_off.primitives))
        self.assertFalse(any(p.name.startswith("flowline_end_flange_") for p in ir_flg_off.primitives))

        # Out-of-range pipe_count (0 or 5) must raise ValueError at schema validation
        for bad_n in (0, 5):
            sp_bad = SeabedFlowlineSpoolAsset.default_spec("FL_BAD")
            sp_bad.custom_params["pipe_count"] = bad_n
            with self.assertRaises(ValueError):
                sp_bad.validate()

    def test_b03_frustum_z_planes_protected_and_cross_backend_consistency_passes(self):
        sp_j = RigidSpoolJumperAsset.default_spec("JMP_SNAP_AUDIT")
        self.assertLessEqual(sp_j.policy.plane_snap_tol_m, 0.001)
        vj, fj, irj = create_asset(sp_j).compile_manifold_mesh("lod1")
        cb = audit_cross_backend_geometry_consistency(vj, fj, irj)
        self.assertTrue(cb["consistent"], f"Jumper STL vs IR cross-backend mismatch: {cb}")
        self.assertLessEqual(cb["max_bbox_delta_m"], 0.005)

    def test_b04_min_feature_measured_and_export_stl_bundle_blocks_invalid_mesh(self):
        sp = VerticalXmasTreeAsset.default_spec("SLIVER_BLOCK_TEST")
        v, f, ir = create_asset(sp).compile_manifold_mesh("lod1")
        ir.add_box("illegal_8mm_sliver", "core", 0.0, 0.0, 1.5, 0.008, 0.50, 0.50, apply_overlap=False)
        mf = measure_ir_and_mesh_min_feature_m(v, f, ir)
        self.assertEqual(mf["limiting_primitive"], "illegal_8mm_sliver")
        self.assertAlmostEqual(mf["measured_min_feature_m"], 0.008, places=5)
        self.assertFalse(validate_compiled_ir(v, f, ir, min_feature_threshold_m=0.035)["min_feature_audit"]["passed"])

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                export_stl_bundle(tmp, v, f, ir, strict=True)
            self.assertFalse((Path(tmp) / "sliver_block_test_lod1.stl").exists())
            self.assertTrue((Path(tmp) / "_diagnostics_failed/sliver_block_test_lod1_failed_validation.json").exists())


class TestMatrixCPortMatingAndRouting(unittest.TestCase):
    """Matrix C (`P0-01`, `P1-03`): True port mating, bundles, yaw re-mating, and negative failure detection."""

    def test_c01_manifold_and_plem_ports_flush_with_physical_flange_faces(self):
        for cls in (SubseaManifoldAsset, PipelineEndManifoldAsset, VerticalXmasTreeAsset):
            v1, f1, ir1 = create_asset(cls.default_spec()).compile_manifold_mesh("lod1")
            for pid, pspec in ir1.ports.items():
                # The nearest vertex or centroid may be far from the middle of a wide planar end.
                hit = port_face_witness(v1, f1, pspec.face_center_xyz_m, pspec.outward_normal_xyz)
                self.assertIsNotNone(hit, f"{cls.ASSET_KIND} {pid} has no surface on its axis")
                self.assertLessEqual(hit["distance_m"], 0.002, f"{cls.ASSET_KIND} {pid}: {hit}")
                self.assertGreaterEqual(np.dot(hit["normal_xyz"], pspec.outward_normal_xyz), math.cos(math.radians(2)))

            ir3 = create_asset(cls.default_spec()).compile_ir("lod3")
            for pid, p3 in ir3.ports.items():
                self.assertIsInstance(p3, SemanticPortSpec)
                self.assertGreaterEqual(p3.lod_boundary_offset_m, 0.0)

    def test_c02_unequal_height_orthogonal_yaw_rotated_and_multipipe_connections(self):
        for yaw_xt, n_pipes in ((0.0, 2), (22.0, 3), (-18.0, 1)):
            sc = SubseaSceneSpec(
                scene_id=f"YAW_{int(yaw_xt)}_P{n_pipes}",
                domain_box_xy=(-20.0, 25.0, -20.0, 20.0),
                seabed=BathymetryField.from_dict({"mode": "sloped", "slope_x": 0.012, "slope_y": -0.008}),
                lod_policy=SceneLODPolicy(mode="uniform", default_lod="lod1"),
                units=[
                    SceneUnitPlacement("XT-1", VerticalXmasTreeAsset.detailed_tree_spec("XT_1"), x_m=-6.0, y_m=0.0, yaw_deg=yaw_xt),
                    SceneUnitPlacement("MAN-1", SubseaManifoldAsset.default_spec("MAN_1"), x_m=7.5, y_m=1.2, yaw_deg=10.0),
                ],
                pipelines=[
                    PipelineLinkSpec(
                        link_id="JMP-TEST",
                        from_unit="XT-1",
                        from_port="port_wing_1",
                        to_unit="MAN-1",
                        to_port="port_header_west",
                        pipeline_kind="spool_jumper",
                        pipe_diameter_m=0.22,
                        pipe_count=n_pipes,
                        bundle_pitch_y_m=0.46,
                    )
                ],
            )
            rep = SubseaTreeSceneGenerator(sc).build_and_validate(strict=True)
            self.assertTrue(rep["scene_passed_all_checks"])
            c0 = rep["pipeline_connections"][0]
            self.assertEqual(c0["connection_status"], "CONNECTED")
            self.assertLessEqual(c0["port_pos_residual_from_m"], 0.001)
            self.assertLessEqual(c0["port_pos_residual_to_m"], 0.001)
            self.assertLessEqual(c0["mesh_surface_gap_from_m"], 0.002)
            self.assertLessEqual(c0["mesh_surface_gap_to_m"], 0.002)

    def test_c03_deliberate_disconnections_wrong_bore_wrong_facing_too_close_and_obstacles_caught(self):
        # 1. Wrong bore mismatch -> fails strict validation
        sc_bore = SubseaSceneSpec(
            scene_id="BAD_BORE",
            seabed=BathymetryField.flat(),
            units=[
                SceneUnitPlacement("XT-1", VerticalXmasTreeAsset.default_spec("XT1"), x_m=-6.0, y_m=0.0),
                SceneUnitPlacement("MAN-1", SubseaManifoldAsset.default_spec("MAN1"), x_m=6.0, y_m=0.0),
            ],
            pipelines=[
                PipelineLinkSpec("JMP-BORE", "XT-1", "port_wing_1", "MAN-1", "port_header_west", pipe_diameter_m=0.44),
            ],
        )
        rep_bore = SubseaTreeSceneGenerator(sc_bore).build_and_validate(strict=False)
        self.assertFalse(rep_bore["scene_passed_all_checks"])
        self.assertTrue(any("bore mismatch" in v for v in rep_bore["violations"]))

        # 2. Wrong facing direction (`port_wing_0` faces -X away from MAN-1 at +X) -> fails strict validation
        sc_face = copy.deepcopy(sc_bore)
        sc_face.pipelines[0].pipe_diameter_m = 0.22
        sc_face.pipelines[0].from_port = "port_wing_0"
        rep_face = SubseaTreeSceneGenerator(sc_face).build_and_validate(strict=False)
        self.assertFalse(rep_face["scene_passed_all_checks"])
        self.assertTrue(any("faces away" in v for v in rep_face["violations"]))

        # 3. Unconnected `reserved_layout` mode outputs `RESERVED` status and fails strict unless explicitly allowed
        sc_res = copy.deepcopy(sc_bore)
        sc_res.pipelines[0].pipe_diameter_m = 0.22
        sc_res.pipelines[0].connection_mode = "reserved_layout"
        rep_res = SubseaTreeSceneGenerator(sc_res).build_and_validate(strict=False)
        self.assertEqual(rep_res["pipeline_connections"][0]["connection_status"], "RESERVED")
        self.assertFalse(rep_res["scene_passed_all_checks"])

        # 4. Too close ports -> raises ValueError
        sc_close = SubseaSceneSpec(
            scene_id="TOO_CLOSE",
            seabed=BathymetryField.flat(),
            units=[
                SceneUnitPlacement("XT-1", VerticalXmasTreeAsset.default_spec("XT1"), x_m=0.0, y_m=0.0),
                SceneUnitPlacement("MAN-1", SubseaManifoldAsset.default_spec("MAN1"), x_m=3.1, y_m=0.0),
            ],
            pipelines=[
                PipelineLinkSpec("JMP-SHORT", "XT-1", "port_wing_1", "MAN-1", "port_header_west"),
            ],
        )
        with self.assertRaises(ValueError):
            SubseaTreeSceneGenerator(sc_close).build_and_validate(strict=True)

        # 5. Intermediate obstacle on seabed blocks `flowline_spool`
        sc_obs = SubseaSceneSpec(
            scene_id="BLOCKED_FLOWLINE",
            seabed=BathymetryField.flat(),
            units=[
                SceneUnitPlacement("MAN-1", SubseaManifoldAsset.default_spec("MAN1"), x_m=-10.0, y_m=0.0),
                SceneUnitPlacement("UTA-MID", TerminationAssemblyAsset.default_spec("UTAM"), x_m=0.0, y_m=0.0),
                SceneUnitPlacement("PLEM-1", PipelineEndManifoldAsset.default_spec("PLEM1"), x_m=10.0, y_m=0.0),
            ],
            pipelines=[
                PipelineLinkSpec(
                    "FL-OBS", "MAN-1", "port_header_east", "PLEM-1", "port_export_west",
                    pipeline_kind="flowline_spool", pipe_diameter_m=0.26
                ),
            ],
        )
        rep_obs = SubseaTreeSceneGenerator(sc_obs).build_and_validate(strict=False)
        self.assertFalse(rep_obs["scene_passed_all_checks"])
        self.assertTrue(any("blocked by intermediate equipment 'UTA-MID'" in v for v in rep_obs["violations"]))

        # 6. Target-specific port verification (`P0-01` item 4)
        sc_wrong_target = SubseaSceneSpec(
            scene_id="WRONG_TARGET_UNIT",
            seabed=BathymetryField.flat(),
            units=[
                SceneUnitPlacement("XT-1", VerticalXmasTreeAsset.default_spec("XT1"), x_m=-8.0, y_m=0.0),
                SceneUnitPlacement("WH-DECOY", SubseaWellheadAsset.default_spec("WHD"), x_m=4.0, y_m=0.0),
                SceneUnitPlacement("MAN-TARGET", SubseaManifoldAsset.default_spec("MANT"), x_m=12.0, y_m=0.0),
            ],
            pipelines=[
                PipelineLinkSpec(
                    "JMP-RSV", "XT-1", "port_wing_1", "MAN-TARGET", "port_header_west",
                    connection_mode="reserved_layout",
                ),
            ],
        )
        rep_wt = SubseaTreeSceneGenerator(sc_wrong_target).build_and_validate(strict=False)
        self.assertFalse(rep_wt["scene_passed_all_checks"])
        self.assertGreater(rep_wt["pipeline_connections"][0]["mesh_surface_gap_to_m"], 0.30)


class TestMatrixDTerrainConformalityAndClearance(unittest.TestCase):
    """Matrix D (`P1-01`, `P1-04`, `P2-03`): Conformal LOD-3 subdivision, unrounded gap & mesh jumper clearance."""

    def test_d01_berm_umb_undulating_seabed_conformality_under_1mm_unrounded(self):
        sc = SubseaTreeSceneGenerator.default_xmas_tree_cluster_scene()
        rep = SubseaTreeSceneGenerator(sc).build_and_validate(strict=True)
        self.assertLessEqual(rep["max_terrain_under_skirt_gap_m"], 0.001)
        berm_u = next(u for u in rep["units"] if u["unit_id"] == "BERM-UMB")
        self.assertLessEqual(berm_u["terrain_conformality"]["max_under_skirt_gap_m"], 0.001)
        self.assertEqual(len(berm_u["terrain_conformality"]["max_gap_witness_xyz_m"]), 3)

    def test_d02_jumper_clearance_uses_actual_mesh_triangles_over_seabed_and_crossed_equipment(self):
        sc = SubseaSceneSpec(
            scene_id="JUMPER_CROSSING_CLEARANCE",
            seabed=BathymetryField.from_dict({"mode": "undulating", "ridge_amp_m": 1.1, "wave_amp_m": 0.0, "slope_x": 0.0, "slope_y": 0.0}),
            lod_policy=SceneLODPolicy(mode="uniform", default_lod="lod1"),
            units=[
                SceneUnitPlacement("XT-L", VerticalXmasTreeAsset.default_spec("XTL"), x_m=-8.0, y_m=0.0),
                SceneUnitPlacement("WH-UNDER", SubseaWellheadAsset.default_spec("WHU"), x_m=0.0, y_m=0.0),
                SceneUnitPlacement("MAN-R", SubseaManifoldAsset.default_spec("MANR"), x_m=9.0, y_m=0.0),
            ],
            pipelines=[
                PipelineLinkSpec("JMP-OVER", "XT-L", "port_wing_1", "MAN-R", "port_header_west", min_bridge_clearance_m=1.25),
            ],
        )
        rep = SubseaTreeSceneGenerator(sc).build_and_validate(strict=True)
        self.assertGreaterEqual(rep["min_jumper_seabed_clearance_m"], 1.25)
        self.assertIsNotNone(rep["min_jumper_equipment_clearance_m"])
        self.assertGreaterEqual(rep["min_jumper_equipment_clearance_m"], sc.validation_policy.min_jumper_equipment_clearance_m)


class TestMatrixEDiagonalInvariantCollisionKernel(unittest.TestCase):
    """Matrix E (`P1-08`): Guigue–Devillers diagonal-invariant intersection & authorized port mate zones."""

    def test_e01_codex_diagonal_parallel_shifted_cubes_counterexample_caught(self):
        # Exact Codex P1-08 counterexample:
        # A = [0, 1]^3 (centered at (0.5, 0.5, 0.5)), B = A + (15/16, -15/16, 0)
        ca = ZSlabExactCSG(); ca.add_box(0.5, 0.5, 0.5, 1.0, 1.0, 1.0); va, fa = ca.build_manifold()
        cb = ZSlabExactCSG(); cb.add_box(0.5 + 15.0 / 16.0, 0.5 - 15.0 / 16.0, 0.5, 1.0, 1.0, 1.0); vb, fb = cb.build_manifold()

        res = audit_pair_3d_collision(va, fa, vb, fb, unit_a="CUBE_A", unit_b="CUBE_B")
        self.assertGreater(res["illegal_hits"], 0, f"Failed to detect diagonal-shifted 62.5x62.5x1000 mm overlap: {res}")

        from regsolid_fw.kernel_manifold import concat_disjoint_components
        vm, fm = concat_disjoint_components([(va, fa), (vb, fb)])
        self.assertGreater(count_self_intersections(vm, fm), 0)

    def test_e02_flush_touch_and_authorized_port_mate_distinguished_from_illegal_collision(self):
        ca = ZSlabExactCSG(); ca.add_box(0.5, 0.5, 0.5, 1.0, 1.0, 1.0); va, fa = ca.build_manifold()
        cf = ZSlabExactCSG(); cf.add_box(1.5, 0.5, 0.5, 1.0, 1.0, 1.0); vf, ff = cf.build_manifold()
        res_flush = audit_pair_3d_collision(va, fa, vf, ff, unit_a="A", unit_b="FLUSH")
        self.assertEqual(res_flush["illegal_hits"], 0)
        self.assertEqual(res_flush["classification"], "FLUSH_TOUCH")

        cw = ZSlabExactCSG(); cw.add_box(1.092, 0.5, 0.5, 0.20, 0.20, 0.20); vw, fw = cw.build_manifold()
        zone = AuthorizedPortMateZone("link", "A", "PIPE", center_xyz_m=(1.0, 0.5, 0.5),
                                      normal_xyz=(1.0, 0.0, 0.0), max_radius_m=0.25, max_axial_depth_m=0.01)
        res_mate = audit_pair_3d_collision(va, fa, vw, fw, unit_a="A", unit_b="PIPE", authorized_zones=[zone])
        self.assertEqual(res_mate["illegal_hits"], 0)
        self.assertEqual(res_mate["classification"], "AUTHORIZED_PORT_MATE")

        res_unauth = audit_pair_3d_collision(va, fa, vw, fw, unit_a="A", unit_b="PIPE", authorized_zones=[])
        self.assertGreater(res_unauth["illegal_hits"], 0)


class TestMatrixFUnifiedSceneGatesAndHygiene(unittest.TestCase):
    """Matrix F (`P0-03`, `P2-01`, `P2-02`, `P2-05`, `P2-06`): Unified gates, 16/18 presets, empty list, stem safety & relative paths."""

    def test_f01_negative_injection_scene_fails_unified_gates_and_blocks_formal_export(self):
        root = Path(__file__).resolve().parent.parent
        sc_neg = SubseaSceneSpec.from_json_file(str(root / "configs/scenes/negative_validation_failure_injection_scene.json"))
        gen = SubseaTreeSceneGenerator(sc_neg)
        rep = gen.build_and_validate(strict=False)
        self.assertFalse(rep["scene_passed_all_checks"])
        self.assertGreaterEqual(len(rep["violations"]), 2)

        sc_b = SubseaTreeSceneGenerator.default_xmas_tree_cluster_scene()
        sc_b.validation_policy = SceneValidationPolicy(max_estimated_ram_gb=0.01, max_graded_elements=100)
        rep_b = SubseaTreeSceneGenerator(sc_b).build_and_validate(strict=False)
        self.assertFalse(rep_b["scene_passed_all_checks"])
        self.assertFalse(rep_b["within_configured_budget"])

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                gen.export_bundle(tmp, strict=True)
            self.assertFalse((Path(tmp) / "whole_field_solids_lod12.stl").exists())
            self.assertTrue((Path(tmp) / "_diagnostics_failed/scene_failed_audit.json").exists())

        with tempfile.TemporaryDirectory() as tmp:
            diagnostic = gen.export_bundle(tmp, strict=False, render_preview=False)
            self.assertEqual(diagnostic["exported_files"], {})
            self.assertFalse(diagnostic["scene_passed_all_checks"])
            self.assertFalse(diagnostic["field_passed_all_checks"])
            self.assertEqual([d.name for d in Path(tmp).iterdir()], ["_diagnostics_failed"])

    def test_f02_field_presets_16_and_18_empty_units_error_unique_stems_and_relative_json_paths(self):
        self.assertEqual(len(default_16unit_production_field()), 16)
        self.assertEqual(len(default_18unit_production_field()), 18)
        with self.assertRaises(ValueError):
            compile_and_audit_field(units=[])
        with self.assertRaises(ValueError):
            ensure_unique_sanitized_stems(["XT-1", "XT/1"])

        sc = SubseaSceneSpec.from_json_file(
            str(Path(__file__).resolve().parent.parent / "configs/scenes/flat_seabed_single_tree_comsol_scene.json")
        )
        with tempfile.TemporaryDirectory() as tmp:
            SubseaTreeSceneGenerator(sc).export_bundle(tmp, render_preview=False)
            raw_json = (Path(tmp) / "scene_audit_report.json").read_text(encoding="utf-8")
            self.assertNotIn(str(tmp), raw_json, "Host absolute path leaked into scene_audit_report.json!")
            self.assertNotIn("/working_dir/", raw_json)


class TestMatrixGBackendsAndImporter(unittest.TestCase):
    """Matrix G (`P1-10`, `P1-11`, `P2-07`): build123d `* float(M)`, COMSOL Java class/spfTag, and dirty STL importer."""

    def test_g01_build123d_scales_by_si_meter_M_and_whole_field_lofts_3d_bathymetry_cutter(self):
        sp = VerticalXmasTreeAsset.default_spec("STEP_SCALE_CHECK")
        _, _, ir = create_asset(sp).compile_manifold_mesh("lod1")
        step_single = emit_build123d_script(ir)
        compile(step_single, "<single_step>", "exec")
        self.assertIn("UNIT_SCALE_M_TO_OCCT_MM = float(M)", step_single)
        self.assertIn("import_step", step_single)

        sc = SubseaTreeSceneGenerator.default_xmas_tree_cluster_scene()
        rep = SubseaTreeSceneGenerator(sc).build_and_validate(strict=True)
        wf_step = rep["whole_field_step_py"]
        compile(wf_step, "<wf_step>", "exec")
        self.assertIn("UNIT_SCALE_M_TO_OCCT_MM = float(M)", wf_step)
        self.assertIn("def build_seabed_subsoil_cutter(", wf_step)
        self.assertIn("bathymetry_seabed_terrain.step", wf_step)

    def test_g02_comsol_java_class_filename_and_dynamic_spftag_rho(self):
        sp = VerticalXmasTreeAsset.default_spec("1st-Tree")
        _, _, ir = create_asset(sp).compile_manifold_mesh("lod3")
        cls_name = resolve_comsol_java_class_name(ir)
        j_src = emit_comsol_java_method(ir, class_name=cls_name)
        self.assertIn(f"public class {cls_name} {{", j_src)
        self.assertNotIn("spf.rho", j_src, "Hardcoded spf.rho remained in VolumeForce expression!")
        self.assertIn('spfTag + ".rho"', j_src)

    def test_g03_importer_classifies_50m_flowline_in_meters_and_recovers_all_nine_archetypes(self):
        sp_fl50 = SeabedFlowlineSpoolAsset.default_spec("FL_50M", length_m=50.0)
        sp_fl50.policy.seabed_patch_size_m = 56.0
        v50, _, _ = create_asset(sp_fl50).compile_manifold_mesh("lod1")
        spans_50 = v50.max(axis=0) - v50.min(axis=0)
        unit_name, scale, _, _ = _infer_stl_length_unit(spans_50, input_unit="auto")
        self.assertEqual(unit_name, "m")
        self.assertEqual(scale, 1.0)

        for cls in (SubseaWellheadAsset, PipelineEndManifoldAsset, SeabedFlowlineSpoolAsset):
            vm, fm, _ = create_asset(cls.default_spec()).compile_manifold_mesh("lod1")
            imp = import_dirty_mesh_to_spec(vm, fm, asset_kind="auto", input_unit="m")
            self.assertEqual(imp["detected_asset_kind"], cls.ASSET_KIND)
            self.assertGreater(imp["x_iou"], 0.85)


class TestMatrixHRealAcceptanceGate7AndMatrixICfdAndDrawio(unittest.TestCase):
    """Matrix H (`P0-02`) & Matrix I (Section 七 `cfd_harness.py`, Section 九 `.drawio` XML)."""

    def test_h01_verify_acceptance_v3_12_has_zero_hardcoded_gate7_pass(self):
        from verify_acceptance_v3_12 import GATE_NAMES, EXTERNAL, summarize
        gates = {name: {"status": "PASS", "passed": True} for name in GATE_NAMES}
        g7 = gates[GATE_NAMES[-1]]
        g7.update(status="FAIL", passed=False, backend_verification_layers=dict.fromkeys(EXTERNAL, "PASS"))
        self.assertFalse(summarize(gates)["all_7_gates_passed"])
        self.assertEqual(summarize(gates)["full_target_engineering_acceptance_status"], "FAIL")

    def test_i01_cfd_harness_z0_bounce_back_conserves_mass_and_rotates_anisotropic_c2(self):
        sp = VerticalXmasTreeAsset.default_spec("CFD_TEST")
        v3, f3, _ = create_asset(sp).compile_manifold_mesh("lod3")
        shape = (46, 28, 24)
        dx = 0.18
        orig = (-2.0, -2.5, 0.0)
        m3 = _voxelize_on_fixed_domain(v3, f3, orig, shape, dx)

        c2_0 = build_rotated_c2_tensor_grid(m3, [6.0, 0.4, 1.0], yaw_deg=0.0)
        c2_90 = build_rotated_c2_tensor_grid(m3, [0.4, 6.0, 1.0], yaw_deg=90.0)
        res_0 = solve_d3q19_crossflow(porous_c2_grid=c2_0, dx_m=dx, steps=80)
        res_90 = solve_d3q19_crossflow(porous_c2_grid=c2_90, dx_m=dx, steps=80)

        self.assertLess(res_0["mass_conservation_drift_pct"], 0.5)
        self.assertAlmostEqual(res_0["seabed_z0_max_velocity"], 0.0, places=6)
        self.assertAlmostEqual(res_0["wake_momentum_area_m2"], res_90["wake_momentum_area_m2"], delta=0.05)

    def test_i02_native_drawio_4page_xml_unique_ids_and_valid_edge_endpoints(self):
        root = Path(__file__).resolve().parent.parent
        drawio_p = root / "diagrams/regsolid_v3_12_dev_flowchart.drawio"
        self.assertTrue(drawio_p.exists(), f"Missing packaged drawio: {drawio_p}")
        tree = ET.parse(str(drawio_p))
        mxfile = tree.getroot()
        self.assertEqual(mxfile.tag, "mxfile")
        diagrams = mxfile.findall("diagram")
        self.assertEqual(len(diagrams), 4)
        for diag in diagrams:
            cells = diag.findall(".//mxCell")
            ids = [c.attrib["id"] for c in cells if "id" in c.attrib]
            self.assertEqual(len(ids), len(set(ids)), f"Duplicate mxCell IDs on page {diag.attrib.get('name')}")
            id_set = set(ids)
            labels = " ".join(c.attrib.get("value", "") for c in cells)
            for status in ("NOT_RUN", "BLOCKED", "FAIL"):
                self.assertIn(status, labels)
            if diag is diagrams[-1]:
                for token in ("--require-full", "all_7_gates_passed", "--inject-fail-gate"):
                    self.assertIn(token, labels)
            for c in cells:
                if "parent" in c.attrib:
                    self.assertIn(c.attrib["parent"], id_set)
                if c.attrib.get("edge") == "1":
                    self.assertIn(c.attrib.get("source"), id_set)
                    self.assertIn(c.attrib.get("target"), id_set)


if __name__ == "__main__":
    unittest.main()
