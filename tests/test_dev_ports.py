"""Port-local regressions for the v3.12 development copy."""
from dataclasses import asdict
import json
import math
import unittest

import numpy as np

from regsolid_fw import AssetControlSpec, create_asset
from regsolid_fw.kernel_manifold import audit_manifold
from regsolid_fw.port_audit import audit_port_mate, port_face_witness
from regsolid_fw.presets import (
    HorizontalXmasTreeAsset,
    PipelineEndManifoldAsset,
    RigidSpoolJumperAsset,
    SeabedFlowlineSpoolAsset,
    SubseaManifoldAsset,
)


def _square(x=0.0, y=0.0, size=0.2, reverse=False):
    # Two triangles with +X normals. These isolated patches intentionally
    # exercise the local measurement independently of solid topology.
    vertices = np.array([[x, y - size, -size], [x, y + size, -size],
                         [x, y + size, size], [x, y - size, size]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    return vertices, faces[:, ::-1] if reverse else faces


class TestPortWitness(unittest.TestCase):
    def setUp(self):
        self.host = {"face_center_xyz_m": [0, 0, 0], "outward_normal_xyz": [1, 0, 0], "nominal_bore_m": 0.2}
        self.pipe = dict(self.host, outward_normal_xyz=[-1, 0, 0])

    def check(self, host_mesh, pipe_mesh):
        result = audit_port_mate(*host_mesh, *pipe_mesh, self.host, self.pipe, 0.002, 2.0)
        json.dumps(result, allow_nan=False)
        return result

    def test_diagonal_contact_and_gap_at_designated_face(self):
        ok = self.check(_square(), _square(x=0.001, reverse=True))
        self.assertTrue(ok["passed"], ok)
        self.assertEqual(len(ok["samples"]), 5)
        self.assertAlmostEqual(ok["gap_m"], 0.001)
        self.assertEqual(ok["witness_xyz_m"][0], 0.0)
        self.assertFalse(self.check(_square(), _square(x=0.0021, reverse=True))["passed"])

    def test_remote_contact_same_unit_cannot_mask_missing_target(self):
        # At y=1.0 the two patches touch. At the designated port they do not.
        def two_patches(gap, reverse):
            a, fa = _square(x=gap, reverse=reverse)
            b, fb = _square(y=1.0, reverse=reverse)
            return np.vstack((a, b)), np.vstack((fa, fb + len(a)))

        failed = self.check(two_patches(0.0, False), two_patches(0.010, True))
        self.assertFalse(failed["passed"])
        self.assertAlmostEqual(failed["gap_m"], 0.010)
        self.assertFalse(self.check(_square(0.010), _square(0.010, reverse=True))["passed"])

    def test_declared_normal_does_not_override_compiled_normal(self):
        same_direction = self.check(_square(), _square())
        self.assertFalse(same_direction["passed"])
        self.assertAlmostEqual(same_direction["angle_deg"], 180.0)
        vertices, faces = _square(reverse=True)
        vertices[:, 0] = vertices[:, 1] * math.tan(math.radians(3))
        tilted = self.check(_square(), (vertices, faces))
        self.assertFalse(tilted["passed"])
        self.assertAlmostEqual(tilted["angle_deg"], 3.0)

    def test_missing_ring_intersections_and_lod_proxies_fail_closed(self):
        tiny = self.check(_square(), _square(size=0.01, reverse=True))
        self.assertFalse(tiny["passed"])
        self.assertIsNone(tiny["gap_m"])
        self.assertIsNone(tiny["witness_xyz_m"])
        for port in (self.host, self.pipe):
            port["is_virtual_lod_proxy"] = True
            port["lod_boundary_offset_m"] = 0.12
            proxy = self.check(_square(), _square(reverse=True))
            self.assertFalse(proxy["passed"])
            self.assertTrue(proxy["is_virtual"])
            port["is_virtual_lod_proxy"] = False


class TestEquipmentOutlets(unittest.TestCase):
    def test_lateral_porch_and_header_faces_exist_in_both_physical_lods(self):
        cases = (
            (HorizontalXmasTreeAsset, ("port_lateral_west", "port_lateral_east")),
            (SubseaManifoldAsset, ("port_tiein_0", "port_tiein_3", "port_header_east")),
            (PipelineEndManifoldAsset, ("port_tiein_0", "port_export_west")),
        )
        for kind, names in cases:
            for lod in ("lod1", "lod2"):
                with self.subTest(asset=kind.ASSET_KIND, lod=lod):
                    verts, faces, ir = create_asset(kind.default_spec()).compile_manifold_mesh(lod)
                    self.assertEqual(audit_manifold(verts, faces)["shell_count"], 1)
                    for name in names:
                        port = ir.ports[name]
                        hit = port_face_witness(verts, faces, port.face_center_xyz_m, port.outward_normal_xyz)
                        self.assertIsNotNone(hit, name)
                        self.assertLessEqual(hit["distance_m"], 0.002, name)
                        self.assertGreaterEqual(np.dot(hit["normal_xyz"], port.outward_normal_xyz),
                                                math.cos(math.radians(2)), name)

    def test_plem_named_alias_tracks_custom_yaw_and_upper_proxy(self):
        spec = PipelineEndManifoldAsset.default_spec()
        spec.policy.auto_calibrate_c2 = False
        self.assertEqual(create_asset(spec).compile_ir("lod3").ports["port_export_west"].lod_boundary_offset_m, 0.0)
        flange = next(f for f in spec.core.flanges if f.name == "export_west_flange")
        flange.yaw_deg = 155.0
        for lod in ("lod1", "lod2", "lod3"):
            ports = create_asset(spec).compile_ir(lod).ports
            alias, direct = ports["port_export_west"], ports["port_flange_export_west_flange"]
            self.assertEqual(alias.face_center_xyz_m, direct.face_center_xyz_m)
            self.assertEqual(alias.outward_normal_xyz, direct.outward_normal_xyz)
            self.assertEqual(alias.nominal_bore_m, direct.nominal_bore_m)
            self.assertAlmostEqual(alias.outward_normal_xyz[1], math.sin(math.radians(155)), places=5)

    def test_oblique_flowline_mating_plane_follows_standoff_axis(self):
        spec = SeabedFlowlineSpoolAsset.default_spec(length_m=8.0)
        spec.custom_params.update(pipe_count=2, tiein_target_left_local_xyz_m=[-4.6, 0.8, 0.72])
        verts, faces, ir = create_asset(spec).compile_manifold_mesh("lod1")
        port = asdict(ir.ports["port_left"])
        np.testing.assert_allclose(port["outward_normal_xyz"], [-0.6, 0.8, 0])
        self.assertEqual(port["bundle_count"], 1)  # one outlet after collection
        self.assertEqual(ir.ports["port_right"].bundle_count, 2)
        face = next(p.params for p in ir.primitives if p.name == "flowline_tiein_west_mating_flange")
        self.assertAlmostEqual(face["yaw_deg"], math.degrees(math.atan2(0.8, -0.6)), places=4)
        hit = port_face_witness(verts, faces, port["face_center_xyz_m"], port["outward_normal_xyz"])
        self.assertIsNotNone(hit)
        self.assertLessEqual(hit["distance_m"], 0.002)
        self.assertGreaterEqual(np.dot(hit["normal_xyz"], port["outward_normal_xyz"]), math.cos(math.radians(2)))

    def test_jumper_lod2_advertised_bundle_is_materialized(self):
        spec = RigidSpoolJumperAsset.default_spec()
        spec.custom_params.update(pipe_count=4, enable_end_flanges=True)
        ir = create_asset(spec).compile_ir("lod2")
        legs = [p.params for p in ir.primitives if p.name.startswith("jumper_leg_") and p.name.endswith("_L")]
        self.assertEqual(len(legs), 4)
        actual = [(p["cx"], p["cy"], p["profile_zr"][0][0]) for p in legs]
        self.assertEqual(actual, ir.ports["port_left"].sub_ports_xyz_m)

    def test_bad_bundle_and_tiein_data_are_rejected_before_assembly(self):
        for cls in (RigidSpoolJumperAsset, SeabedFlowlineSpoolAsset):
            for change in ({"pipe_count": 1.5}, {"pipe_count": True}, {"enable_end_flanges": "false"},
                           {"pipe_count": 2, "bundle_pitch_y_m": 0.1}, {"tiein_target_left_local_xyz_m": [1, 2]},
                           {"tiein_outward_normal_left_xyz": [0, 0, 0]}):
                spec = cls.default_spec()
                spec.custom_params.update(change)
                with self.subTest(kind=spec.asset_kind, change=change), self.assertRaises(ValueError):
                    spec.validate()

    def test_si_tiein_coordinates_and_dimensionless_normals(self):
        spec = AssetControlSpec.from_dict({
            "asset_kind": "FLOWLINE_SPOOL", "length_unit": "mm",
            "custom_params": {"spool_length_m": 4000, "tiein_target_left_local_xyz_m": [-2600, 800, 720],
                              "tiein_outward_normal_left_xyz": [-0.6, 0.8, 0]},
        })
        port = create_asset(spec).compile_ir("lod1").ports["port_left"]
        self.assertEqual(port.face_center_xyz_m, (-2.6, 0.8, 0.72))
        self.assertEqual(port.outward_normal_xyz, (-0.6, 0.8, 0.0))
