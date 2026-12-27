"""Synthetic watertight fixtures. These checks do not invoke external CAD tools."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from regsolid_fw.assembly import assemble_exterior
from regsolid_fw.importer import read_stl
from regsolid_fw.kernel_csg import ZSlabExactCSG
from regsolid_fw.kernel_manifold import audit_manifold, write_binary_stl
from regsolid_fw.port_audit import audit_port_mate


def box(x, width, height):
    csg = ZSlabExactCSG()
    csg.add_box(x, 0, 0, 1, width, height)
    return csg.build_manifold()


def example(width, height, gap=0.):
    solids = {"left": box(-1 - gap, 1, 1), "pipe": box(0, width, height), "right": box(1, 1, 1)}
    link = dict(from_unit="left", to_unit="right", link_id="pipe",
                connection_mode="physical_mate", connection_status="CONNECTED")
    for side, unit, sign in (("from", "left", 1), ("to", "right", -1)):
        p = dict(face_center_xyz_m=[-0.5 * sign, 0., 0.], outward_normal_xyz=[sign, 0., 0.],
                 nominal_bore_m=0.2)
        q = dict(p, outward_normal_xyz=[-sign, 0., 0.])
        link["local_face_" + side] = audit_port_mate(*solids[unit], *solids["pipe"], p, q, 0.002, 2.)
    return solids, link


class TestAssemblyExterior(unittest.TestCase):
    def test_equal_nested_and_intersecting_rims_survive_binary_roundtrip(self):
        for w, h in ((1, 1), (0.7, 0.7), (0.7, 1.2)):
            with self.subTest(width=w, height=h), tempfile.TemporaryDirectory() as tmp:
                solids, link = example(w, h)
                original = solids["left"][0].copy()
                v, f, n = assemble_exterior(solids, [link])
                np.testing.assert_array_equal(solids["left"][0], original)
                path = str(Path(tmp) / "combined.stl")
                write_binary_stl(path, v, f)
                topo = audit_manifold(*read_stl(path))
                self.assertTrue(topo["is_2manifold"], topo)
                self.assertEqual(n, 1)
                self.assertEqual(topo["shell_count"], n)
                self.assertAlmostEqual(topo["volume_m3"], 2 + w * h, places=4)
                self.assertAlmostEqual(topo["surface_area_m2"],
                                       12 + 2*(w+h+w*h) - 4*min(w,1)*min(h,1), places=4)

    def test_no_silent_gap_fill_even_inside_port_policy(self):
        solids, link = example(1, 1, gap=0.0008)
        self.assertTrue(link["local_face_from"]["passed"])
        with self.assertRaisesRegex(ValueError, "coplanar"):
            assemble_exterior(solids, [link])

    def test_failed_readback_quarantines_single_and_field(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from regsolid_fw.backends import export_stl_bundle
        from regsolid_fw.field import export_field_stl_bundle
        v, f = box(0, 1, 1)
        with tempfile.TemporaryDirectory() as tmp, \
                patch("regsolid_fw.importer.read_stl", return_value=(v, f[:-1])), \
                patch("regsolid_fw.backends.stl_backend.validate_compiled_ir", return_value={"passed_all_gates": True}), \
                patch("regsolid_fw.field.field_gate_violations", return_value=[]):
            ir = SimpleNamespace(asset_id="mesh", lod="lod1")
            result = export_stl_bundle(tmp, v, f, ir, strict=False)
            self.assertFalse(result["validation"]["passed_all_gates"])
            self.assertIn("stl_readback_error", result["validation"])
            report = {"world_meshes": [("mesh", "lod1", v, f)],
                      "units": [{"unit_id": "mesh", "assigned_lod": "lod1"}]}
            with self.assertRaisesRegex(ValueError, "readback"):
                export_field_stl_bundle(tmp, report, export_per_unit_stls=True)
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["_diagnostics_failed"])
            self.assertTrue((Path(tmp) / "_diagnostics_failed/field_export_blocked.json").is_file())

    def test_reused_face_or_missing_contact_rejected(self):
        solids, link = example(1, 1)
        with self.assertRaises(ValueError):
            assemble_exterior(solids, [link, link])
        link["connection_status"] = "DISCONNECTED"
        with self.assertRaises(ValueError):
            assemble_exterior(solids, [link])
