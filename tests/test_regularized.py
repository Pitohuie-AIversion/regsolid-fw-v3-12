import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from regsolid_fw.regularized import RegularizedDVXTAsset, export_stl_bundle


class TestRegularized(unittest.TestCase):
    def test_reg1(self):
        path = Path(__file__).resolve().parents[1] / "configs/regularized/dvxtReg1_mm.json"
        v, f, ir = RegularizedDVXTAsset(json.loads(path.read_text())).compile_manifold_mesh()
        self.assertEqual(len(set(p.name for p in ir.primitives)), 98)
        np.testing.assert_allclose(v.min(0), [-0.906, -0.898, -0.025], atol=0.0001)
        np.testing.assert_allclose(v.max(0), [0.901, 0.795, 3.487], atol=0.0001)
        with tempfile.TemporaryDirectory() as out:
            failed = export_stl_bundle(out, v, f, ir, strict=False)
            self.assertFalse(failed["validation"]["min_feature_audit"]["passed"])
            self.assertFalse(list(Path(out).glob("*.stl")))
            result = export_stl_bundle(out, v, f, ir, min_feature_threshold_m=0.020)
            self.assertEqual(result["validation"]["stl_readback"]["shell_count"], 1)

    def test_invalid(self):
        block = ["base", "Block", 0, 0, 0, 100, 100, 100]
        for bad in [
            ["a", "Cone", 0, 0, 0, 5, -1, 3],
            ["a", "Block", 101, 0, 0, 10, 10, 10],
            ["a", "Cylinder", 0, 0, 0, 100, 20, 30],
        ]:
            with self.assertRaises(ValueError):
                RegularizedDVXTAsset([block, bad]).compile_manifold_mesh()

    def test_step_difference(self):
        from importlib.util import find_spec

        if not find_spec("gmsh"):
            self.skipTest("Install the occ extra")
        from regsolid_fw.backends.regularized_occ import export_step

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for index, offset in enumerate([0, 20]):
                model = RegularizedDVXTAsset([["base", "Block", offset, 0, 0, 100, 100, 100]])
                _, _, ir = model.compile_manifold_mesh()
                folder = root / str(index)
                folder.mkdir()
                export_step(ir, folder, root / "0/dvxtreg1_lod1.step" if index else None)
            audit = json.loads((folder / "step_audit.json").read_text())
            self.assertAlmostEqual(audit["readback"]["volume_m3"], 0.001, places=10)
            for side in ["added_m3", "missing_m3"]:
                self.assertAlmostEqual(audit[side], 0.0002, places=10)

    def test_step_matched_recipe(self):
        from importlib.util import find_spec

        if not find_spec("gmsh"):
            self.skipTest("Install the occ extra")
        from regsolid_fw.backends.regularized_occ import export_step

        path = Path(__file__).resolve().parents[1] / "configs/regularized/dvxtReg1_step_mm.json"
        v, f, ir = RegularizedDVXTAsset(json.loads(path.read_text())).compile_manifold_mesh()
        with tempfile.TemporaryDirectory() as tmp:
            result = export_stl_bundle(tmp, v, f, ir, min_feature_threshold_m=0.020)
            self.assertEqual(result["validation"]["stl_readback"]["shell_count"], 1)
            export_step(ir, Path(tmp))
            metrics = json.loads((Path(tmp) / "step_audit.json").read_text())["readback"]
            self.assertAlmostEqual(metrics["volume_m3"], 1.5289982708767025, places=7)
            self.assertAlmostEqual(metrics["area_m2"], 37.12321491069802, places=6)
