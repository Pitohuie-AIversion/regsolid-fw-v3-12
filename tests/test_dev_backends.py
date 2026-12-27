"""Backend contract tests. Mock geometry cannot certify an OCCT or COMSOL run."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from regsolid_fw.backends import emit_build123d_script, emit_comsol_java_method, export_stl_bundle
from regsolid_fw.backends.comsol_java import resolve_comsol_java_class_name
from regsolid_fw.backends.step_build123d import STEP_RUNTIME_SOURCE
from regsolid_fw.field import (
    PlacedFieldUnit, emit_whole_field_build123d_script, emit_whole_field_comsol_java,
)
from regsolid_fw.ir import CSGSceneIR


def sample_ir(lod="lod3"):
    ir = CSGSceneIR("1st/deck-A", "DVXT", lod, 0.002, 0.0005, 12.0, [2.0, 4.0, 1.0])
    ir.add_box("core", "core", 0, 0, 0.5, 2, 1, 1, apply_overlap=False)
    return ir


class TestBackendContracts(unittest.TestCase):
    def test_invalid_stl_never_publishes_formal_files(self):
        for strict in (True, False):
            with self.subTest(strict=strict), tempfile.TemporaryDirectory() as tmp:
                with patch("regsolid_fw.backends.stl_backend.validate_compiled_ir",
                           return_value={"passed_all_gates": False}), \
                        patch("regsolid_fw.backends.stl_backend.write_binary_stl") as writer:
                    if strict:
                        with self.assertRaises(ValueError):
                            export_stl_bundle(tmp, None, None, sample_ir(), strict=True)
                    else:
                        result = export_stl_bundle(tmp, None, None, sample_ir(), strict=False)
                        self.assertIsNone(result["stl_path"])
                        self.assertIsNone(result["ir_path"])
                        self.assertFalse(result["validation"]["passed_all_gates"])
                    writer.assert_not_called()
                files = [p.relative_to(tmp).as_posix() for p in Path(tmp).rglob("*") if p.is_file()]
                self.assertEqual(files, ["_diagnostics_failed/1st_deck-a_lod3_failed_validation.json"])
                report = json.loads((Path(tmp) / files[0]).read_text(encoding="utf-8"))
                self.assertEqual(report["relative_files"], {"validation_json": files[0]})

    def test_class_resolver_protects_keywords_and_multiline_ids(self):
        ir = sample_ir()
        self.assertEqual(resolve_comsol_java_class_name(ir), "Build_1st_deck_A_LOD3")
        for name in ("class", "_", "true", "record", "Model", "1st/tree", "M²"):
            with self.subTest(name=name):
                cls = resolve_comsol_java_class_name(ir, name)
                self.assertNotEqual(cls, name)
                self.assertEqual(resolve_comsol_java_class_name(ir, cls), cls)
                self.assertIn(f"public class {cls} {{", emit_comsol_java_method(ir, name))
        ir.asset_id = "deck\\u000a\npublic class Extra {}"
        self.assertEqual(emit_comsol_java_method(ir).count("public class "), 1)
        ast.parse(emit_build123d_script(ir))

    def test_seated_and_rotated_domain_binding_and_batch_order(self):
        units = [
            (PlacedFieldUnit("first", None, 0, 0, 45.0), sample_ir(), 0.0),
            (PlacedFieldUnit("second", None, 5, 0, 35.0, is_jumper=True), sample_ir(), 0.0),
            (PlacedFieldUnit("third", None, 10, 0), sample_ir("lod1"), 0.0),
        ]
        for version in ("6.0", "6.2", "6.4", "cross_version"):
            with self.subTest(version=version):
                code = emit_whole_field_comsol_java(
                    units, comsol_target_version=version, include_standalone_main=True
                )
                self.assertLess(code.index('geom.run("del_subsoil_upper")'), code.index("soil.removeAll"))
                self.assertIn('if (soil.size() != 1)', code)
                self.assertIn("cuttersAndObstacles.add(subsoilTag);", code)
                self.assertIn('geom.feature("u00_porous_trim").set("selresult", "on")', code)
                self.assertIn('geom.feature(rotTag).set("selresult", "on")', code)
                self.assertLess(code.index("geom.run();"), code.index(".applyLod3VolumeForce("))
                self.assertIn('"vf_u00", geomTag, "u00_porous_trim", 45.0)', code)
                self.assertIn('"vf_u01", geomTag, tag_1, 35.0)', code)
                self.assertNotIn('"vf_u02"', code)
                self.assertIn("selection(domTag).entities(3)", code)
                self.assertIn("expected.length == 0", code)
                self.assertIn("selection().named(domTag)", code)
                self.assertIn('for (String vf : new String[]{"vf_u00", "vf_u01"})', code)
                self.assertIn("if (!forced.add(id))", code)
                self.assertLess(code.index("Arrays.equals(expected, actual)"), code.index("REGSOLID_LOD3_BOUND"))
                self.assertIn('spfTag + ".rho"', code)
                self.assertIn("[1/m]", code)
                self.assertLess(code.index("mesh.run();"), code.index("mesh.getNumElem()"))
                self.assertLess(code.index("if (n <= 0)"), code.index("REGSOLID_MESH_ELEMENTS"))
                self.assertLess(code.index("model.save(outMph)"), code.index("REGSOLID_MODEL_SAVED"))

    def test_common_step_source_and_vertical_transform(self):
        unit = PlacedFieldUnit("first", None, 2.0, 3.0, 30.0)
        field = emit_whole_field_build123d_script([(unit, sample_ir(), 1.25)])
        for text in (field, emit_build123d_script(sample_ir())):
            ast.parse(text)
            self.assertIn(STEP_RUNTIME_SOURCE, text)
            self.assertIn("export_verified_step(", text)
        self.assertIn("dz = item['datum_z'] - item['ir'].get('datum_z', 0.0)", field)
        self.assertIn("item['y_m'] * S, dz * S", field)
        self.assertIn("s_world = s_world - seabed_cutter", field)


class TestStepChecksWithSyntheticShapes(unittest.TestCase):
    """Exercise failure branches with stand-ins, without requiring the optional CAD kernel."""

    def setUp(self):
        names = "Align Box Cone Cylinder Location Rotation export_step import_step".split()
        stub = SimpleNamespace(M=1000.0, **dict.fromkeys(names))
        self.runtime = {}
        with patch.dict(sys.modules, {"build123d": stub}):
            # Only the fixed library template, without user input or a script entry point.
            exec(compile(STEP_RUNTIME_SOURCE, "<step checks>", "exec"), self.runtime)

    @staticmethod
    def shape(x=0.0, volumes=(2e9,), valid=True):
        bounds = SimpleNamespace(min=SimpleNamespace(X=x, Y=0, Z=0),
                                 max=SimpleNamespace(X=x + 2000, Y=1000, Z=1000))
        return SimpleNamespace(is_valid=valid, bounding_box=lambda: bounds,
                               solids=lambda: [SimpleNamespace(volume=v) for v in volumes])

    def test_changed_origin_count_volume_and_invalid_output_rejected(self):
        for shape in (self.shape(x=2), self.shape(volumes=(1e9, 1e9)), self.shape(volumes=(2.1e9,)),
                      self.shape(volumes=()), self.shape(volumes=(float("nan"),)),
                      self.shape(volumes=(-1.0,)), self.shape(valid=False)):
            with self.subTest(shape=shape):
                self.runtime["import_step"] = lambda path: shape
                with self.assertRaises(RuntimeError):
                    self.runtime["verify_step_roundtrip"]("unused.step", self.shape())

    def test_millimetres_converted_once_and_digest_bound_to_bytes(self):
        ir_box = self.runtime["ir_bounds_m"](sample_ir().to_dict())
        self.assertEqual(ir_box, [-1.0, -0.5, 0.0, 1.0, 0.5, 1.0])
        with self.assertRaises(RuntimeError):
            # Correct spans but wrong origin, even if an import would match that wrong origin.
            self.runtime["check_bounds"](self.runtime["shape_metrics"](self.shape()), ir_box)
        self.runtime["import_step"] = lambda path: self.shape(valid=lambda: True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.step"
            path.write_bytes(b"synthetic fixture")
            report = self.runtime["verify_step_roundtrip"](str(path), self.shape())
            self.assertEqual(report["step_path"], path.name)
            self.assertEqual(report["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(report["spans_xyz_m"], [2.0, 1.0, 1.0])
            self.assertEqual(report["volume_m3"], 2.0)
            self.assertEqual(report["solid_count"], 1)
            self.assertEqual(report["max_bbox_err_m"], 0.0)

