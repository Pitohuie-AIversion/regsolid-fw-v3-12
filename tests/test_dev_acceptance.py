"""Status, evidence and quarantine regression cases. All tool responses are fixtures."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import verify_acceptance_v3_12 as verifier
from regsolid_fw import target_evidence as evidence


class AcceptanceStates(unittest.TestCase):
    def fixture(self):
        gates = {k: dict(status="PASS", passed=True) for k in verifier.GATE_NAMES}
        gates[verifier.GATE_NAMES[-1]]["backend_verification_layers"] = dict.fromkeys(evidence.EXTERNAL, "PASS")
        return gates

    def test_failures_propagate_from_every_gate(self):
        for name in verifier.GATE_NAMES:
            with self.subTest(name=name):
                gates = self.fixture()
                gates[name].update(status="FAIL", passed=False)
                summary = verifier.summarize(gates)
                self.assertFalse(summary["all_7_gates_passed"])
                self.assertEqual(summary["full_target_engineering_acceptance_status"], "FAIL")
                self.assertEqual(verifier.exit_status(summary, False), 1)
                self.assertEqual(verifier.exit_status(summary, True), 1)

    def test_conflicting_or_unfinished_ledger_cannot_be_green(self):
        gates = self.fixture()
        gates[verifier.GATE_NAMES[1]]["passed"] = False
        with self.assertRaises(ValueError):
            verifier.summarize(gates)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run-test"
            run.mkdir()
            verifier.write_ledger(Path(tmp), run, {"gates": self.fixture(), "completed": False})
            ledger = verifier.read_json(run / verifier.LEDGER)
            self.assertFalse(ledger["all_7_gates_passed"])
            self.assertEqual(ledger["full_target_engineering_acceptance_status"], "NOT_RUN")

    def test_external_states_and_exit_codes(self):
        for layer in evidence.EXTERNAL:
            for state, code in (("FAIL", 1), ("BLOCKED", 2), ("NOT_RUN", 2), ("PASS", 0)):
                with self.subTest(layer=layer, state=state):
                    gates = self.fixture()
                    gates[verifier.GATE_NAMES[-1]]["backend_verification_layers"][layer] = state
                    summary = verifier.summarize(gates)
                    self.assertTrue(summary["python_7_gates_passed"])
                    self.assertEqual(summary["full_target_engineering_acceptance_status"], state)
                    self.assertEqual(verifier.exit_status(summary, True), code)
                    self.assertEqual(verifier.exit_status(summary, False), int(state == "FAIL"))
        self.assertEqual(evidence.aggregate(["BLOCKED", "NOT_RUN", "FAIL"]), "FAIL")
        with self.assertRaises(ValueError):
            evidence.aggregate([])
        with self.assertRaises(ValueError):
            evidence.aggregate(["PASS", "UNKNOWN"])

    def test_injected_and_exception_paths_keep_ledger_without_real_tools(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            mocks = [stack.enter_context(patch.object(verifier, f"_gate_{i}", return_value={"passed": True}))
                     for i in range(1, 7)]
            g7 = stack.enter_context(patch.object(verifier, "run_gate_g7", return_value={
                "passed": True, "backend_verification_layers": dict.fromkeys(evidence.EXTERNAL, "NOT_RUN"),
            }))
            self.assertEqual(verifier.main(["--out", tmp, "--inject-fail-gate", "G7"]), 1)
            first = verifier.read_json(Path(tmp) / verifier.LEDGER)
            self.assertTrue(first["completed"])
            self.assertFalse(first["python_7_gates_passed"])
            mocks[2].side_effect = ValueError("fixture failure")
            self.assertEqual(verifier.main(["--out-dir", tmp, "--require-full"]), 1)
            second = verifier.read_json(Path(tmp) / verifier.LEDGER)
            self.assertIn("fixture failure", second["gates"][verifier.GATE_NAMES[2]]["reason"])
            self.assertFalse(g7.call_args.kwargs["run_external"])
            self.assertNotEqual(first["run_directory"], second["run_directory"])
            self.assertEqual(first, verifier.read_json(Path(tmp) / first["run_directory"] / verifier.LEDGER))

    def test_negative_case_rejects_unrelated_failure_and_any_formal_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            diag = folder / "_diagnostics_failed"
            diag.mkdir()
            report = {"scene_passed_all_checks": False, "violations": ["fixture"],
                      "inter_unit_3d_intersections": 1, "within_configured_budget": False,
                      "pipeline_connections": [{"connection_status": "RESERVED"}]}
            (diag / "scene_failed_audit.json").write_text(json.dumps(report), encoding="utf-8")
            self.assertTrue(verifier.negative_blocked(folder, 2))
            self.assertFalse(verifier.negative_blocked(folder, 1))
            (folder / "unexpected.java").touch()
            self.assertFalse(verifier.negative_blocked(folder, 2))


class ExternalEvidence(unittest.TestCase):
    def test_absent_tools_are_blocked(self):
        with patch.object(evidence.importlib.util, "find_spec", return_value=None), \
                patch.object(evidence.shutil, "which", return_value=None), \
                patch.object(evidence, "record_command") as command:
            result = evidence.run_external_checks(Path("unused"), [], {}, 15)
        command.assert_not_called()
        self.assertEqual([result[k]["status"] for k in evidence.EXTERNAL], ["BLOCKED"] * 3)

    def test_compiler_zero_without_class_is_failure_and_prevents_batch(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(evidence.importlib.util, "find_spec", return_value=None), \
                patch.object(evidence.shutil, "which", side_effect=lambda name: name), \
                patch.object(evidence, "record_command", return_value={"returncode": 0}) as command:
            run = Path(tmp)
            (run / "out_build").mkdir()
            result = evidence.run_external_checks(run, [], {}, 15)
            self.assertEqual(result[evidence.EXTERNAL[1]]["status"], "FAIL")
            self.assertEqual(result[evidence.EXTERNAL[2]]["status"], "BLOCKED")
            self.assertEqual(command.call_count, 1)

    def test_timeout_is_never_zero(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(evidence.subprocess, "run", side_effect=evidence.subprocess.TimeoutExpired("stub", 1)):
            r = evidence.record_command(Path(tmp), "probe", ["stub"], Path(tmp), 1)
            self.assertIsNone(r["returncode"])
            self.assertEqual(r["error"], "timeout")

    def test_mph_requires_exact_domain_evidence_positive_mesh_and_save(self):
        units = [{"asset_kind": "PLEM", "assigned_lod": "lod1"},
                 {"asset_kind": "SEABED_CABLE_CORRIDOR", "assigned_lod": "lod3"}]
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "example.mph"
            log = ("REGSOLID_LOD3_BOUND vf_u01 geom1_u01_porous_trim_dom 2 expected=[3, 7] actual=[3, 7]\n"
                   "REGSOLID_MESH_ELEMENTS 7\nREGSOLID_MODEL_SAVED example.mph\n")
            model.touch()
            with self.assertRaises(ValueError):
                evidence.check_batch(log, units, model)
            model.write_bytes(b"test fixture")
            for bad in ("", log.replace("actual=[3, 7]", "actual=[3, 8]"),
                        log.replace("[3, 7]", "[3, 3]"), log.replace("dom 2", "dom 3"),
                        log.replace("vf_u01", "vf_u00"), log.replace("_trim", "_wrong"),
                        log.replace("dom 2", "dom 0"), log.replace("ELEMENTS 7", "ELEMENTS 0"),
                        log.replace("example.mph", "other.mph"), log + log.replace("dom 2", "dom 1")):
                with self.assertRaises(ValueError):
                    evidence.check_batch(bad, units, model)
            self.assertEqual(evidence.check_batch(log, units, model)["study_solve"], "NOT_RUN")
            repeated = log + log.replace("u01", "u02")
            with self.assertRaises(ValueError):
                evidence.check_batch(repeated, units + [units[-1]], model)
            self.assertEqual(evidence.check_batch(log * 2, units, model)["domain_ids"], {"vf_u01": [3, 7]})

    def test_inconsistent_step_data_and_stale_bytes_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "example.step"
            file.write_bytes(b"test fixture")
            audit = {"step_path": file.name, "sha256": evidence.digest(file), "solid_count": 1,
                     "reference_solid_count": 1, "volume_m3": 1, "reference_volume_m3": 1,
                     "max_bbox_err_m": 0, "spans_xyz_m": [1, 1, 1],
                     "bbox_min_xyz_m": [0] * 3, "bbox_max_xyz_m": [1] * 3,
                     "reference_bbox_min_xyz_m": [0] * 3, "reference_bbox_max_xyz_m": [1] * 3}
            doc = file.with_suffix(".step.audit.json")
            for change in ({"volume_m3": 0}, {"solid_count": 0}, {"reference_bbox_min_xyz_m": [1] * 3},
                           {"spans_xyz_m": [0.001] * 3}):
                doc.write_text(json.dumps({**audit, **change}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    evidence.check_step(file, [1] * 3)
            doc.write_text(json.dumps(audit), encoding="utf-8")
            evidence.check_step(file, [1] * 3)
            file.write_bytes(b"modified test fixture")
            with self.assertRaises(ValueError):
                evidence.check_step(file, [1] * 3)
