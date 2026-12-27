"""Evidence checks for the optional target-machine geometry run. No tools run on import."""
import hashlib
import importlib.util
import json
import math
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


EXTERNAL = ("step_brep_runtime_generation", "comsol_java_compile", "comsol_mph_batch_run")
STATES = ("FAIL", "BLOCKED", "NOT_RUN", "PASS")


def aggregate(states):
    states = list(states)
    if not states or any(value not in STATES for value in states):
        raise ValueError("Missing or invalid acceptance state")
    return next(state for state in STATES if state in states)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def record_command(run, name, argv, cwd, timeout, env=None):
    """Keep raw bytes, including partial output on timeout. Never reuse a log."""
    log_dir = run / "logs"
    log_dir.mkdir(exist_ok=True)
    out, err = (log_dir / f"{name}.{suffix}" for suffix in ("stdout", "stderr"))
    record = {"argv": [str(a).replace(str(run), "<run>").replace(str(cwd), "<cwd>") for a in argv],
              "started_utc": utc_now(), "timeout_s": timeout, "returncode": None}
    record["argv"][0] = Path(argv[0]).name
    with out.open("xb") as stdout, err.open("xb") as stderr:
        try:
            process = subprocess.run(argv, cwd=cwd, env=env, stdout=stdout, stderr=stderr,
                                     timeout=timeout, check=False)
            record["returncode"] = process.returncode
        except subprocess.TimeoutExpired:
            record["error"] = "timeout"
        except OSError as exc:
            record["error"] = f"{type(exc).__name__}: {exc.strerror}"
    record["finished_utc"] = utc_now()
    for key, path in (("stdout", out), ("stderr", err)):
        record[key] = path.relative_to(run).as_posix()
        record[key + "_sha256"] = digest(path)
    (log_dir / f"{name}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def check_step(path, expected_span):
    """Compare the roundtrip report with this file and independent metre-scale spans."""
    audit = json.loads(path.with_suffix(".step.audit.json").read_text(encoding="utf-8"))
    spans = audit["spans_xyz_m"]
    bounds = [audit[key] for key in ("bbox_min_xyz_m", "bbox_max_xyz_m",
                                    "reference_bbox_min_xyz_m", "reference_bbox_max_xyz_m")]
    if not all(len(row) == 3 and all(math.isfinite(v) for v in row) for row in bounds):
        raise ValueError("Malformed STEP bounding box")
    low, high, ref_low, ref_high = bounds
    observed_error = max(abs(a - b) for a, b in zip(low + high, ref_low + ref_high))
    if not (
        path.stat().st_size > 0 and audit["sha256"] == digest(path) and audit["step_path"] == path.name
        and type(audit["solid_count"]) is int and audit["solid_count"] > 0
        and audit["solid_count"] == audit["reference_solid_count"]
        and math.isfinite(audit["volume_m3"]) and audit["volume_m3"] > 0
        and math.isclose(audit["volume_m3"], audit["reference_volume_m3"], rel_tol=1e-5)
        and observed_error == audit["max_bbox_err_m"] <= 0.001
        and all(math.isclose(b - a, span) for a, b, span in zip(low, high, spans))
        and len(spans) == 3 and all(math.isfinite(v) and v > 0 for v in spans)
        and len(expected_span) in (2, 3)
        and all(math.isclose(a, b, abs_tol=0.01, rel_tol=0.02) for a, b in zip(spans, expected_span))
    ):
        raise ValueError(f"STEP evidence mismatch: {path.name}")
    return audit


def expected_bindings(units):
    expected = {}
    for i, u in enumerate(units):
        if u["assigned_lod"] == "lod3":
            suffix = "porous_trim"
            if u["asset_kind"] == "SPOOL_JUMPER":
                suffix = "yaw_rot" if abs(u["yaw_deg"]) > 1e-4 else "solid_union"
            expected[f"vf_u{i:02d}"] = f"geom1_u{i:02d}_{suffix}_dom"
    return expected


def check_batch(log, units, mph):
    expected = expected_bindings(units)
    # The same line may appear in stdout and the COMSOL batch log. Conflicting
    # or incomplete records must not be discarded as harmless duplicate output.
    matches = re.findall(
        r"\bREGSOLID_LOD3_BOUND\s+(\w+)\s+(\w+)\s+(\d+)\s+"
        r"expected=\[([\d, ]*)\]\s+actual=\[([\d, ]*)\]", log)
    ids, assigned = {}, set()
    for force, selection, n, named, actual in sorted(set(matches)):
        domain_ids = [int(v) for v in actual.split(",")]
        if (expected.get(force) != selection or force in ids or len(domain_ids) != int(n)
                or domain_ids != [int(v) for v in named.split(",")]
                or len(set(domain_ids)) != len(domain_ids) or min(domain_ids) <= 0
                or assigned.intersection(domain_ids)):
            raise ValueError(f"Wrong or duplicate COMSOL domain assignment: {force}")
        assigned.update(domain_ids)
        ids[force] = domain_ids
    counts = re.findall(r"\bREGSOLID_MESH_ELEMENTS\s+(\d+)\b", log)
    saved = re.findall(r"\bREGSOLID_MODEL_SAVED\s+([^\s]+)", log)
    if not (expected and set(ids) == set(expected) and len(matches) == log.count("REGSOLID_LOD3_BOUND")
            and counts and len(set(counts)) == 1 and int(counts[0]) > 0
            and len(counts) == log.count("REGSOLID_MESH_ELEMENTS")
            and len(saved) == log.count("REGSOLID_MODEL_SAVED")
            and set(saved) == {mph.name} and mph.is_file() and mph.stat().st_size > 0):
        raise ValueError("Incomplete or inconsistent selection, mesh or MPH evidence")
    return {"bindings": expected, "domain_ids": ids, "mesh_elements": int(counts[0]), "mph_sha256": digest(mph),
            "mph_bytes": mph.stat().st_size, "study_solve": "NOT_RUN"}


def run_external_checks(run, units, spans, timeout):
    """Use only fresh G7 artifacts. A started process or evidence check that fails is FAIL."""
    build, scene = run / "out_build", run / "out_scene"
    step, compile_java, batch = EXTERNAL
    results = {}

    def execute(layer, action):
        entry = results[layer] = {"commands": []}

        def command(label, args, cwd):
            cmd = record_command(run, label, args, cwd, timeout)
            entry["commands"].append(cmd)
            if cmd["returncode"] != 0:
                raise ValueError(f"{label}: {cmd.get('error', cmd['returncode'])}")
            return cmd

        try:
            entry["evidence"] = action(command)
        except Exception as exc:
            entry.update(status="FAIL", reason=f"{type(exc).__name__}: {exc}")
        else:
            entry["status"] = "PASS"

    def step_action(command):
        evidence = {}
        for label, wd, script, names in (
            ("step_single", build, "dvxt_detailed_01_lod1_step.py", ("dvxt_detailed_01_lod1",)),
            ("step_scene", scene, "build_whole_field_step.py", (
                "whole_field_solids_lod12", "whole_field_porous_lod3", "bathymetry_seabed_terrain")),
        ):
            for name in names:
                if (wd / f"{name}.step").exists() or (wd / f"{name}.step.audit.json").exists():
                    raise ValueError(f"Pre-existing STEP evidence: {name}")
            command(label, [sys.executable, script], wd)
            for name in names:
                evidence[name] = check_step(wd / f"{name}.step", spans[name])
        return evidence

    def compile_action(command):
        evidence = {}
        for wd, stem in ((build, "Build_DVXT_DETAILED_01_LOD1"), (scene, "BuildSubseaSceneCOMSOL")):
            target = wd / f"{stem}.class"
            if target.exists():
                raise ValueError(f"Pre-existing class: {stem}")
            command(f"compile_{stem}", [compiler, f"{stem}.java"], wd)
            with target.open("rb") as stream:
                if stream.read(4) != b"\xca\xfe\xba\xbe" or target.stat().st_size <= 10:
                    raise ValueError(f"Invalid class output: {stem}")
            evidence[stem] = {"java_sha256": digest(wd / f"{stem}.java"), "class_sha256": digest(target)}
        return evidence

    def batch_action(command):
        mph = scene / "subsea_xmas_tree_scene.mph"
        log_file = scene / "batch.log"
        if any(p.exists() for p in (mph, scene / "batch_out.mph", log_file)):
            raise ValueError("Pre-existing batch evidence")
        cmd = command("comsol_batch", [
            comsol, "batch", "-inputfile", "BuildSubseaSceneCOMSOL.class",
            "-outputfile", "batch_out.mph", "-batchlog", log_file.name,
        ], scene)
        sources = [run / cmd["stdout"], run / cmd["stderr"]]
        if log_file.is_file():
            sources.append(log_file)
        log = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in sources)
        return check_batch(log, units, mph)

    if importlib.util.find_spec("build123d") is None:
        results[step] = {"status": "BLOCKED", "reason": "build123d unavailable"}
    else:
        execute(step, step_action)
    compiler, comsol = shutil.which("comsolcompile"), shutil.which("comsol")
    if compiler:
        execute(compile_java, compile_action)
    else:
        results[compile_java] = {"status": "BLOCKED", "reason": "comsolcompile unavailable"}
    if results[compile_java]["status"] != "PASS":
        results[batch] = {"status": "BLOCKED", "reason": "No verified scene class"}
    elif not comsol:
        results[batch] = {"status": "BLOCKED", "reason": "comsol unavailable"}
    else:
        execute(batch, batch_action)
    return results
