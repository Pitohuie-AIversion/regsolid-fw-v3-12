"""Emit standalone build123d scripts. The input IR is in metres, OCCT uses mm."""
import json

from ..ir import CSGSceneIR, sanitize_file_stem


# Identical construction and evidence checks in both standalone scripts. This
# source is embedded verbatim so the target machine does not need regsolid_fw.
STEP_RUNTIME_SOURCE = r'''
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from build123d import Align, Box, Cone, Cylinder, Location, Rotation, M, export_step, import_step

UNIT_SCALE_M_TO_OCCT_MM = float(M)
if UNIT_SCALE_M_TO_OCCT_MM != 1000.0:
    raise RuntimeError("Expected build123d.M to equal 1000 OCCT millimetres")

# Proposed numerical exchange tolerances. Confirm against project requirements.
BBOX_TOL_M = 1e-3
VOLUME_REL_TOL = 1e-5


def shape_metrics(shape):
    valid = shape.is_valid
    if not (valid() if callable(valid) else valid):
        raise RuntimeError("Invalid OpenCASCADE shape")
    S = UNIT_SCALE_M_TO_OCCT_MM
    volumes = [float(s.volume) / S**3 for s in shape.solids()]
    if not volumes or any(not math.isfinite(v) or v <= 0 for v in volumes):
        raise RuntimeError("Expected nonempty solids with finite positive volumes")
    bb = shape.bounding_box()
    lo = [float(x) / S for x in (bb.min.X, bb.min.Y, bb.min.Z)]
    hi = [float(x) / S for x in (bb.max.X, bb.max.Y, bb.max.Z)]
    spans = [b - a for a, b in zip(lo, hi)]
    if any(not math.isfinite(x) or x <= 0 for x in spans):
        raise RuntimeError("Nonfinite or degenerate bounding box")
    return dict(solid_count=len(volumes), volume_m3=math.fsum(volumes),
                bbox_min_xyz_m=lo, bbox_max_xyz_m=hi, spans_xyz_m=spans)


def ir_bounds_m(ir_dict):
    # Compute independently of the build123d unit conversion and unions.
    low = [math.inf] * 3
    high = [-math.inf] * 3
    for primitive in ir_dict["primitives"]:
        p = primitive["params"]
        yaw = math.radians(p.get("yaw_deg", 0.0))
        c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
        if primitive["kind"] == "box":
            dx = (p["sx"] * c + p["sy"] * s) / 2
            dy = (p["sx"] * s + p["sy"] * c) / 2
            z0, z1 = p["cz"] - p["sz"] / 2, p["cz"] + p["sz"] / 2
        elif primitive["kind"] == "horiz_cyl":
            r, h = p["radius_m"], p["length_m"] / 2
            dx, dy = h * c + r * s, h * s + r * c
            z0, z1 = p["cz"] - r, p["cz"] + r
        elif primitive["kind"] == "lathe":
            z, r = zip(*p["profile_zr"])
            dx = dy = max(r)
            z0, z1 = min(z), max(z)
        else:
            raise ValueError(f"Unsupported STEP primitive {primitive['kind']!r}")
        low = list(map(min, low, [p["cx"] - dx, p["cy"] - dy, z0]))
        high = list(map(max, high, [p["cx"] + dx, p["cy"] + dy, z1]))
    return low + high


def check_bounds(metrics, expected):
    observed = metrics["bbox_min_xyz_m"] + metrics["bbox_max_xyz_m"]
    error = max(abs(a - b) for a, b in zip(observed, expected))
    if not math.isfinite(error) or error > BBOX_TOL_M:
        raise RuntimeError(f"STEP bbox mismatch in metres: {observed} vs {expected}")
    return error


def build_brep(ir_dict):
    S = UNIT_SCALE_M_TO_OCCT_MM
    solid = None
    for p in ir_dict['primitives']:
        prm = p['params']
        if p['kind'] in ('box', 'horiz_cyl'):
            yaw_deg = float(prm.get('yaw_deg', 0.0))
            loc = Location((prm['cx'] * S, prm['cy'] * S, prm['cz'] * S))
            center = (Align.CENTER, Align.CENTER, Align.CENTER)
            if p['kind'] == 'box':
                part = Box(prm['sx'] * S, prm['sy'] * S, prm['sz'] * S, align=center)
            else:
                part = Rotation(0, 90, 0) * Cylinder(prm['radius_m'] * S, prm['length_m'] * S, align=center)
            part = loc * Rotation(0, 0, yaw_deg) * part
            solid = part if solid is None else (solid + part)
        elif p['kind'] == 'lathe':
            prof = prm['profile_zr']
            for (z_a, r_a), (z_b, r_b) in zip(prof[:-1], prof[1:]):
                h = round(z_b - z_a, 6)
                if h <= 1e-5:
                    continue
                loc = Location((prm['cx'] * S, prm['cy'] * S, z_a * S))
                bottom = (Align.CENTER, Align.CENTER, Align.MIN)
                if abs(r_a - r_b) <= 1e-5:
                    seg = loc * Cylinder(r_a * S, h * S, align=bottom)
                else:
                    seg = loc * Cone(r_a * S, r_b * S, h * S, align=bottom)
                solid = seg if solid is None else (solid + seg)
        else:
            raise ValueError(f"Unsupported STEP primitive {p['kind']!r}")
    if solid is None:
        raise RuntimeError("No STEP solid was built")
    cleaned = solid.clean()
    check_bounds(shape_metrics(cleaned), ir_bounds_m(ir_dict))
    return cleaned


def verify_step_roundtrip(step_path: str, brep_ref) -> dict:
    ref = shape_metrics(brep_ref)
    audit = shape_metrics(import_step(str(step_path)))
    error = check_bounds(audit, ref["bbox_min_xyz_m"] + ref["bbox_max_xyz_m"])
    if audit["solid_count"] != ref["solid_count"]:
        raise RuntimeError("Solid count changed during STEP round trip")
    if not math.isclose(audit["volume_m3"], ref["volume_m3"], rel_tol=VOLUME_REL_TOL):
        raise RuntimeError("Volume changed during STEP round trip")
    digest = hashlib.sha256()
    with open(step_path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1048576), b""):
            digest.update(chunk)
    audit.update(step_path=Path(step_path).name, sha256=digest.hexdigest(),
                 max_bbox_err_m=error, reference_solid_count=ref["solid_count"],
                 reference_volume_m3=ref["volume_m3"],
                 reference_bbox_min_xyz_m=ref["bbox_min_xyz_m"],
                 reference_bbox_max_xyz_m=ref["bbox_max_xyz_m"])
    return audit


def export_verified_step(shape, filename):
    destination = Path(filename)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / destination.name
        if export_step(shape, str(staged)) is False or not staged.is_file() or not staged.stat().st_size:
            raise RuntimeError(f"STEP export failed: {destination.name}")
        audit = verify_step_roundtrip(str(staged), shape)
        evidence = staged.with_suffix(".step.audit.json")
        evidence.write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")
        staged.replace(destination)
        evidence.replace(destination.with_name(destination.name + ".audit.json"))
    print(f"Verified {filename}: {audit['solid_count']} solids, {audit['volume_m3']} m^3")
    return audit
'''


def emit_build123d_script(ir: CSGSceneIR) -> str:
    ir_json = json.dumps(ir.to_dict(), indent=2, allow_nan=False)
    stem = f"{sanitize_file_stem(ir.asset_id)}_{sanitize_file_stem(ir.lod)}"
    lines = [
        "#!/usr/bin/env python3",
        "# Auto-generated by regsolid_fw v3.12 [IR: SI m, build123d: mm]",
        STEP_RUNTIME_SOURCE,
        f"IR_DATA = json.loads({ir_json!r})",
        "",
        "if __name__ == '__main__':",
        "    brep = build_brep(IR_DATA)",
        f"    out_file = {stem + '.step'!r}",
        "    audit = export_verified_step(brep, out_file)",
    ]
    return "\n".join(lines) + "\n"
