"""Optional standalone Gmsh OCC export for regularized DVXT (CAD units mm)."""

import hashlib
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import gmsh

occ = gmsh.model.occ


def _primitive(p):
    q = p.params
    x, y = q["cx"] * 1000, q["cy"] * 1000
    if p.kind == "horiz_cyl":
        yaw = math.radians(q["yaw_deg"])
        dx = q["length_m"] * 1000 * math.cos(yaw)
        dy = q["length_m"] * 1000 * math.sin(yaw)
        return occ.addCylinder(x - dx / 2, y - dy / 2, q["cz"] * 1000, dx, dy, 0, q["radius_m"] * 1000)
    if p.kind == "box" and not q["yaw_deg"]:
        a, b, c = [q[k] * 1000 for k in ("sx", "sy", "sz")]
        return occ.addBox(x - a / 2, y - b / 2, q["cz"] * 1000 - c / 2, a, b, c)
    if p.kind == "lathe":
        (z, r), (top, s) = q["profile_zr"]
        args = (x, y, z * 1000, 0, 0, (top - z) * 1000, r * 1000)
        return occ.addCylinder(*args) if r == s else occ.addCone(*args, s * 1000)
    raise ValueError(f"Unsupported primitive {p.name}")


def _metrics(items):
    occ.synchronize()
    if len(items) != 1 or items[0][0] != 3:
        raise ValueError(f"Expected one solid, received {items}")
    faces = gmsh.model.getBoundary(items, oriented=False)
    volume = occ.getMass(*items[0]) / 1e9
    area = sum(occ.getMass(*f) for f in faces) / 1e6
    if not (volume > 0 and area > 0):
        raise ValueError("Invalid mass properties")
    return dict(
        solids=1,
        faces=len(faces),
        volume_m3=volume,
        area_m2=area,
        bounds_m=[v / 1000 for v in occ.getBoundingBox(*items[0])],
    )


def _new_model():
    gmsh.clear()
    gmsh.model.add("dvxtReg1")


def _difference(a, b):
    _new_model()
    left = occ.importShapes(str(a))
    right = occ.importShapes(str(b))
    result, _ = occ.cut(left, right)
    return sum(abs(occ.getMass(d, t)) for d, t in result if d == 3) / 1e9


def export_step(ir, out, reference=None):
    if gmsh.isInitialized():
        raise RuntimeError("Use a separate process to preserve active Gmsh models")
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "dvxtreg1_lod1.step"
            _new_model()
            parts = [(3, _primitive(p)) for p in ir.primitives]
            merged = occ.fuse(parts[:1], parts[1:])[0] if len(parts) > 1 else parts
            before = _metrics(merged)
            gmsh.write(str(path))
            _new_model()
            after = _metrics(occ.importShapes(str(path)))
            for key in ("area_m2", "volume_m3"):
                if not math.isclose(before[key], after[key], rel_tol=1e-6):
                    raise ValueError(f"STEP roundtrip changed {key}")
            if max(abs(x - y) for x, y in zip(before["bounds_m"], after["bounds_m"])) > 1e-5:
                raise ValueError("STEP roundtrip changed bounds")
            report = dict(
                gmsh=gmsh.__version__,
                original=before,
                readback=after,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            if reference:
                ref = Path(tmp) / "reference.step"
                shutil.copyfile(reference, ref)
                _new_model()
                report.update(
                    reference=_metrics(occ.importShapes(str(ref))),
                    reference_sha256=hashlib.sha256(ref.read_bytes()).hexdigest(),
                    added_m3=_difference(path, ref),
                    missing_m3=_difference(ref, path),
                )
            data = json.dumps(report, indent=2, allow_nan=False)
            shutil.copyfile(path, out / path.name)
            (out / "step_audit.json").write_text(data, encoding="utf-8")
    finally:
        gmsh.finalize()
