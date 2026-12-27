"""
Watertight 2-Manifold Binary STL + Validation Manifest Exporter with Gatekeeper Blocking (`P1-09`, `P2-06`).

Guarantees:
1. `validate_compiled_ir` executes BEFORE writing formal deliverable `.stl` / `_ir.json` files.
2. Failed validation produces only a diagnostic. `strict=True` raises after writing the report.
   `strict=False` returns it with empty deliverable paths.
3. JSON reports store strictly relative file paths (`P2-06`), never leaking host absolute paths.
"""
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Dict, Any
import numpy as np

from ..ir import CSGSceneIR, sanitize_file_stem
from ..kernel_manifold import audit_manifold, write_binary_stl
from ..validator import validate_compiled_ir


def export_stl_bundle(
    out_dir: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    ir: CSGSceneIR,
    strict: bool = True,
    min_feature_threshold_m: float = 0.035,
) -> Dict[str, Any]:
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    stem = f"{sanitize_file_stem(ir.asset_id)}_{sanitize_file_stem(ir.lod)}"

    report = validate_compiled_ir(vertices, faces, ir, min_feature_threshold_m=min_feature_threshold_m)
    if report.get("passed_all_gates") is True:
        from ..importer import read_stl
        with TemporaryDirectory(dir=out_p, prefix=".single-") as stage:
            staged = Path(stage) / f"{stem}.stl"
            write_binary_stl(str(staged), vertices, faces, header_text=f"regsolid:{ir.asset_id}:{ir.lod}")
            try:
                rv, rf = read_stl(str(staged))
                topo = audit_manifold(rv, rf)
                report["stl_readback"] = topo
                if not topo["is_2manifold"] or topo["shell_count"] != 1 or len(rf) != len(faces):
                    raise ValueError("Binary STL readback failed single-shell topology")
            except (ValueError, IndexError, OSError) as exc:
                report["passed_all_gates"] = False
                report["stl_readback_error"] = str(exc)
            else:
                staged.replace(out_p / staged.name)
    if report.get("passed_all_gates") is not True:
        diag_dir = out_p / "_diagnostics_failed"
        diag_dir.mkdir(parents=True, exist_ok=True)
        diag_path = diag_dir / f"{stem}_failed_validation.json"
        report["relative_files"] = {"validation_json": diag_path.relative_to(out_p).as_posix()}
        diag_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        if strict:
            raise ValueError(
                f"Export blocked for '{ir.asset_id}' ({ir.lod}): failed geometry validation gate(s); "
                f"diagnostic written to '_diagnostics_failed/{diag_path.name}'"
            )
        return {
            "stl_path": None, "ir_path": None, "relative_stl_path": None,
            "validation_path": str(diag_path), "validation": report,
        }

    report["relative_files"] = {
        "stl": f"{stem}.stl",
        "ir_json": f"{stem}_ir.json",
        "validation_json": f"{stem}_validation.json",
    }
    stl_path = out_p / f"{stem}.stl"
    ir_path = out_p / f"{stem}_ir.json"
    rep_path = out_p / f"{stem}_validation.json"

    ir_path.write_text(json.dumps(ir.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "stl_path": str(stl_path),
        "ir_path": str(ir_path),
        "validation_path": str(rep_path),
        "relative_stl_path": f"{stem}.stl",
        "validation": report,
    }
