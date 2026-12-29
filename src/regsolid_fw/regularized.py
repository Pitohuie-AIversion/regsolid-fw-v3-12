"""Single-equipment DVXT recipe in millimetres. No inferred mating ports."""

import argparse
import json
import math
from pathlib import Path

from .backends import emit_build123d_script, export_stl_bundle
from .ir import CSGSceneIR, SeabedCutoutIR
from .kernel_csg import ZSlabExactCSG


def check_overlap(rows):
    """Prove connectivity via intersections of conservative inner boxes (mm)."""
    boxes = []
    for _, kind, x, y, z, a, b, c in rows:
        if kind == "Block":
            boxes.append(((x, x + a), (y, y + b), (z, z + c)))
        else:
            r = min(b, c) * math.cos(math.pi / 80) / math.sqrt(2)
            boxes.append(((x - r, x + r), (y - r, y + r), (z, z + a)))
    seen = {0}
    todo = [0]
    while todo:
        current = boxes[todo.pop()]
        for j, other in enumerate(boxes):
            if j not in seen and all(min(u, v) - max(l, k) >= 1 for (l, u), (k, v) in zip(current, other)):
                seen.add(j)
                todo.append(j)
    if len(seen) != len(rows):
        raise ValueError(
            f"Cannot verify 1 mm overlap for {[r[0] for i, r in enumerate(rows) if i not in seen]}"
        )


class RegularizedDVXTAsset:
    def __init__(self, rows):
        if not isinstance(rows, list) or not rows:
            raise ValueError("Expected a nonempty list of primitives")
        self.rows = rows

    def compile_manifold_mesh(self):
        ir = CSGSceneIR("dvxtReg1", "DVXT", "lod1", 0.0, 0.0005, 6.0, [0.0, 0.0, 0.0])
        kernel = ZSlabExactCSG(snap_z=ir.plane_snap_tol_m)
        for i, row in enumerate(self.rows):
            if not isinstance(row, list) or len(row) != 8:
                raise ValueError(f"Row {i} must contain name, type and six numbers")
            label, kind, *dims = row
            if not isinstance(label, str) or not label.isidentifier():
                raise ValueError(f"Invalid label at row {i}")
            if not all(type(t) in (float, int) and math.isfinite(t) for t in dims) or min(dims[3:]) <= 0:
                raise ValueError(f"Invalid dimensions at row {i}")
            x, y, z, a, b, c = (t / 1000 for t in dims)
            name = f"{label}_{i}"
            if kind == "Block":
                box = (x + a / 2, y + b / 2, z + c / 2, a, b, c)
                ir.add_box(name, "core", *box, apply_overlap=False)
                kernel.add_box(*box)
                if z <= 0 < z + c:
                    ir.seabed_cutouts.append(SeabedCutoutIR("rect", box[0], box[1], dict(sx=a, sy=b)))
            elif kind in ("Cylinder", "Cone"):
                if kind == "Cylinder" and b != c:
                    raise ValueError(f"Unequal cylinder radii at row {i}")
                profile = [(z, b), (z + a, c)]
                ir.add_lathe(name, "core", x, y, profile, segments=80)
                # Intersecting tapers use midpoint radii in the slab kernel.
                # Limit radial change to 4 mm per slab, preserving the analytic IR.
                n = max(1, math.ceil(abs(c - b) / 0.004))
                stations = [(z + a * j / n, b + (c - b) * j / n) for j in range(n + 1)]
                kernel.add_lathe_profile(x, y, stations, segments=80)
                if z <= 0 < z + a:
                    ir.seabed_cutouts.append(SeabedCutoutIR("circle", x, y, dict(r=b - z * (c - b) / a)))
            else:
                raise ValueError(f"Unknown primitive at row {i}")
        check_overlap(self.rows)
        ir.overlap_margin_m = 0.001
        return (*kernel.build_manifold(), ir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-feature-mm", type=float, default=35.0)
    parser.add_argument("--step", action="store_true", help="Export and re-import STEP with Gmsh OCC")
    parser.add_argument("--reference-step", type=Path, help="Compare the export with an existing STEP")
    args = parser.parse_args()
    if not math.isfinite(args.min_feature_mm) or args.min_feature_mm <= 0:
        parser.error("Expected a positive finite minimum feature")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use an empty output directory")
    asset = RegularizedDVXTAsset(json.loads(args.recipe.read_text(encoding="utf-8")))
    v, f, ir = asset.compile_manifold_mesh()
    result = export_stl_bundle(
        str(args.out), v, f, ir, strict=False, min_feature_threshold_m=args.min_feature_mm / 1000
    )
    print(json.dumps(result["validation"], indent=2))
    if not result["validation"]["passed_all_gates"]:
        raise SystemExit(2)
    (args.out / "dvxtreg1_lod1_step.py").write_text(emit_build123d_script(ir), encoding="utf-8")
    if args.step or args.reference_step:
        from .backends.regularized_occ import export_step

        export_step(ir, args.out, args.reference_step)


if __name__ == "__main__":
    main()
