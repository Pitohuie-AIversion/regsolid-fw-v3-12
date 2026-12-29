"""Render an existing build-cluster bundle, including on non-ASCII Windows paths."""

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def _records(triangles):
    """Ignore material grouping and first corner, retaining winding and duplicates."""
    xyz = np.array(triangles, dtype="<f4", order="C", copy=True)
    xyz[xyz == 0] = 0  # Normalize signed zeros.
    first = np.lexsort((xyz[:, :, 2], xyz[:, :, 1], xyz[:, :, 0]), axis=1)[:, 0]
    ordered = xyz[np.arange(len(xyz))[:, None], (first[:, None] + np.arange(3)) % 3]
    return np.sort(ordered.reshape(-1, 9).view("V36").ravel())


def verify_glb(stage, parts):
    """Read back this renderer's uncompressed, world-coordinate GLB."""
    buf = (stage / "cluster.glb").read_bytes()
    magic, version, size, n, tag = struct.unpack_from("<4sIII4s", buf)
    if (magic, version, size, tag) != (b"glTF", 2, len(buf), b"JSON") or buf[24 + n : 28 + n] != b"BIN\0":
        raise ValueError("Invalid GLB header")
    gltf = json.loads(buf[20 : 20 + n])
    data = memoryview(buf)[28 + n :]

    def values(key):
        a = gltf["accessors"][key]
        view = gltf["bufferViews"][a["bufferView"]]
        if "byteStride" in view or "sparse" in a or view["buffer"] != 0:
            raise ValueError("Unexpected GLB accessor layout")
        offset = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        code = {5126: "<f4", 5123: "<u2", 5125: "<u4", 5121: "u1"}[a["componentType"]]
        count = a["count"] * {"VEC3": 3, "SCALAR": 1}[a["type"]]
        return np.frombuffer(data, dtype=code, offset=offset, count=count)

    nodes = gltf["nodes"]
    if {node["name"] for node in nodes} != set(parts) or len(nodes) != len(parts):
        raise ValueError("GLB inventory differs from the scene")
    checked = {}
    for node in nodes:
        name = node["name"]
        if {"translation", "scale", "matrix", "rotation", "children"}.intersection(node):
            raise ValueError("Unexpected GLB transform for " + name)
        triangles = []
        for prim in gltf["meshes"][node["mesh"]]["primitives"]:
            if prim.get("mode", 4) != 4:
                raise ValueError("Non-triangle GLB primitive for " + name)
            xyz = values(prim["attributes"]["POSITION"]).reshape(-1, 3)
            xyz = xyz[:, [0, 2, 1]] * [1.0, -1.0, 1.0]  # glTF Y-up to scene Z-up
            triangles.append(xyz[values(prim["indices"])].reshape(-1, 3, 3))
        stl = np.fromfile(
            stage / parts[name]["file"],
            offset=84,
            dtype=[("normal", "<3f4"), ("v", "<f4", (3, 3)), ("attr", "<u2")],
        )
        if not np.array_equal(_records(np.concatenate(triangles)), _records(stl["v"])):
            raise ValueError("GLB coordinates or triangle winding changed for " + name)
        checked[name] = len(stl)
    report = {
        "status": "PASS",
        "sha256": hashlib.sha256(buf).hexdigest(),
        "scope": "GLB and source STL float32 triangle coordinates and winding after axis conversion",
        "triangles": sum(checked.values()),
        "per_component": checked,
    }
    (stage / "glb_readback.json").write_text(json.dumps(report, indent=2), encoding="utf8")


def render(bundle, blender, temp_root=None):
    bundle = bundle.resolve()
    with TemporaryDirectory(prefix="regsolid-", dir=temp_root) as tmp:
        stage = Path(tmp).resolve()
        renderer = Path(__file__).with_name("cluster_demo.py")
        shutil.copyfile(renderer, stage / renderer.name)
        for filename in ("audit.json", "cluster_ir.json"):
            shutil.copyfile(bundle / filename, stage / filename)
        parts = json.loads((stage / "audit.json").read_text(encoding="utf8"))["components"]
        for name, part in parts.items():
            filename = part["file"]
            if Path(filename).name != filename or filename != name + ".stl":
                raise ValueError(f"Invalid STL filename for {name}")
            shutil.copyfile(bundle / filename, stage / filename)
        subprocess.run(
            [blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", renderer.name, "--", "."],
            cwd=stage,
            check=True,
        )
        proof = json.loads((stage / "render_audit.json").read_text(encoding="utf8"))
        if proof["status"] != "complete" or not proof["triangles_unchanged"]:
            raise ValueError("Incomplete STL comparison")
        verify_glb(stage, parts)
        for name, part in parts.items():
            if (
                hashlib.sha256((bundle / part["file"]).read_bytes()).hexdigest()
                != (proof["components"][name]["file_sha256"])
            ):
                raise ValueError(f"Source changed while rendering {name}")
        for filename in (
            "overview.png",
            "detail.png",
            "plan.png",
            "cluster.blend",
            "cluster.glb",
            "glb_readback.json",
            "render_audit.json",
        ):
            shutil.copyfile(stage / filename, bundle / filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--blender", default="blender", help="Blender executable name or full path")
    parser.add_argument("--temp-root", type=Path, help="Optional ASCII-only working directory")
    args = parser.parse_args()
    render(args.bundle, args.blender, args.temp_root)
