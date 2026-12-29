"""Update one knowledge entry from the files of an audited build-cluster run."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "docs/knowledge/cluster_snapshots.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_input(path):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return json.loads(data), hashlib.sha256(data).hexdigest()


def check_recipe(recipe, tree):
    # The bundle stores the compiled primitives in metres, rounded by CSGSceneIR.
    require(tree["asset_kind"] == "DVXT" and recipe, "Missing DVXT recipe")
    for n, (row, primitive) in enumerate(zip(recipe, tree["primitives"], strict=True)):
        label, kind, *dims = row
        x, y, z, a, b, c = (value / 1000 for value in dims)
        if kind == "Block":
            shape = "box"
            params = dict(cx=x + a / 2, cy=y + b / 2, cz=z + c / 2, sx=a, sy=b, sz=c, yaw_deg=0)
            params = {k: round(v, 6) for k, v in params.items()}
        else:
            require(kind == "Cone" or (kind == "Cylinder" and b == c), f"Invalid recipe row {n}")
            shape = "lathe"
            profile = [[round(z, 6), round(b, 6)], [round(z + a, 6), round(c, 6)]]
            params = dict(cx=round(x, 6), cy=round(y, 6), profile_zr=profile, segments=80)
        require(
            (primitive["name"], primitive["kind"], primitive["params"]) == (f"{label}_{n}", shape, params),
            f"Recipe and tree IR disagree at row {n}",
        )


def check_files(bundle, audit, names):
    require(len(names) == audit["step_solids"], "Wrong STEP solid count")
    require(math.comb(len(names), 2) == audit["pairs_checked"], "Wrong solid pair count")
    require(set(audit["components"]) == names, "Component list mismatch")
    step = hashlib.sha256((bundle / "cluster.step").read_bytes()).hexdigest()
    require(step == audit.get("step_sha256"), "STEP hash absent or changed")
    for name, part in audit["components"].items():
        require(re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,63}", name), f"Invalid component ID {name}")
        require(part["file"] == name + ".stl", f"STL name mismatch for {name}")
        digest = hashlib.sha256((bundle / part["file"]).read_bytes()).hexdigest()
        require(digest == part["sha256"], f"STL hash mismatch for {name}")
        topo = part["topology"]
        require(
            topo["is_2manifold"] is True and topo["shell_count"] == 1 and not topo["inverted_shells"],
            f"Invalid topology for {name}",
        )


def snapshot(config, bundle):
    cfg, config_hash = read_input(config)
    audit = json.loads((bundle / "audit.json").read_bytes())
    ir = json.loads((bundle / "cluster_ir.json").read_bytes())
    require(cfg["units"] == "m" and cfg == audit["config"], "Configuration and audit disagree")
    recipe, recipe_hash = read_input(config.parent / cfg["tree_recipe_mm"])
    check_recipe(recipe, ir["tree_ir"])

    trees = ir["placements_xy_yaw_deg"]
    heights = ir["base_z_m"]
    require(len(trees) == audit["well_count"] == cfg.get("well_count", len(trees)), "Well count mismatch")
    if "wells_xy" in cfg:
        require([pose[:2] for pose in trees.values()] == cfg["wells_xy"], "Well coordinates mismatch")
    if "well_yaw_deg" in cfg:
        require([pose[2] for pose in trees.values()] == cfg["well_yaw_deg"], "Well yaw mismatch")
    units = {k: ["DVXT", x, y, heights[k], yaw] for k, (x, y, yaw) in trees.items()}
    for name, item in ir["equipment"].items():
        kind = item["ir"]["asset_kind"]
        require(kind in {"MANIFOLD", "PLEM", "UTA", "WELLHEAD"}, f"Unknown kind {kind}")
        require(name not in units and name == item["ir"]["asset_id"], f"Equipment ID mismatch for {name}")
        x, y, z = item["origin"]
        units[name] = [kind, x, y, z, item["yaw_deg"]]
    require({k: v[3] for k, v in units.items()} == heights == audit["base_z_m"], "Elevation mismatch")
    for device in cfg.get("equipment", []):
        pose = units[device["id"]]
        require(
            pose[:3] == [device["kind"], *device["xy"]] and pose[4] == device.get("yaw_deg", 0),
            f"Wrong equipment pose for {device['id']}",
        )

    routes = []
    paths = {}
    names = {"BED", *units}
    expected = {frozenset(("BED", name)) for name in units}
    ports = {p["port_id"]: p for p in ir["ports"]}
    require(len(ports) == len(ir["ports"]) == audit["ports_checked"], "Port count mismatch")
    for line in ir["routes"]:
        name, kind = line["name"], line["kind"]
        start, end = line["owners"]
        require(name not in names and start != end, f"Invalid route {name}")
        require(kind in {"jumper", "flowline", "control"}, f"Unknown route kind {kind}")
        require(all(line[k] == cfg[kind][k] for k in ("radius", "bend")), f"Invalid dimensions for {name}")
        points = line["points"]
        require(isinstance(points, list) and len(points) >= 2, f"Missing route points for {name}")
        for point in points:
            require(
                isinstance(point, list)
                and len(point) == 3
                and all(type(v) in (int, float) and math.isfinite(v) for v in point),
                f"Invalid XYZ point for {name}",
            )
        paths[name] = points
        names.add(name)
        routes.append([name, kind, start, end])
        for owner, index in ((start, 0), (end, -1)):
            if owner is None:  # The two incoming control cables terminate at the scene boundary.
                continue
            port = ports.pop(f"{name}@{owner}")
            require(
                owner in units and port["owner_unit_id"] == owner and port["port_kind"] == kind,
                f"Port ownership mismatch for {name}",
            )
            require(
                math.dist(port["face_center_xyz_m"], points[index]) < 1e-9,
                f"Port position mismatch for {name}",
            )
            expected.add(frozenset((name, owner)))
    require(not ports and len(routes) == audit["route_count"], "Unmatched port or route count")
    require(math.comb(len(routes), 2) == audit["checked_route_pairs"], "Wrong route pair count")
    require(audit["route_collision_free"] is True and audit["route_route_contacts"] == [], "Route contact")
    require(expected == set(map(frozenset, audit["contacts"])), "Unexpected or missing contacts")
    # Only the legacy mirrored layout has runs terminating on the field boundary.
    default_gap = 0.0 if any(None in r[2:] for r in routes) else 0.06
    require(audit["required_route_clearance_m"] == cfg.get("clearance_m", default_gap), "Wrong clearance")
    check_files(bundle, audit, names)
    fields = (
        "step_sha256",
        "step_solids",
        "ports_checked",
        "checked_route_pairs",
        "required_route_clearance_m",
        "route_route_contacts",
    )
    return {
        "config_sha256": config_hash,
        "recipe_sha256": recipe_hash,
        **{key: audit[key] for key in fields},
        "units": units,
        "routes": routes,
        "paths_xyz_m": paths,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    try:
        key = args.config.resolve().relative_to(ROOT).as_posix()
        entries = json.loads(INDEX.read_bytes()) if INDEX.exists() else {}
        entries[key] = snapshot(args.config, args.bundle)
        data = json.dumps(entries, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        # Keep each innermost array (a pose, route tuple or XYZ point) on one line.
        data = re.sub(r"\[\n[^\[\]]+\]", lambda m: json.dumps(json.loads(m[0])), data)
        INDEX.parent.mkdir(parents=True, exist_ok=True)
        temporary = INDEX.with_suffix(".json.tmp")
        temporary.write_text(data + "\n", encoding="utf8", newline="\n")
        temporary.replace(INDEX)
        print(f"Updated {key}")
    except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
