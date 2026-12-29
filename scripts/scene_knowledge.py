"""Offline checks and lookup for the repository's subsea knowledge base (standard library)."""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DATA = DOCS / "knowledge"
STEM = "subsea_scene_atlas_zh"
STATUS = {"asset": "几何示例", "proxy": "局部简化", "concept": "概念参考"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"Duplicate key: {key}")
        obj[key] = value
    return obj


def file_path(key):
    path = (ROOT / key).resolve()
    require(path.is_relative_to(ROOT) and path.is_file(), f"Missing or external file: {key}")
    return path


def digest(path):
    data = path.read_bytes()
    if path.suffix not in (".pdf", ".png"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def read_table(key, identity, prefix, separator, families):
    rows = {}
    with file_path(key).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        for row in reader:
            require(None not in row and all(v and v.strip() for v in row.values()), f"Invalid row: {key}")
            uid = row[identity]
            require(re.fullmatch(prefix + "-[0-9]{3}", uid) and uid not in rows, f"Invalid ID: {uid}")
            models = row["comsol_model_family"].split(separator)
            require(set(models) <= families.keys(), f"Unknown model family: {uid}")
            rows[uid] = row
    require(rows, f"Empty catalog: {key}")
    return rows


def check_snapshot(key, entry):
    config = file_path(key)
    cfg = json.loads(config.read_bytes())
    recipe = (config.parent / cfg["tree_recipe_mm"]).resolve()
    require(recipe.is_relative_to(ROOT) and cfg["units"] == "m", f"Invalid recipe or units: {key}")
    require(digest(config) == entry["config_sha256"], f"Configuration changed: {key}")
    require(digest(recipe) == entry["recipe_sha256"], f"Recipe changed: {key}")
    require(re.fullmatch("[0-9a-f]{64}", entry["step_sha256"]), f"Invalid STEP hash: {key}")
    units, routes = entry["units"], entry["routes"]
    wells = []
    for name, (kind, x, y, z, yaw) in units.items():
        require(kind in {"DVXT", "MANIFOLD", "UTA", "PLEM", "WELLHEAD"}, f"Unknown unit: {name}")
        require(all(math.isfinite(n) for n in (x, y, z, yaw)), f"Non-finite pose: {name}")
        if kind == "DVXT":
            wells.append(name)
    require(len(wells) == cfg.get("well_count", len(cfg.get("wells_xy", [])) or 4), f"Well count: {key}")
    for i, xy in enumerate(cfg.get("wells_xy", []), 1):
        pose = units[f"XT-{i:03d}"]
        require(pose[1:3] == xy, f"Well position: {key}")
        if "well_yaw_deg" in cfg:
            require(pose[4] == cfg["well_yaw_deg"][i - 1], f"Well yaw: {key}")
    for item in cfg.get("equipment", []):
        pose = units[item["id"]]
        require(pose[:3] == [item["kind"], *item["xy"]] and pose[4] == item.get("yaw_deg", 0),
                f"Equipment position: {key}")
    dynamic = {"wells_xy", "well_count", "well_yaw_deg", "tree_ports_xyz", "equipment",
               "connections", "auto_connect", "connect_services", "clearance_m", "keepouts_xy"}
    legacy = dynamic.isdisjoint(cfg)
    # Only cluster._four_well_routes truncates two incoming UTA cables at the field boundary.
    boundary = {"I-S", "I-N"} if legacy else set()
    used = {"BED", *units}
    owners = []
    for rid, kind, start, end in routes:
        require(rid not in used and kind in {"jumper", "flowline", "control"}, f"Route ID/kind: {rid}")
        used.add(rid)
        require(start in units and start != end, f"Endpoint: {rid}")
        if end is None:
            require(rid in boundary and kind == "control" and start == "UTA" and units[start][0] == "UTA",
                    f"Invalid boundary route: {rid}")
            boundary.remove(rid)
        else:
            require(end in units, f"Endpoint: {rid}")
        owners.extend(x for x in (start, end) if x is not None)
    require(not boundary, f"Missing boundary routes: {sorted(boundary)}")
    paths = entry.get("paths_xyz_m")
    require(isinstance(paths, dict) and paths.keys() == {r[0] for r in routes}, f"Route paths: {key}")
    for rid, points in paths.items():
        require(isinstance(points, list) and len(points) >= 2, f"Missing path points: {rid}")
        for point in points:
            require(
                isinstance(point, list) and len(point) == 3
                and all(type(v) in (int, float) and math.isfinite(v) for v in point),
                f"Invalid path point: {rid}",
            )
    count = len(routes)
    require(set(wells) <= set(owners), f"Unconnected tree: {key}")
    require(len(owners) == entry["ports_checked"], f"Port count: {key}")
    require(len(used) == entry["step_solids"], f"Solid count: {key}")
    require(math.comb(count, 2) == entry["checked_route_pairs"], f"Pair count: {key}")
    require(entry["route_route_contacts"] == [], f"Unexpected route contacts: {key}")
    gap = 0.0 if legacy else cfg.get("clearance_m", 0.06)
    require(gap == entry["required_route_clearance_m"], f"Clearance setting: {key}")
    return cfg


def validate(data, snapshots, modules, scenarios):
    date.fromisoformat(data["reviewed_on"])
    require(re.fullmatch(r"\d+\.\d+\.\d+", data["version"]), "Bad knowledge version")
    require(modules.keys() == data["modules"].keys(), "Module crosswalk differs from CSV")
    require(scenarios.keys() == data["scenario_modules"].keys(), "Scenario crosswalk differs from CSV")
    require(snapshots.keys() == data["examples"].keys(), "Missing or orphaned snapshot")
    for uid, refs in data["scenario_modules"].items():
        require(refs and set(refs) <= modules.keys() and len(set(refs)) == len(refs), f"Module links: {uid}")
    for uid, source in data["sources"].items():
        url = urlsplit(source["url"])
        require(url.scheme == "https" and url.hostname and source["title"] and source["note"], f"Source: {uid}")
    for row in [*data["modules"].values(), *data["networks"], *data["layouts"], *data["projects"]]:
        require(row["refs"] and set(row["refs"]) <= data["sources"].keys(), f"Source links: {row['name']}")
    for group in ("projects", "layouts"):
        require(len({r["id"] for r in data[group]}) == len(data[group]), f"Duplicate ID: {group}")
    layouts = {layout["id"] for layout in data["layouts"]}
    for row in [*data["projects"], *data["examples"].values()]:
        require(row["layout"] in layouts, f"Layout: {row['name']}")
    for uid, row in data["modules"].items():
        require(row["status"] in STATUS, f"Unknown geometry status: {uid}")
        require(bool(row["configs"]) == (row["status"] != "concept"), f"Geometry evidence: {uid}")
        for key in row["configs"]:
            json.loads(file_path(key).read_bytes())
    for key, row in data["scene_configs"].items():
        spec = json.loads(file_path(key).read_bytes())
        require(spec["units"] and spec["pipelines"], f"Empty scene: {key}")
        require(row["negative"] == any(p.get("connection_mode") == "reserved_layout"
                                       for p in spec["pipelines"]), f"Fixture classification: {key}")
    for key, row in data["examples"].items():
        require(row["scenario"] in scenarios, f"Unknown scenario: {key}")
        check_snapshot(key, snapshots[key])
        if "image" in row:
            with file_path(row["image"]).open("rb") as image:
                require(image.read(8) == b"\x89PNG\r\n\x1a\n", f"Invalid PNG: {key}")


def load():
    data, snapshots = [
        json.loads((DATA / name).read_bytes(), object_pairs_hook=unique)
        for name in ("atlas.json", "cluster_snapshots.json")
    ]
    modules = read_table(data["catalogs"]["modules"], "module_id", "MOD", ",", data["families"])
    scenarios = read_table(data["catalogs"]["scenarios"], "scenario_id", "SCN", "+", data["families"])
    validate(data, snapshots, modules, scenarios)
    return data, snapshots, modules, scenarios


def lookup(data, snapshots, modules, scenarios, query):
    """Match a record's own values and return its direct cross-references."""
    def matches(record):
        return any(query.casefold() in str(value).casefold() for value in record.values())

    for uid, row in modules.items():
        record = {**row, **data["modules"][uid]}
        if matches(record):
            yield {**record, "scenarios": [s for s, ids in data["scenario_modules"].items() if uid in ids]}
    for uid, row in scenarios.items():
        if matches(row):
            yield {**row, "modules": data["scenario_modules"][uid],
                   "examples": [k for k, r in data["examples"].items() if r["scenario"] == uid]}
    for key, row in data["examples"].items():
        snap = snapshots[key]
        if matches({"config": key, "name": row["name"], "units": snap["units"], "routes": snap["routes"]}):
            yield {"config": key, **row, **snap}
    for row in [*data["projects"], *data["layouts"], *data["networks"],
                *({"config": k, **v} for k, v in data["scene_configs"].items()),
                *({"id": k, **v} for k, v in data["sources"].items())]:
        if matches(row):
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--find", help="Print matching records as JSON (ID, term or config name)")
    args = parser.parse_args()
    try:
        bundle = load()
        data, snapshots, modules, scenarios = bundle
        if args.find:
            if not sys.stdout.isatty():
                sys.stdout.reconfigure(encoding="utf-8")
            print(json.dumps(list(lookup(*bundle, args.find)), indent=2, ensure_ascii=False))
        else:
            print(f"OK: {len(modules)} modules, {len(scenarios)} scenarios, {len(snapshots)} clusters, "
                  f"{len(data['scene_configs'])} fixtures, {len(data['sources'])} sources")
    except (KeyError, ValueError, OSError, TypeError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
