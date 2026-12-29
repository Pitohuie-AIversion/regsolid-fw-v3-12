"""Parameterized subsea fields with audited external tie-ins. IR in metres, OCC in millimetres."""

import hashlib
import json
import math
import shutil
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import gmsh
import numpy as np

from .backends.regularized_occ import _primitive, occ
from .cluster_network import Route, place, route_network, vector
from .cluster_routing import choose_axis_route as choose_axis_route
from .cluster_terrain import ClusterTerrain
from .importer import read_stl
from .ir import CSGSceneIR, SemanticPortSpec
from .kernel_manifold import audit_manifold, write_binary_stl
from .regularized import RegularizedDVXTAsset


class Equipment(CSGSceneIR):
    def __init__(self, name, kind):
        super().__init__(name, kind, "lod1", 0, 0.0005, 6, [0] * 3)

    def block(self, tag, x, y, z, w, d, h):
        self.add_box(tag + str(len(self.primitives)), tag, x, y, z, w, d, h, apply_overlap=False)

    def post(self, tag, x, y, lo, hi, r):
        self.add_lathe(tag + str(len(self.primitives)), tag, x, y, [(lo, r), (hi, r)])

    def header(self, x1, x2, y, z, r):
        self.add_horiz_cylinder(
            "header" + str(len(self.primitives)), "header", (x1 + x2) / 2, y, z, x2 - x1, r
        )

    def skid(self, w, d):
        self.block("base", 0, 0, 0.10, w, d, 0.20)
        for s in (-1, 1):
            self.block("rim", 0, s * (d / 2 - 0.10), 0.22, w, 0.16, 0.13)
            self.block("rim", s * (w / 2 - 0.10), 0, 0.22, 0.16, d, 0.13)


def manifold(size):
    w, d, h = size
    if w < 5 or d < 3.6 or h < 2.55:
        raise ValueError("Manifold frame too small for valve bank")
    a, b = w / 2 - 0.25, d / 2 - 0.25
    m = Equipment("MAN", "MANIFOLD")
    m.skid(w, d)
    for s in (-1, 1):
        for x in (-a, 0, a):
            m.block("post", x, s * b, h / 2, 0.15, 0.15, h - 0.22)
        for z in (0.44, h - 0.12):
            m.block("rail", 0, s * b, z, 2 * a + 0.15, 0.15, 0.16)
        m.header(-a, a + 0.33, s * 0.46, 0.89, 0.205)
        for x in (-1.2, 1.2):
            m.block("valve", x, s * 0.46, 0.82, 0.66, 0.60, 1.36)
            m.post("stem", x, s * 0.46, 1.45, 1.98, 0.23)
            m.post("cap", x, s * 0.46, 1.85, 2.22, 0.31)
            m.post("tip", x, s * 0.46, 2.19, 2.34, 0.14)
            m.add_horiz_cylinder(
                "branch" + str(len(m.primitives)), "branch", x, s * 0.93, 1.16, 0.81, 0.145, 90
            )
            lo, hi = sorted((x, math.copysign(a + 0.33, x)))
            m.header(lo, hi, s * 1.17, 1.16, 0.14)
            m.block("socket", math.copysign(1.65, x), s * (b + 0.12), 0.55, 0.32, 0.42, 0.63)
        m.block("inlet", -a, s * 0.23, 0.42, 0.55, 0.25, 0.54)
    for x in (-a, 0, a):
        m.block("cross", x, 0, h - 0.12, 0.16, 2 * b + 0.12, 0.15)
    for x in np.linspace(-a + 0.14, a - 0.14, max(15, 1 + math.ceil((2 * a - 0.28) / 0.38))):
        m.block("grate", x, 0, h - 0.035, 0.15, 2 * b + 0.14, 0.07)
    return m


def terminal():
    m = Equipment("PLEM", "PLEM")
    m.skid(3.2, 2.5)
    for s in (-1, 1):
        y = s * 0.46
        m.header(-1.52, 3.48, y, 0.92, 0.17)
        m.block("valve", -0.5, y, 0.77, 0.68, 0.61, 1.21)
        m.post("cap", -0.5, y, 1.29, 1.85, 0.23)
        m.post("body", 0.75, y, 0.17, 1.36, 0.29)
        m.post("lid", 0.75, y, 1.32, 1.52, 0.31)
        for x in (-1.28, 0.13, 1.33, 3.38):
            m.header(x - 0.075, x + 0.075, y, 0.92, 0.26)
        for x in (-1.42, 1.42):
            m.block("post", x, s * 1.05, 1.04, 0.12, 0.12, 1.8)
        m.block("rail", 0, s * 1.05, 1.93, 3, 0.14, 0.14)
    for x in (-1.42, 0, 1.42):
        m.block("cross", x, 0, 1.93, 0.14, 2.1, 0.14)
    return m


def controls():
    m = Equipment("UTA", "UTA")
    m.skid(2.75, 2.14)
    for x in (-0.61, 0.61):
        m.post("pod", x, 0, 0.16, 1.82, 0.39)
        for z in (0.38, 1.28, 1.52):
            m.post("ring", x, 0, z - 0.065, z + 0.065, 0.48)
        for s in (-1, 1):
            m.header(*sorted((x, math.copysign(1.38, x))), s * 0.23, 0.65, 0.088)
    return m


def well(name):
    m = Equipment(name, "WELLHEAD")
    m.skid(1.65, 1.65)
    for lo, hi, r in [
        (0.16, 0.44, 0.42),
        (0.4, 0.63, 0.49),
        (0.6, 1.18, 0.32),
        (1.14, 1.3, 0.41),
        (1.28, 1.44, 0.36),
    ]:
        m.post("hub", 0, 0, lo, hi, r)
    for s in (-1, 1):
        for t in (-1, 1):
            m.post("guide", s * 0.65, t * 0.65, 0.16, 1.13, 0.065)
    return m


def _plan(c):
    if c["units"] != "m":
        raise ValueError("Cluster coordinates must be metres")
    vector(c["seabed_xyz"], 3, "seabed_xyz")
    bed = ClusterTerrain(c)
    legacy = not any(
        k in c
        for k in (
            "wells_xy",
            "well_count",
            "well_yaw_deg",
            "tree_ports_xyz",
            "equipment",
            "connections",
            "auto_connect",
            "connect_services",
            "clearance_m",
            "keepouts_xy",
        )
    )
    units = place(c, bed, legacy)
    if legacy:
        routes = _four_well_routes(c, units, bed)
    else:
        routes = route_network(c, units, bed)
    trees = {u.name: (*u.xy, u.yaw) for u in units.values() if u.kind == "DVXT"}
    return trees, routes, units, bed, legacy


def layout(c):
    """Plan in metres without changing caller-owned coordinates or radii."""
    return _plan(c)[:2]


def _four_well_routes(c, units, bed):
    """Backward-compatible side connections of the mirrored four-tree field."""
    X, Y = c["tree_half_spacing_xy"]
    P, U = c["terminal_x"], c["control_x"]
    a = c["manifold_xyz"][0] / 2 - 0.25
    b = c["manifold_xyz"][1] / 2 - 0.25
    w, d, h = c["seabed_xyz"]
    if not np.isfinite([P, U]).all() or min(X, Y, w, d, h, P, -U) <= 0:
        raise ValueError("Invalid field dimensions")
    routes = []

    def link(name, kind, owners, points):
        q = c[kind]
        # Raise each horizontal terminal stub with its owner. The central
        # span clears the whole seabed, including the two open boundary runs.
        za = units[owners[0]].z
        zb = units[owners[1]].z if owners[1] else None
        level = max(bed.maximum_m, za, zb if zb is not None else za)
        if bed.mode != "flat" and kind != "jumper":
            # The low template can lose a vertical tangent when a nearby
            # ridge rises. Lift that span above both terminal elbows.
            stub = max(points[0][2] + za, points[-1][2] + zb if zb is not None else -math.inf)
            level = max(level, stub + 2 * q["bend"] + 0.05 - points[2][2])
        adjusted = []
        for i, (x, y, z) in enumerate(points):
            offset = za if i < 2 else (zb if zb is not None and i >= len(points) - 2 else level)
            adjusted.append((float(x), float(y), float(z + offset)))
        r = Route(name, kind, q["radius"], q["bend"], adjusted, owners)
        r.validate()
        routes.append(r)

    for t in (-1, 1):
        for s in (-1, 1):
            name = "XT-" + ("E" if s > 0 else "W") + ("N" if t > 0 else "S")
            row = t * Y - s * 0.35
            u = s * (a + 0.33)
            z = c["jumper"]["crest_z"]
            x = s * c["jumper"]["lateral_x"]
            link(
                "J-" + name,
                "jumper",
                ("MAN", name),
                [
                    (u, t * 1.17, 1.16),
                    (u + s * 0.76, t * 1.17, 1.16),
                    (u + s * 0.76, t * 1.17, z),
                    (x, t * 1.17, z),
                    (x, row, z),
                    (s * (X - 1.62), row, z),
                    (s * (X - 1.62), row, 1.015),
                    (s * (X - 0.784), row, 1.015),
                ],
            )
            x = s * 1.65
            y = t * c["control"]["outer_y"]
            z = c["control"]["center_z"]
            end = t * (Y + (0.249 if -s * t > 0 else 0.250))
            link(
                "C-" + name,
                "control",
                ("MAN", name),
                [
                    (x, t * (b + 0.33), 0.55),
                    (x, t * (b + 0.98), 0.55),
                    (x, t * (b + 0.98), z),
                    (x, y, z),
                    (s * X, y, z),
                    (s * X, t * (Y + 1.24), z),
                    (s * X, t * (Y + 1.24), 1.10),
                    (s * X, end, 1.10),
                ],
            )
        suffix = "N" if t > 0 else "S"
        y = t * 0.46
        z = c["flowline"]["center_z"]
        link(
            "F-" + suffix,
            "flowline",
            ("MAN", "PLEM"),
            [
                (a + 0.33, y, 0.89),
                (a + 0.94, y, 0.89),
                (a + 0.94, y, z),
                (P - 2.16, y, z),
                (P - 2.16, y, 0.92),
                (P - 1.52, y, 0.92),
            ],
        )
        y = t * 0.23
        z = c["control"]["center_z"]
        link(
            "U-" + suffix,
            "control",
            ("UTA", "MAN"),
            [
                (U + 1.38, y, 0.65),
                (U + 2.1, y, 0.65),
                (U + 2.1, y, z),
                (-a - 1, y, z),
                (-a - 1, y, 0.53),
                (-a - 0.275, y, 0.53),
            ],
        )
        link(
            "I-" + suffix,
            "control",
            ("UTA", None),
            [(U - 1.38, y, 0.65), (U - 2.1, y, 0.65), (U - 2.1, y, z), (-w / 2 + 0.1, y, z)],
        )
    return routes


def _solid(parts):
    shapes = [(3, p) for p in parts]
    result = occ.fuse(shapes[:1], shapes[1:])[0] if len(parts) > 1 else shapes
    if len(result) != 1 or result[0][0] != 3:
        raise ValueError(f"Expected single fused solid, got {result}")
    return result[0][1]


def _sweep(route):
    # Circular cross-section with tangent quarter-torus bends.
    p = np.array(route.points) * 1000
    r, h = route.radius * 1000, route.bend * 1000
    parts = []
    start = p[0]
    for i in range(1, len(p) - 1):
        u = p[i] - p[i - 1]
        v = p[i + 1] - p[i]
        u = u / np.linalg.norm(u)
        v = v / np.linalg.norm(v)
        end = p[i] - u * h
        parts.append(occ.addCylinder(*start, *(end - start), r))
        disk = occ.addDisk(*end, r, r, zAxis=u.tolist())
        bend = occ.revolve([(2, disk)], *(end + h * v), *np.cross(u, v), math.pi / 2)
        parts.extend(tag for dim, tag in bend if dim == 3)
        start = p[i] + h * v
    parts.append(occ.addCylinder(*start, *(p[-1] - start), r))
    return _solid(parts)


def _check_endpoints(routes, shapes):
    ports = []
    for route in routes:
        for owner, i, j in zip(route.owners, [0, -1], [1, -2]):
            if owner is None:
                continue
            p = np.array(route.points[i]) * 1000
            n = np.array(route.points[j]) - route.points[i]
            n = n / np.linalg.norm(n)
            # Four rim witnesses plus centre, 0.2 mm either side of the face.
            offsets = [np.zeros(3)]
            for axis in np.eye(3):
                if abs(axis @ n) < 1e-7:
                    offsets.extend([axis * route.radius * 950, -axis * route.radius * 950])
            for off in offsets:
                for unit, sign in [(owner, -1), (route.name, 1)]:
                    inside = gmsh.model.isInside(3, shapes[unit], p + off + sign * 0.2 * n)
                    outside = gmsh.model.isInside(3, shapes[unit], p + off - sign * 0.2 * n)
                    if not inside or outside:
                        raise ValueError(
                            f"Port witness failed: {route.name} / {unit} sign={sign} inside={inside} outside={outside} at {p + off}"
                        )
            port = SemanticPortSpec(
                route.name + "@" + owner,
                owner,
                tuple(p / 1000),
                tuple(n),
                tuple(n),
                2 * route.radius,
                route.radius,
                route.kind,
                [route.kind],
                applicable_lod_note="Assumed exterior tie-in, solid envelope only",
            )
            ports.append(asdict(port))
    return ports


def _audit_pairs(shapes, routes, clearance_m=0.0, metrics=None):
    permitted = {frozenset((r.name, o)) for r in routes for o in r.owners if o}
    route_names = {r.name for r in routes}
    permitted.update(
        frozenset((name, "BED")) for name in shapes if name != "BED" and name not in route_names
    )
    overlaps = {}
    boxes = {n: np.array(occ.getBoundingBox(3, t)).reshape(2, 3) for n, t in shapes.items()}
    bed = boxes["BED"]
    contacts = []
    for name, (lo, hi) in boxes.items():
        if name == "BED":
            continue
        if np.any(lo[:2] < bed[0, :2] - 0.001) or np.any(hi[:2] > bed[1, :2] + 0.001):
            raise ValueError("Beyond seabed: " + name)
        if lo[2] < bed[0, 2] - 0.001:
            raise ValueError("Below bottom of seabed: " + name)
    for a, b in combinations(shapes, 2):
        lo = np.maximum(boxes[a][0], boxes[b][0])
        hi = np.minimum(boxes[a][1], boxes[b][1])
        pair = frozenset((a, b))
        pipe_pair = bool(pair & route_names) and pair not in permitted
        required = clearance_m * 1000 if pipe_pair else 0.0
        if np.any(hi < lo - max(required, 0.001)):
            continue
        ta, tb = shapes[a], shapes[b]
        dist = occ.getDistance(3, ta, 3, tb)[0]
        if dist < 0 or not math.isfinite(dist):
            raise ValueError("OCC distance failed")
        if pipe_pair and dist < required - 0.001:
            raise ValueError(f"Insufficient clearance {a} / {b}: {dist} mm < {required} mm")
        if dist > 0.001:
            continue
        if frozenset((a, b)) not in permitted:
            raise ValueError(f"Unexpected contact {a} / {b}")
        common, _ = occ.intersect([(3, ta)], [(3, tb)], removeObject=False, removeTool=False)
        overlap = sum(abs(occ.getMass(d, k)) for d, k in common if d == 3)
        if overlap > 0.001:
            raise ValueError(f"Overlap {a} / {b}: {overlap} mm3")
        if common:
            occ.remove(common, recursive=True)
        overlaps[f"{a} / {b}"] = float(overlap)
        contacts.append([a, b])
    missing = permitted - {frozenset(pair) for pair in contacts}
    if missing:
        raise ValueError(f"Unseated connector: {sorted(missing)}")
    if metrics is not None:
        metrics["contact_overlap_mm3"] = overlaps
        metrics["required_route_clearance_m"] = clearance_m
        metrics["checked_route_pairs"] = math.comb(len(route_names), 2)
    return contacts


def _audit_keepouts(rectangles, routes, shapes, gap):
    """Check the actual swept solids against full-height exclusion zones."""
    checks = []
    for i, (x0, y0, x1, y1) in enumerate(rectangles):
        z = [p[2] for r in routes for p in r.points]
        low, high = min(z) - 1, max(z) + 1
        tag = occ.addBox(
            x0 * 1000, y0 * 1000, low * 1000, (x1 - x0) * 1000, (y1 - y0) * 1000, (high - low) * 1000
        )
        try:
            distances = {r.name: occ.getDistance(3, tag, 3, shapes[r.name])[0] / 1000 for r in routes}
            for name, d in distances.items():
                if not math.isfinite(d) or d <= 1e-6 or d < gap - 1e-6:
                    raise ValueError(f"{name}: keepout {i} clearance {d} m")
            checks.append(distances)
        finally:
            occ.remove([(3, tag)], recursive=True)
    return checks


def _meshes(shapes, stage):
    gmsh.option.setNumber("Mesh.MeshSizeMax", 185)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 24)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.model.mesh.generate(2)
    tags, coords, _ = gmsh.model.mesh.getNodes()
    xyz = np.empty((int(max(tags)) + 1, 3))
    xyz[tags] = coords.reshape(-1, 3) / 1000
    stats = {}
    for name, t in shapes.items():
        faces = gmsh.model.getBoundary([(3, t)], oriented=True)
        # The seafloor pockets share surfaces with the embedded roots.
        # Winding must follow the current volume, not the underlying face.
        rings = []
        for _, s in faces:
            tris = gmsh.model.mesh.getElementsByType(2, abs(s))[1].reshape(-1, 3)
            rings.append(tris[:, ::-1] if s < 0 else tris)
        ids = np.concatenate(rings).ravel()
        used, inv = np.unique(ids, return_inverse=True)
        v, f = xyz[used], inv.reshape(-1, 3)
        path = stage / (name + ".stl")
        write_binary_stl(str(path), v, f)
        v, f = read_stl(str(path))
        report = audit_manifold(v, f)
        if not report["is_2manifold"] or report["shell_count"] != 1 or report["inverted_shells"]:
            raise ValueError(f"{name} STL readback {report}")
        exact = occ.getMass(3, t) * 1e-9
        if abs(report["volume_m3"] - exact) > 0.03 * exact:
            raise ValueError(f"{name} mesh volume differs from CAD by over 3%")
        stats[name] = dict(
            file=path.name,
            topology=report,
            cad_volume_m3=exact,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            triangles_per_cad_face=[len(r) for r in rings],
        )
    return stats


def _assemble(c, recipe, stage):
    trees, routes, units, bed, legacy = _plan(c)
    model = RegularizedDVXTAsset(recipe)
    v, f, ir = model.compile_manifold_mesh()
    topo = audit_manifold(v, f)
    if not topo["is_2manifold"] or topo["shell_count"] != 1:
        raise ValueError("Invalid tree mesh")
    shapes = {}
    irs = {}

    def position(tag, unit):
        if unit.yaw:
            occ.rotate([(3, tag)], 0, 0, 0, 0, 0, 1, math.radians(unit.yaw))
        occ.translate([(3, tag)], *(np.array((*unit.xy, unit.z)) * 1000))
        shapes[unit.name] = tag

    for u in units.values():
        if u.kind == "DVXT":
            continue
        if u.kind == "MANIFOLD":
            asset = manifold(u.size)
        elif u.kind == "WELLHEAD":
            asset = well(u.name)
        else:
            asset = {"PLEM": terminal, "UTA": controls}[u.kind]()
        asset.asset_id = u.name
        for x, length, top in u.rails:
            asset.block("tie_rail", x, 0, top + 0.04, 0.44, length, 0.12)
        if bed.mode != "flat":
            # Extend the original skid under the relief to make one continuous
            # support. BED is cut only by equipment, never by a route.
            base = asset.primitives[0].params
            depth = u.support_depth
            asset.block("foundation", 0, 0, (0.08 - depth) / 2, base["sx"], base["sy"], depth + 0.08)
        position(_solid([_primitive(q) for q in asset.primitives]), u)
        irs[u.name] = dict(origin=[*u.xy, u.z], yaw_deg=u.yaw, ir=asset.to_dict())
    print("Equipment IR ready", flush=True)
    tree = _solid([_primitive(p) for p in ir.primitives])
    for name in trees:
        position(occ.copy([(3, tree)])[0][1], units[name])
    occ.remove([(3, tree)], recursive=True)
    tools = [(3, tag) for tag in shapes.values()]
    cut, _ = occ.cut([(3, bed.solid())], tools, removeTool=False)
    if len(cut) != 1 or cut[0][0] != 3:
        raise ValueError("Invalid seabed after seating equipment")
    shapes["BED"] = cut[0][1]
    for r in routes:
        shapes[r.name] = _sweep(r)
    occ.synchronize()
    print("Checking ports and contacts", flush=True)
    ports = _check_endpoints(routes, shapes)
    checks = {}
    gap = 0.0 if legacy else c.get("clearance_m", 0.06)
    contacts = _audit_pairs(shapes, routes, gap, checks)
    checks["keepout_clearances_m"] = _audit_keepouts(c.get("keepouts_xy", []), routes, shapes, gap)
    occ.synchronize()
    expected_solids = {(3, tag) for tag in shapes.values()}
    if set(gmsh.model.getEntities(3)) != expected_solids:
        raise ValueError("Unexpected change in OCC solids after contact audit")
    print("Meshing", flush=True)
    step = stage / "cluster.step"
    gmsh.write(str(step))
    stats = _meshes(shapes, stage)
    smooth = None
    if bed.mode == "undulating":
        # Keep the old standalone filename as a byte-identical convenience
        # copy. Rendering and COMSOL both consume the audited seated BED.
        shutil.copyfile(stage / "BED.stl", stage / "BED_smooth.stl")
        smooth = dict(file="BED_smooth.stl", resolution=bed.resolution, topology=stats["BED"]["topology"])
    gmsh.clear()
    gmsh.model.add("readback")
    actual = occ.importShapes(str(step))
    volumes = sorted(occ.getMass(d, t) * 1e-9 for d, t in actual if d == 3)
    expected = sorted(a["cad_volume_m3"] for a in stats.values())
    if len(actual) != len(expected) or not np.allclose(volumes, expected, rtol=1e-6, atol=1e-9):
        raise ValueError("STEP volume/count mismatch")
    data = dict(
        tree_ir=ir.to_dict(),
        placements_xy_yaw_deg=trees,
        equipment=irs,
        base_z_m={name: u.z for name, u in units.items()},
        routes=[asdict(r) for r in routes],
        ports=ports,
    )
    names = {r.name for r in routes}
    route_route_contacts = [pair for pair in contacts if set(pair) <= names]
    report = dict(
        config=c,
        step_solids=len(actual),
        ports_checked=len(ports),
        contacts=contacts,
        route_route_contacts=route_route_contacts,
        route_collision_free=(len(route_route_contacts) == 0),
        pairs_checked=math.comb(len(shapes), 2),
        contact_tolerance_mm=0.001,
        terrain=c.get("terrain", {"mode": "flat"}),
        terrain_resolution=bed.resolution,
        bed_z_bounds_m=[bed.minimum_m, bed.maximum_m],
        bed_bottom_m=bed.bottom_m,
        base_z_m=data["base_z_m"],
        route_count=len(routes),
        well_count=len(trees),
        port_witnesses_per_side=5,
        **checks,
        smooth_terrain=smooth,
        max_allowed_overlap_mm3=0.001,
        max_allowed_endpoint_overlap_mm3=0.001,
        step_volume_rtol=1e-6,
        step_sha256=hashlib.sha256(step.read_bytes()).hexdigest(),
        components=stats,
        scope="LOD1 exterior geometry only, no bore or CFD validation",
    )
    for file, obj in [("cluster_ir.json", data), ("audit.json", report)]:
        (stage / file).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")


def build_cluster(config: Path, out: Path):
    if gmsh.isInitialized():
        raise RuntimeError("Run in a separate process")
    c = json.loads(config.read_text(encoding="utf8"))
    recipe = json.loads((config.parent / c["tree_recipe_mm"]).read_text(encoding="utf8"))
    if out.exists():
        raise ValueError("Choose a new output directory")
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
            gmsh.model.add("cluster")
            _assemble(c, recipe, stage)
        finally:
            gmsh.finalize()
        shutil.copytree(stage, out)
    # COMSOL's STEP mesher can reject valid tangent tie-ins from OCC.  Emit a
    # native mesh-import snippet alongside the STEP so the same generated STL
    # components remain usable in the HydroDisturb COMSOL MCP workflow.
    stls = sorted(p for p in out.glob("*.stl") if p.name != "BED_smooth.stl")
    lines = ["// Generated by regsolid build-cluster. Execute through HydroDisturb COMSOL MCP."]
    template_lines = ["// Replace __OUTPUT_DIR__ with the ASCII path containing the generated STL files."]
    for idx, path in enumerate(stls, 1):
        tag = f"stl{idx:03d}"
        lines += [
            f'model.component("comp1").mesh("mesh1").feature().create("{tag}", "Import");',
            f'model.component("comp1").mesh("mesh1").feature("{tag}").set("filename", "{path.resolve().as_posix()}");',
        ]
        template_lines += [
            f'model.component("comp1").mesh("mesh1").feature().create("{tag}", "Import");',
            f'model.component("comp1").mesh("mesh1").feature("{tag}").set("filename", "__OUTPUT_DIR__/{path.name}");',
        ]
    lines += ['model.component("comp1").mesh("mesh1").run();']
    template_lines += ['model.component("comp1").mesh("mesh1").run();']
    (out / "comsol_mesh_import.java").write_text("\n".join(lines) + "\n", encoding="utf8")
    (out / "comsol_mesh_import_template.java").write_text("\n".join(template_lines) + "\n", encoding="utf8")
    print("Verified cluster:", out)
