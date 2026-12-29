"""Resolve equipment poses, assign exposed top tie-ins and route the cluster graph.

Positions are in metres. The DVXT tie-ins are exterior proxies on the flat
roof of the dvxtReg1 recipe. Every exported port is independently witnessed
on its OCC solid, including when a different recipe is supplied.
"""

import math
import re
from dataclasses import dataclass, field
from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely import affinity, box

from .cluster_routing import choose_axis_route
from .units import ensure_finite_float as number
from .units import ensure_finite_int


def vector(values, n, key):
    if not isinstance(values, (tuple, list)) or len(values) != n:
        raise ValueError(f"{key} needs {n} coordinates")
    return tuple(number(q, key) for q in values)


def identifier(name):
    if (
        not isinstance(name, str)
        or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", name)
        or re.fullmatch(r"BED(_smooth)?|CON|AUX|PRN|NUL|COM[0-9]|LPT[0-9]", name, re.I)
    ):
        raise ValueError(f"Invalid component id {name!r}")
    return name


@dataclass
class Device:
    name: str
    kind: str
    xy: tuple
    yaw: float
    size: tuple = ()
    z: float = 0.0
    support_depth: float = 0.0
    tree_ports: tuple = ()
    # Top rails added to the same equipment IR before solid construction.
    rails: list = field(default_factory=list)

    def world(self, x, y):
        a = math.radians(self.yaw)
        c, s = math.cos(a), math.sin(a)
        return (self.xy[0] + c * x - s * y, self.xy[1] + s * x + c * y)

    def footprint(self):
        if self.kind == "MANIFOLD":
            w, d, _ = self.size
            bounds = (-w / 2 - 0.08, -d / 2 - 0.08, w / 2 + 0.08, d / 2 + 0.08)
        else:
            bounds = {
                "PLEM": (-1.6, -1.25, 3.48, 1.25),
                "UTA": (-1.38, -1.07, 1.38, 1.07),
                "WELLHEAD": (-0.825, -0.825, 0.825, 0.825),
                "DVXT": (-0.906, -0.898, 0.901, 0.795),
            }[self.kind]
        return affinity.translate(affinity.rotate(box(*bounds), self.yaw, origin=(0, 0)), *self.xy)

    @property
    def top(self):
        height = (
            self.size[2] + 0.1
            if self.kind == "MANIFOLD"
            else {
                "PLEM": 2.1,
                "UTA": 1.82,
                "WELLHEAD": 1.44,
                "DVXT": 3.487,
            }[self.kind]
        )
        return self.z + height

    def sockets(self, quantity, pitch):
        if self.kind == "MANIFOLD":
            w, d, h = self.size
            # The outer rails rest directly on the end grates. Add inner
            # rails for larger fan-outs, keeping the declared frame size.
            span = d - 0.94
            rows = 1 + math.floor(span / pitch)
            cols = max(2, math.ceil(quantity / rows))
            if cols > 1 + math.floor((w - 0.78) / pitch):
                raise ValueError(
                    f"{self.name}: enlarge manifold_xyz or add a manifold for {quantity} lines"
                )
            xs = np.linspace(-w / 2 + 0.39, w / 2 - 0.39, cols)
            ys = np.linspace(-span / 2, span / 2, rows)
            self.rails = [(float(x), d - 0.44, h) for x in xs]
            slots, z = product(xs, ys), h + 0.10
        elif self.kind == "PLEM":
            self.rails = [(x, 2.15, 2.0) for x in (-1.42, 1.42)]
            slots, z = product((-1.42, 1.42), (-0.67, 0.0, 0.67)), 2.10
        elif self.kind == "UTA":
            slots, z = [(-0.61, 0.0), (0.61, 0.0)], 1.82
        elif self.kind == "WELLHEAD":
            slots, z = [(0.0, 0.0)], 1.44
        elif self.tree_ports:
            return [(*self.world(x, y), self.z + z) for x, y, z in self.tree_ports]
        else:
            slots, z = product((-0.32, 0.45), (-0.43, 0.43)), 2.959
        return [(*self.world(float(x), float(y)), self.z + z) for x, y in slots]


@dataclass
class Route:
    name: str
    kind: str
    radius: float
    bend: float
    points: list
    owners: tuple

    def validate(self):
        if not math.isfinite(self.bend) or not self.bend > self.radius > 0:
            raise ValueError("Invalid bend or radius")
        points = np.asarray(self.points, float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
            raise ValueError(f"{self.name} needs at least two XYZ points")
        dif = np.diff(points, axis=0)
        if not np.isfinite(dif).all() or np.any(np.count_nonzero(abs(dif) > 1e-8, axis=1) != 1):
            raise ValueError(self.name + " requires axis-aligned segments")
        if np.any((dif[1:] * dif[:-1]).sum(axis=1) != 0):
            raise ValueError(self.name + " requires right-angle elbows")
        for i, length in enumerate(np.linalg.norm(dif, axis=1)):
            if length <= self.bend * ((i > 0) + (i < len(dif) - 1)):
                raise ValueError(self.name + " has insufficient bend clearance")


def _equipment(c):
    items = c.get("equipment")
    if items is None:
        items = [
            {"id": "MAN", "kind": "MANIFOLD", "xy": [0, 0]},
            {"id": "PLEM", "kind": "PLEM", "xy": [c["terminal_x"], 0]},
            {"id": "UTA", "kind": "UTA", "xy": [c["control_x"], 0]},
        ]
    if not isinstance(items, list):
        raise ValueError("equipment must be a list")
    for item in items:
        if not isinstance(item, dict) or set(item) - {"id", "kind", "xy", "yaw_deg", "size_xyz"}:
            raise ValueError("Invalid equipment entry")
        name, kind = identifier(item["id"]), item["kind"]
        if kind not in ("MANIFOLD", "PLEM", "UTA", "WELLHEAD"):
            raise ValueError(f"Unsupported equipment kind {kind}")
        size = ()
        if kind == "MANIFOLD":
            size = vector(item.get("size_xyz", c.get("manifold_xyz")), 3, "manifold_xyz")
            if any(v < limit for v, limit in zip(size, (5, 3.6, 2.55))):
                raise ValueError("Manifold frame too small for valve bank")
        elif "size_xyz" in item:
            raise ValueError("Only manifold frames support size_xyz")
        yield Device(name, kind, vector(item["xy"], 2, name), number(item.get("yaw_deg", 0), name), size)
    for i, xy in enumerate(c.get("spare_wells_xy", []), 1):
        yield Device(f"WH-{i}", "WELLHEAD", vector(xy, 2, "spare_wells_xy"), 0.0)


def _keepouts(c):
    rectangles = [vector(v, 4, "keepouts_xy") for v in c.get("keepouts_xy", [])]
    if any(x0 >= x1 or y0 >= y1 for x0, y0, x1, y1 in rectangles):
        raise ValueError("Invalid keepouts_xy rectangle")
    return rectangles


def _well_positions(c, footprints):
    if "wells_xy" in c:
        values = c["wells_xy"]
        if not isinstance(values, list) or not values:
            raise ValueError("wells_xy must be a nonempty N x 2 array")
        if "well_count" in c and ensure_finite_int(c["well_count"], "well_count") != len(values):
            raise ValueError("well_count disagrees with wells_xy")
        return [vector(xy, 2, "wells_xy") for xy in values]
    if "well_count" not in c:
        x, y = vector(c["tree_half_spacing_xy"], 2, "tree_half_spacing_xy")
        return [(s * x, t * y) for t in (-1, 1) for s in (-1, 1)]
    count = ensure_finite_int(c["well_count"], "well_count")
    pitch = number(c.get("well_pitch_m", 3.0), "well_pitch_m")
    # Enclose every requested rotation. Spacing cannot rely on an unrotated
    # tree when the grid is computed before individual poses are assigned.
    margin = 1.30 if "well_yaw_deg" in c else 1.0
    if count < 1 or pitch < 2 * margin:
        raise ValueError(f"Require a positive well_count and well_pitch_m >= {2 * margin}")
    w, d, _ = c["seabed_xyz"]

    def grid(length):
        span = math.floor((length - 2 * margin - 0.2) / pitch)
        return [(i - span / 2) * pitch for i in range(span + 1)]

    # Farthest-point sampling prevents the first row from filling up first.
    occupied = [*footprints, *(box(*rect) for rect in _keepouts(c))]
    free = []
    for x, y in product(grid(w), grid(d)):
        envelope = box(x - margin, y - margin, x + margin, y + margin)
        if not any(envelope.intersects(f) for f in occupied):
            free.append((x, y))
    if count > len(free):
        raise ValueError(f"Only {len(free)} free grid sites for {count} wells at pitch {pitch} m")
    chosen, distances = [], [math.inf] * len(free)
    for _ in range(count):
        k = max(range(len(free)), key=distances.__getitem__)
        chosen.append(free.pop(k))
        distances.pop(k)
        distances = [min(dist, math.dist(p, chosen[-1])) for dist, p in zip(distances, free)]
    return chosen


def place(c, bed, legacy=False):
    field = box(-bed.width / 2, -bed.depth / 2, bed.width / 2, bed.depth / 2)
    units, footprints, ids = {}, {}, set()

    def put(unit):
        if unit.name.casefold() in ids:
            raise ValueError("Duplicate component id " + unit.name)
        ids.add(unit.name.casefold())
        area = unit.footprint()
        if not field.covers(area):
            raise ValueError("Beyond seabed: " + unit.name)
        for other, poly in footprints.items():
            if poly.intersects(area):
                raise ValueError(f"Equipment footprints intersect: {unit.name} / {other}")
        footprints[unit.name] = area
        unit.z = bed.elevation(*unit.xy)
        if unit.kind != "DVXT" and bed.mode != "flat":
            # Seat the rigid skid horizontally above a contiguous extension.
            # The extension is fused into this device and recessed into BED.
            low, high = bed.height_range(area.bounds)
            unit.z = high + 0.04
            unit.support_depth = unit.z - low + min(0.04, c["seabed_xyz"][2] / 2)
        units[unit.name] = unit

    for unit in _equipment(c):
        put(unit)
    wells = _well_positions(c, footprints.values())
    headings = c.get("well_yaw_deg")
    if headings is not None:
        headings = vector(headings, len(wells), "well_yaw_deg")
    ports = ()
    if "tree_ports_xyz" in c:
        src = c["tree_ports_xyz"]
        if not isinstance(src, list) or not src:
            raise ValueError("tree_ports_xyz requires a nonempty list of local XYZ positions")
        ports = tuple(vector(p, 3, "tree_ports_xyz") for p in src)
        if len({p[:2] for p in ports}) != len(ports):
            raise ValueError("tree_ports_xyz requires distinct XY positions")
    for i, (x, y) in enumerate(wells):
        name = (
            f"XT-{i + 1:03d}" if not legacy else "XT-" + ("E" if x > 0 else "W") + ("N" if y > 0 else "S")
        )
        yaw = headings[i] if headings is not None else (180.0 if x > 0 else 0.0)
        put(Device(name, "DVXT", (x, y), yaw, tree_ports=ports))
    return units


def _links(c, units):
    manifolds = [u for u in units.values() if u.kind == "MANIFOLD"]
    ids = {u.casefold() for u in units}
    links = []

    def connect(name, kind, a, b):
        identifier(name)
        if name.casefold() in ids:
            raise ValueError("Duplicate component id " + name)
        ids.add(name.casefold())
        if kind not in ("jumper", "flowline", "control") or a not in units or b not in units or a == b:
            raise ValueError(f"Invalid connection {name}: {a} / {b}")
        q = c[kind]
        radius, bend = number(q["radius"], "radius"), number(q["bend"], "bend")
        if not 0 < radius <= 0.18 or bend <= radius:
            raise ValueError(f"{name}: require 0 < radius <= 0.18 and bend > radius")
        links.append(Route(name, kind, radius, bend, [], (a, b)))

    services = c.get("connect_services", "equipment" in c or "well_count" in c)
    if not isinstance(services, bool) or not isinstance(c.get("auto_connect", True), bool):
        raise ValueError("connect_services and auto_connect must be booleans")
    if c.get("auto_connect", True):
        if not manifolds:
            raise ValueError("Automatic routing requires a manifold")
        for u in units.values():
            if u.kind != "DVXT" and not (services and u.kind in ("PLEM", "UTA")):
                continue
            owner = min(manifolds, key=lambda m: (math.dist(m.xy, u.xy), m.name))
            prefix, kind = {"DVXT": ("J-", "jumper"), "PLEM": ("F-", "flowline"), "UTA": ("U-", "control")}[
                u.kind
            ]
            connect(prefix + u.name, kind, owner.name, u.name)
    for item in c.get("connections", []):
        if not isinstance(item, dict) or set(item) != {"id", "kind", "from", "to"}:
            raise ValueError("Each connection needs id, kind, from and to")
        connect(item["id"], item["kind"], item["from"], item["to"])
    for u in units.values():
        if u.kind == "DVXT" and not any(u.name in r.owners for r in links):
            raise ValueError("Unconnected well " + u.name)
    return links


def _assign(units, routes, gap):
    # Match outgoing lines to distinct sockets by total planar span. Every
    # socket is allocated before planning so later risers cannot be boxed in.
    ports = {}
    for unit in units.values():
        incident = [(r, r.owners[1 - i]) for r in routes for i in (0, 1) if r.owners[i] == unit.name]
        if not incident:
            continue
        pitch = max(0.65, max(2 * r.radius + gap + 0.6 * r.bend + 0.01 for r, _ in incident))
        sockets = unit.sockets(len(incident), pitch)
        if len(incident) > len(sockets):
            raise ValueError(f"{unit.name}: {len(incident)} connections for {len(sockets)} sockets")
        cost = [[math.dist(p[:2], units[other].xy) for p in sockets] for _, other in incident]
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            ports[incident[i][0].name, unit.name] = sockets[j]
    return {r.name: tuple(ports[r.name, u] for u in r.owners) for r in routes}


def _expand(p, q, margin):
    return (
        min(p[0], q[0]) - margin,
        min(p[1], q[1]) - margin,
        max(p[0], q[0]) + margin,
        max(p[1], q[1]) + margin,
    )


def route_network(c, units, bed):
    routes = _links(c, units)
    gap = number(c.get("clearance_m", 0.06), "clearance_m")
    step = number(c.get("jumper", {}).get("height_layer_step_m", 0.4), "height_layer_step_m")
    if min(gap, step) < 0:
        raise ValueError("Clearance and layer step must be non-negative")
    ports = _assign(units, routes, gap)
    obstacles = {u.name: (u.footprint().bounds, u.top) for u in units.values()}
    keepouts = _keepouts(c)
    planned = []

    def priority(r):
        # Exit the outside rows first. Higher spans can then pass over
        # their completed risers, even when all neighboring slots are used.
        depth = 0.0
        for point, name in zip(ports[r.name], r.owners):
            unit = units[name]
            if unit.kind == "MANIFOLD":
                angle = math.radians(unit.yaw)
                x, y = point[0] - unit.xy[0], point[1] - unit.xy[1]
                dx = abs(x * math.cos(angle) + y * math.sin(angle))
                dy = abs(y * math.cos(angle) - x * math.sin(angle))
                depth = max(depth, min(unit.size[0] / 2 - dx, unit.size[1] / 2 - dy))
        return round(depth, 7), -r.radius, r.name

    for r in sorted(routes, key=priority):
        p, q = ports[r.name]
        # An XY elbow departs from the nearer incident segment by at most
        # (1 - 1/sqrt(2)) * bend. Vertical elbows project onto their XY leg.
        pad = gap + r.radius + 0.30 * r.bend
        limit = (-bed.width / 2 + pad, -bed.depth / 2 + pad, bed.width / 2 - pad, bed.depth / 2 - pad)
        floor = max(bed.maximum_m, p[2], q[2], *(units[u].top for u in r.owners))
        z = max(floor + gap + r.radius + r.bend + 0.01, number(c[r.kind].get("crest_z", 0.0), "crest_z"))
        reserved = [
            _expand(v, v, s.radius) for s in routes if s is not r and not s.points for v in ports[s.name]
        ]
        # Never move a well or shrink an elbow to force a solution. First
        # detour laterally, then lift the span enough to overfly a blocker.
        levels = {z}
        if step:
            thresholds = [top + r.bend + pad for _, top in obstacles.values()]
            thresholds += [s.points[1][2] + s.radius + gap + r.radius + r.bend for s in planned]
            for value in thresholds:
                if value >= z:
                    levels.add(z + step * (1 + math.floor((value - z) / step)))
        for level in sorted(levels):
            blocked = keepouts + reserved
            blocked += [
                rect
                for name, (rect, top) in obstacles.items()
                if name not in r.owners and top >= level - r.bend - pad
            ]
            for s in planned:
                if s.points[1][2] + s.radius + gap >= level - r.radius - r.bend:
                    blocked.extend(
                        _expand(a, b, s.radius + 0.30 * s.bend)
                        for a, b in zip(s.points[1:-2], s.points[2:-1])
                    )
            try:
                xy = choose_axis_route(p[:2], q[:2], blocked, pad, 2 * r.bend + 0.01, bounds=limit)
            except ValueError as exc:
                reason = str(exc)
                continue
            r.points = [p, *((x, y, level) for x, y in xy), q]
            r.validate()
            planned.append(r)
            break
        else:
            raise ValueError(f"{r.name}: cannot route {r.owners} with {gap} m gap: {reason}")
    return routes
