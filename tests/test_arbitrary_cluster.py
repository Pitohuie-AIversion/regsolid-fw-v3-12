"""Network-level tests independent of CAD export and saved validation files."""

import json
import math
import unittest
from copy import deepcopy
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path

from shapely.geometry import LineString, Point, box

from regsolid_fw.cluster_network import place, route_network
from regsolid_fw.cluster_terrain import ClusterTerrain


def config(name="cluster", **changes):
    path = Path(__file__).resolve().parents[1] / "configs" / "regularized" / (name + ".json")
    return {**json.loads(path.read_text(encoding="utf8")), **changes}


def equipment(name, kind, xy, yaw=0):
    return {"id": name, "kind": kind, "xy": xy, "yaw_deg": yaw}


def network(c):
    bed = ClusterTerrain(c)
    units = place(c, bed)
    return units, route_network(c, units, bed)


def projection(route):
    return LineString([p[:2] for p in route.points[1:-1]])


class TestArbitrary(unittest.TestCase):
    @unittest.skipUnless(find_spec("gmsh"), "install the occ extra")
    def test_public_layout_preserves_example_positions_and_inputs(self):
        from regsolid_fw.cluster import layout

        examples = [
            ("cluster", 4, 14),
            ("cluster_6well", 6, 6),
            ("cluster_8well_dynamic", 8, 8),
            ("cluster_10well", 10, 10),
        ]
        for name, count, lines in examples:
            with self.subTest(name=name):
                c = config(name)
                original = deepcopy(c)
                trees, routes = layout(c)
                self.assertEqual(c, original)
                self.assertEqual(len(trees), count)
                self.assertEqual(len(routes), lines)
                if "wells_xy" in c:
                    for i, xy in enumerate(c["wells_xy"], 1):
                        self.assertEqual(list(trees[f"XT-{i:03d}"][:2]), xy)
                    self.assertEqual(len({r.points[0] for r in routes}), count)
                    self.assertTrue(all(r.bend == c["jumper"]["bend"] for r in routes))

    def test_count_driven_sites_and_automatic_services(self):
        for count in (1, 7, 13):
            with self.subTest(count=count):
                c = config(well_count=count, well_pitch_m=3)
                del c["tree_half_spacing_xy"]
                units, routes = network(c)
                sites = {u.name: u.xy for u in units.values() if u.kind == "DVXT"}
                self.assertEqual(len(sites), count)
                for a, b in combinations(sites.values(), 2):
                    self.assertGreaterEqual(math.dist(a, b), c["well_pitch_m"])
                self.assertEqual({r.owners[1] for r in routes}, {*sites, "PLEM", "UTA"})
                self.assertEqual(len({r.points[0] for r in routes}), count + 2)

    def test_dense_inner_sockets_can_exit_above_completed_risers(self):
        c = config(seabed_xyz=[40, 30, 1.1], well_count=31)
        units, routes = network(c)
        self.assertEqual(len(routes), 33)
        self.assertEqual(len({r.points[0] for r in routes}), 33)
        self.assertGreater(len({r.points[1][2] for r in routes}), 1)
        self.assertEqual(
            {r.owners[1] for r in routes},
            {u.name for u in units.values() if u.kind in ("DVXT", "UTA", "PLEM")},
        )

    def test_grid_reserves_rotated_footprints_and_keepouts(self):
        forbidden = [-13.5, -7.8, -9.5, -3]
        c = config(well_count=5, well_yaw_deg=[45, 32, -12, -45, 67], keepouts_xy=[forbidden])
        units, _ = network(c)
        for u in units.values():
            if u.kind == "DVXT":
                self.assertFalse(u.footprint().intersects(box(*forbidden)))
                self.assertTrue(box(-13.5, -7.8, 13.5, 7.8).covers(u.footprint()))

    def test_rotated_one_sided_wells_on_slope(self):
        wells = [[7.2, -5.4], [7, -2], [8, 1], [9, 5], [5.4, 3.4]]
        angles = [90, -33, 17, 99, 22]
        c = config(
            wells_xy=wells,
            well_yaw_deg=angles,
            spare_wells_xy=[],
            equipment=[equipment("M", "MANIFOLD", [0.5, -0.8], 27)],
            terrain={"mode": "sloped", "slope_x": 0.02, "slope_y": -0.01},
        )
        units, routes = network(c)
        self.assertEqual(len(routes), len(wells))
        self.assertEqual(units["M"].yaw, 27)
        for i, (xy, yaw) in enumerate(zip(wells, angles), 1):
            unit = units[f"XT-{i:03d}"]
            self.assertEqual((unit.xy, unit.yaw), (tuple(xy), yaw))
            self.assertAlmostEqual(unit.z, 0.02 * xy[0] - 0.01 * xy[1])
            route = next(r for r in routes if r.owners == ("M", unit.name))
            for owner, point in zip(route.owners, (route.points[0], route.points[-1])):
                self.assertTrue(units[owner].footprint().covers(Point(*point[:2])))
            self.assertAlmostEqual(route.points[-1][2] - unit.z, 2.959)

    def test_nearest_manifold_and_custom_service(self):
        c = config(
            wells_xy=[[-10, 4], [10, -4]],
            spare_wells_xy=[],
            equipment=[
                equipment("M1", "MANIFOLD", [-5, 0], 21),
                equipment("M2", "MANIFOLD", [5, 0], -14),
                equipment("S1", "PLEM", [-3, 5], 13),
                equipment("S2", "UTA", [3, -5], -8),
                equipment("WH", "WELLHEAD", [0, 0]),
            ],
            connections=[{"id": "C1", "kind": "control", "from": "S2", "to": "WH"}],
        )
        _, routes = network(c)
        self.assertCountEqual(
            [(r.kind, *r.owners) for r in routes],
            [
                ("flowline", "M1", "S1"),
                ("control", "M2", "S2"),
                ("control", "S2", "WH"),
                ("jumper", "M1", "XT-001"),
                ("jumper", "M2", "XT-002"),
            ],
        )
        sockets = [p for r in routes for p in (r.points[0], r.points[-1])]
        self.assertEqual(len(sockets), len(set(sockets)))

    def test_keepout_forces_detour_and_respects_bends(self):
        c = config(
            wells_xy=[[7, 0]],
            spare_wells_xy=[],
            clearance_m=0.12,
            equipment=[equipment("M", "MANIFOLD", [0, 0])],
            jumper={"radius": 0.135, "bend": 0.37, "crest_z": 5.6},
        )
        keepout = [4, -2, 5, 2]
        _, (direct,) = network(c)
        self.assertTrue(projection(direct).intersects(box(*keepout)))
        c["keepouts_xy"] = [keepout]
        _, (route,) = network(c)
        self.assertEqual((route.radius, route.bend), (0.135, 0.37))
        self.assertEqual(route.points[1][2], 5.6)
        self.assertGreater(projection(route).distance(box(*keepout)), route.radius + c["clearance_m"])
        for a, b in zip(route.points[1:-2], route.points[2:-1]):
            self.assertGreater(math.dist(a, b), 2 * route.bend)
        c["keepouts_xy"] = [[4, -8, 5, 8]]
        with self.assertRaisesRegex(ValueError, "cannot route"):
            network(c)

    def test_forced_crossing_uses_discrete_clearance_layers(self):
        # Narrow side limits prevent a north-south line bypassing either end
        # of the east-west span. Switching off lifting must block this plan.
        c = config(
            wells_xy=[[0, -6]],
            spare_wells_xy=[],
            auto_connect=False,
            equipment=[
                equipment("W", "WELLHEAD", [-7, 0]),
                equipment("E", "WELLHEAD", [7, 0]),
                equipment("N", "WELLHEAD", [0, 6]),
            ],
            connections=[
                {"id": "A", "kind": "jumper", "from": "W", "to": "E"},
                {"id": "B", "kind": "jumper", "from": "N", "to": "XT-001"},
            ],
            keepouts_xy=[[-14, -8, -7.4, 8], [7.4, -8, 14, 8]],
            clearance_m=0.06,
            jumper={"radius": 0.11, "bend": 0.29, "crest_z": 4.5, "height_layer_step_m": 0.4},
        )
        _, (a, b) = network(c)
        self.assertTrue(projection(a).crosses(projection(b)))
        rise = abs(a.points[1][2] - b.points[1][2])
        self.assertGreaterEqual(rise - a.radius - b.radius, c["clearance_m"])
        self.assertAlmostEqual(rise / 0.4, round(rise / 0.4))
        c["jumper"]["height_layer_step_m"] = 0
        with self.assertRaisesRegex(ValueError, "cannot route"):
            network(c)

    def test_reject_invalid_configuration_without_editing_input(self):
        for changes in [
            {"well_count": 0},
            {"well_count": 3, "wells_xy": [[7, 4]]},
            {"well_count": 10000},
            {"wells_xy": [[14, 0]]},
            {"wells_xy": [[7, 4], [7, 4]]},
            {"terminal_x": 9.35, "wells_xy": [[7, 0]]},
            {"well_yaw_deg": [0]},
            {"clearance_m": -1},
            {"tree_ports_xyz": []},
            {"tree_ports_xyz": [[0, 0, 3.487], [0, 0, 2.959]]},
            {"jumper": {"radius": 0.1, "bend": 0.1}},
            {"keepouts_xy": [[2, 3, 1, 4]]},
            {"terrain": {"mode": "sloped", "slope_x": 2}},
            {"terrain": {"mode": "undulating", "resolution": [1, 200]}},
            {"auto_connect": False},
            {"equipment": [equipment("BED", "UTA", [0, 0])]},
            {"connections": [{"id": "C", "kind": "control", "from": "MAN", "to": "unknown"}]},
        ]:
            with self.subTest(changes=changes):
                c = config(**changes)
                original = deepcopy(c)
                with self.assertRaises(ValueError):
                    network(c)
                self.assertEqual(c, original)
