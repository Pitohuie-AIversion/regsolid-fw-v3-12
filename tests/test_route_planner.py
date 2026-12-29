"""Check the route against full segments, independent of the planner's grid."""

import math
import unittest
from unittest.mock import patch

from shapely.geometry import LineString, box

from regsolid_fw.cluster_routing import choose_axis_route


class RoutePlanner(unittest.TestCase):
    def check_route(self, start, end, obstacles=(), clearance=0, minimum=0, bounds=None):
        points = choose_axis_route(start, end, obstacles, clearance, minimum, bounds=bounds)
        self.assertEqual(points[0], start)
        self.assertEqual(points[-1], end)
        line = LineString(points)
        self.assertTrue(line.is_simple)
        if bounds:
            self.assertTrue(box(*bounds).covers(line))
        for x0, y0, x1, y1 in obstacles:
            exclusion = box(x0 - clearance, y0 - clearance, x1 + clearance, y1 + clearance)
            self.assertTrue(line.disjoint(exclusion), (points, exclusion))
        last_horizontal = None
        for p, q in zip(points, points[1:]):
            self.assertGreater(math.dist(p, q), minimum)
            horizontal = p[1] == q[1]
            self.assertNotEqual(horizontal, p[0] == q[0])
            self.assertNotEqual(horizontal, last_horizontal)
            last_horizontal = horizontal
        return points

    def test_shortest_routes_do_not_build_a_visibility_grid(self):
        with patch("regsolid_fw.cluster_routing._lanes", side_effect=AssertionError):
            self.assertEqual(self.check_route((6, 0), (0, 0)), [(6, 0), (0, 0)])
            self.assertEqual(self.check_route((0, 4), (0, -3)), [(0, 4), (0, -3)])
            # Preserve the original tie-break, even when the first leg is longer.
            self.assertEqual(self.check_route((6, 0), (0, 2))[1], (0, 0))
            # The second leg of the preferred route just touches the expanded box.
            path = self.check_route((0, 0), (6, 4), [(6.5, 1, 7, 2)], clearance=0.5)
            self.assertEqual(path, [(0, 0), (0, 4), (6, 4)])

    def test_both_elbows_blocked_or_too_short(self):
        boxes = [(2, -1, 3, 1), (-1, 2, 1, 3)]
        self.assertGreater(len(self.check_route((0, 0), (5, 5), boxes)), 3)
        self.assertGreater(len(self.check_route((0, 0), (5, 1), minimum=1)), 3)

    def test_detours_around_obstacle(self):
        path = self.check_route((0, 0), (10, 0), [(4, -1, 6, 1)], 0.2)
        self.assertEqual(len(path), 4)
        self.assertAlmostEqual(LineString(path).length, 12.402)

    def test_closed_rectangles_and_clearance_at_both_endpoints(self):
        for start, end in [((0, 0), (10, 0)), ((10, 0), (0, 0)), ((0, 0), (0, 0))]:
            with self.assertRaisesRegex(ValueError, "endpoint inside obstacle"):
                choose_axis_route(start, end, [(0.1, -1, 0.4, 1)], 0.1)
        self.assertEqual(choose_axis_route((1, 1), (1, 1)), [(1, 1)])

    def test_no_route(self):
        with self.assertRaisesRegex(ValueError, "No collision-free"):
            choose_axis_route((0, 0), (10, 0), [(4, -1, 6, 1)], bounds=(0, -1, 10, 1))
        with self.assertRaisesRegex(ValueError, "outside bounds"):
            choose_axis_route((0, 0), (11, 0), bounds=(0, -1, 10, 1))

    def test_alternating_obstacles_with_and_without_minimum(self):
        bounds = (100, 195, 110, 205)
        obstacles = [(101, 195, 102, 200.7), (103, 199.2, 104, 205), (105, 195, 106, 201)]
        for minimum in (0, 0.5):
            path = self.check_route((100, 200), (110, 200), obstacles, 0.1, minimum, bounds)
            self.assertEqual(len(path), 8)
            # Neither iteration order nor an iterable consumed once may affect a route.
            self.assertEqual(
                path,
                choose_axis_route((100, 200), (110, 200), reversed(obstacles), 0.1, minimum, bounds=bounds),
            )

    def test_short_tangent_requires_longer_detour(self):
        path = self.check_route((0, 0), (10, 0), [(4, -10, 6, 1)], 0.2, 2)
        self.assertGreater(path[1][1], 2)
        self.check_route((0, 0), (0.1, 0.1), minimum=0.4)
        with self.assertRaises(ValueError):
            choose_axis_route((0, 0), (0.4, 0), min_segment=0.4, bounds=(0, -0.4, 0.4, 0.4))

    def test_narrow_passage_survives_strict_offset(self):
        obstacles = [(4, -10, 6, 1), (4, 1.4003, 6, 5)]
        path = self.check_route((0, 0), (10, 0), obstacles, 0.2, bounds=(0, -5, 10, 5))
        self.assertTrue(1.2 < path[1][1] < 1.2003)

    def test_large_visibility_grid(self):
        obstacles = [
            (i * 2, -10, i * 2 + 1, i * 0.01 + 2) if i % 2 else (i * 2, -0.5 - i * 0.03, i * 2 + 1, 10)
            for i in range(1, 31)
        ]
        path = self.check_route((0, 0), (63, 0), obstacles, 0.1, 0.4, (0, -10, 63, 10))
        self.assertEqual(len(path), 62)

    def test_invalid_parameters(self):
        for kwargs in (
            {"min_segment": -1},
            {"clearance": math.inf},
            {"clearance": -0.1},
            {"obstacles": [(0, 1, 2, math.nan)]},
            {"obstacles": [(4, 0, 2, 4)]},
            {"bounds": (0, 0, 1)},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                choose_axis_route((0, 0), (1, 0), **kwargs)
