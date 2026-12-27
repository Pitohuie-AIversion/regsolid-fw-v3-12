"""Spatial regressions using hand-specified geometry in metres."""
import unittest

import numpy as np
from shapely.geometry import box

from regsolid_fw.collision import (
    AuthorizedPortMateZone,
    audit_pair_3d_collision,
    detect_transverse_triangle_intersections,
)
from regsolid_fw.field import (
    PlacedFieldUnit,
    _build_watertight_bathymetry_slab_mesh,
    _compute_mesh_jumper_clearances,
    _trim_lod3_porous_mesh_conformal,
    compile_and_audit_field,
)
from regsolid_fw.kernel_manifold import concat_disjoint_components
from regsolid_fw.presets import VerticalXmasTreeAsset
from regsolid_fw.terrain import BathymetryField, audit_seated_mesh_seabed_conformality


DOMAIN = (-2.0, 12.0, -2.0, 4.0)


def cuboid(lo=(0, 0, 0), hi=(1, 1, 1)):
    corners = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], dtype=float)
    faces = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ], dtype=np.int32)
    return corners * (np.asarray(hi) - lo) + lo, faces


class TestCollisionEvidence(unittest.TestCase):
    def test_no_flush_classification_from_aabb_alone(self):
        # The overall AABB covers the central unit but neither shell touches it.
        outer = concat_disjoint_components([
            cuboid((-2, 0, 0), (-1, 1, 1)), cuboid((2, 0, 0), (3, 1, 1))])
        self.assertEqual(audit_pair_3d_collision(*outer, *cuboid())["classification"], "DISJOINT")
        v, f = cuboid()
        self.assertEqual(audit_pair_3d_collision(v, f, v + [1, 0, 0], f)["classification"], "FLUSH_TOUCH")
        self.assertEqual(audit_pair_3d_collision(v, f, v + [1.00005, 0, 0], f)["classification"], "DISJOINT")
        self.assertGreater(audit_pair_3d_collision(v, f, v + [.9999, 0, 0], f)["illegal_hits"], 0)

    def test_zero_normal_and_unbounded_authorizations_rejected(self):
        for n, radius, depth in [((0, 0, 0), .1, .1), ((1, 0, 0), np.inf, .1), ((1, 0, 0), .1, 0)]:
            with self.assertRaises(ValueError):
                AuthorizedPortMateZone("link", "A", "B", (1, .5, .5), n, radius, depth)
        zone = AuthorizedPortMateZone("link", "A", "B", (1, .5, .5), (2, 0, 0), .2, .01)
        actual = zone.contains_points(np.array([[1.01, .5, .5], [1.01005, .5, .5], [1, .70005, .5]]))
        np.testing.assert_array_equal(actual, [True, False, False])

    def test_zone_must_cover_intersection_extents_and_correct_pair(self):
        a = cuboid()
        b = cuboid((.99, .4, .4), (1.2, .6, .6))
        zone = AuthorizedPortMateZone("link", "A", "B", (1, .5, .5), (1, 0, 0), .15, .02)
        hit = audit_pair_3d_collision(*a, *b, authorized_zones=[zone])
        self.assertEqual(hit["classification"], "AUTHORIZED_PORT_MATE")
        self.assertGreater(audit_pair_3d_collision(*a, *b, unit_b="C", authorized_zones=[zone])["illegal_hits"], 0)
        # The corner radius sqrt(.1**2+.1**2) exceeds the cylinder.
        small = AuthorizedPortMateZone("link", "A", "B", (1, .5, .5), (1, 0, 0), .14, .02)
        self.assertGreater(audit_pair_3d_collision(*a, *b, authorized_zones=[small])["illegal_hits"], 0)

    def test_transverse_witness_belongs_to_both_planes(self):
        a = np.array([[[0, 0, 0], [4, 0, 0], [0, 4, 0]]])
        b = np.array([[[1, 1, -1], [1, 1, 2], [1, 3, 0]]])
        hits, witnesses = detect_transverse_triangle_intersections(a, b)
        self.assertTrue(hits[0])
        self.assertAlmostEqual(witnesses[0][0], 1.0)
        self.assertAlmostEqual(witnesses[0][2], 0.0)


class TestVerticalClearance(unittest.TestCase):
    def clearance(self, jumper, obstacles, radius=1.0):
        return _compute_mesh_jumper_clearances(
            "J", *jumper, (0, 0), (10, 0), radius,
            BathymetryField.flat(), DOMAIN, obstacles, {"HOST"})

    def test_thin_crossing_and_remote_tower_use_same_xy_projection(self):
        bridge = cuboid((0, -.1, 3), (10, .1, 3.2))
        # Neither a bridge vertex, midpoint nor centroid projects onto this narrow support.
        structure = concat_disjoint_components([
            cuboid((2.42, -.2, 0), (2.44, .2, 2.65)),
            cuboid((2.42, 1.0, 0), (2.44, 1.3, 6.0)),
        ])
        d = self.clearance(bridge, [("CROSS", box(2.42, -.2, 2.44, 1.3), *structure)])
        self.assertTrue(d["bridge_span_evaluated"])
        self.assertEqual(d["crossed_equipment_unit_id"], "CROSS")
        self.assertAlmostEqual(d["min_crossed_equipment_clearance_m"], .35)
        self.assertAlmostEqual(d["min_seabed_clearance_m"], 3.0)
        self.assertTrue(2.42 <= d["crossed_equipment_witness_xyz_m"][0] <= 2.44)

    def test_end_exclusion_cannot_hide_burial_or_unrelated_equipment(self):
        jumper = concat_disjoint_components([
            cuboid((0, -.1, 2), (10, .1, 2.2)),
            cuboid((.1, -.1, -.125), (.2, .1, 1.99)),
        ])
        obstacle = cuboid((.4, -.1, 0), (.5, .1, 1.9))
        d = self.clearance(jumper, [("OTHER", box(.4, -.1, .5, .1), *obstacle)])
        self.assertAlmostEqual(d["min_seabed_clearance_m"], 2.0)
        self.assertAlmostEqual(d["min_full_mesh_seabed_clearance_m"], -.125)
        self.assertAlmostEqual(d["min_crossed_equipment_clearance_m"], .1)
        self.assertFalse(self.clearance(jumper, [], radius=15.0)["bridge_span_evaluated"])

    def test_host_exclusion_is_specific_to_its_own_end(self):
        jumper = cuboid((0, -.1, 2), (10, .1, 2.2))
        obstacle = cuboid((9.4, -.1, 0), (9.5, .1, 1.9))
        detail = _compute_mesh_jumper_clearances(
            "J", *jumper, (0, 0), (10, 0), 1.0, BathymetryField.flat(), DOMAIN,
            [("LEFT", box(9.4, -.1, 9.5, .1), *obstacle)], {"LEFT", "RIGHT"}, ("LEFT", "RIGHT"))
        self.assertEqual(detail["crossed_equipment_unit_id"], "LEFT")
        self.assertAlmostEqual(detail["min_crossed_equipment_clearance_m"], .1)


class TestTerrainSupport(unittest.TestCase):
    def test_field_rejects_nonfinite_placement_and_reversed_domain(self):
        unit = PlacedFieldUnit("XT", VerticalXmasTreeAsset.default_spec(), np.nan, 0.0)
        with self.assertRaisesRegex(ValueError, "nonfinite field placement"):
            compile_and_audit_field([unit])
        unit.x_m = 0.0
        with self.assertRaisesRegex(ValueError, "increasing X and Y"):
            compile_and_audit_field([unit], domain_box_xy=(2.0, -2.0, -2.0, 2.0))

    def test_negative_ridge_has_no_double_minus_in_comsol(self):
        expression = BathymetryField(ridge_amp_m=-1.0).comsol_z_expression()
        self.assertNotIn("--", expression)
        self.assertIn("(0.48)*exp(", expression)

    def test_discrete_grid_uses_exported_slab_diagonal(self):
        bed = BathymetryField(ridge_amp_m=1.6, wave_amp_m=.35)
        v, f = _build_watertight_bathymetry_slab_mesh(bed, DOMAIN, nx=5, ny=4)
        top = f[np.all(f < 5 * 4, axis=1)]
        triangles = bed.surface_triangles(DOMAIN, nx=5, ny=4)
        np.testing.assert_allclose(triangles, v[top], atol=1e-12)
        centroids = triangles.mean(axis=1)
        z = bed.discretized_elevation_array(centroids[:, :2], DOMAIN, nx=5, ny=4)
        np.testing.assert_allclose(z, centroids[:, 2], atol=1e-12)

    def test_individually_floating_and_missing_sleepers(self):
        shell = concat_disjoint_components([cuboid(), cuboid((2, 0, .2), (3, 1, 1))])
        report = audit_seated_mesh_seabed_conformality(
            *shell, BathymetryField.flat(), DOMAIN, support_centers_xy=np.array([[.5, .5], [2.5, .5], [4, .5]]))
        self.assertFalse(report["support_evaluated"])
        self.assertEqual(report["missing_support_centers_xy_m"], [[4, .5]])
        self.assertAlmostEqual(report["max_under_skirt_gap_m"], .2)

    def test_pretrim_faces_keep_evidence_even_far_above_bed(self):
        bed = BathymetryField.flat()
        indices = []
        v, f = _trim_lod3_porous_mesh_conformal(*cuboid(), bed, DOMAIN, support_face_indices=indices)
        v[0, 2] += .6
        d = audit_seated_mesh_seabed_conformality(
            v, f, bed, DOMAIN, is_porous_trimmed=True, support_face_indices=np.asarray(indices))
        self.assertTrue(d["support_evaluated"])
        self.assertAlmostEqual(d["max_under_skirt_gap_m"], .6)
        no_base = audit_seated_mesh_seabed_conformality(
            v, f, bed, DOMAIN, is_porous_trimmed=True, support_face_indices=np.empty(0, dtype=int))
        self.assertFalse(no_base["support_evaluated"])
        self.assertIsNone(no_base["max_gap_witness_xyz_m"])

    def test_gating_value_is_not_rounded_down(self):
        v, f = cuboid((0, 0, .00100001), (1, 1, 1))
        d = audit_seated_mesh_seabed_conformality(v, f, BathymetryField.flat(), DOMAIN)
        self.assertGreater(d["max_under_skirt_gap_m"], .001)
