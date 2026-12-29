"""Check fresh bathymetry calculations and a real OCC round trip."""

import math
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from regsolid_fw.cluster_terrain import ClusterTerrain


def terrain(**parameters):
    return ClusterTerrain({"seabed_xyz": [8, 6, 0.70], "terrain": parameters})


def relief():
    return terrain(
        mode="undulating",
        slope_x=0.02,
        slope_y=-0.01,
        resolution=[20, 16],
        datum_offset_z_m=-0.12,
        wave_amp_m=0.075,
        ridge_amp_m=0.10,
        gaussians=[
            {"center_xy": [2, 1], "sigma_xy": [1.25, 0.7], "height_m": 0.33, "yaw_deg": 35},
            {"center_xy": [-2, -1], "sigma_xy": [0.8, 0.95], "height_m": -0.21},
        ],
        waves=[
            {"amplitude_m": 0.08, "wavelength_m": 4.5, "yaw_deg": 75, "phase_deg": 15},
            {"amplitude_m": 0.04, "wavelength_m": 3},
        ],
    )


class TerrainFieldTests(unittest.TestCase):
    def test_datum_and_signed_slope(self):
        self.assertAlmostEqual(terrain(datum_offset_z_m=-2).elevation(3, 2), -2)
        bed = terrain(mode="sloped", slope_x=0.04, slope_y=-0.01, datum_offset_z_m=0.1)
        self.assertAlmostEqual(bed.elevation(3, 2), 0.20)
        self.assertAlmostEqual(bed.maximum_m, 0.29)
        self.assertAlmostEqual(bed.minimum_m - bed.bottom_m, 0.70)
        with self.assertRaises(ValueError):
            bed.elevation(0, 3.001)

    def test_rotated_gaussian_and_wave_sum_at_sample_sites(self):
        bed = terrain(
            mode="undulating",
            resolution=[16, 12],
            gaussians=[{"center_xy": [0, 0], "sigma_xy": [2, 1], "height_m": -0.5, "yaw_deg": 90}],
            waves=[{"amplitude_m": 0.07, "wavelength_m": 4, "yaw_deg": 90}],
        )
        self.assertAlmostEqual(bed.elevation(1, 0), -0.5 * math.exp(-0.5))
        self.assertAlmostEqual(bed.elevation(0, 1), 0.07 - 0.5 * math.exp(-0.125))

    def test_height_bounds_account_for_between_sample_extrema(self):
        bed = relief()
        heights = [bed.elevation(x, y) for x in np.linspace(-4, 4, 67) for y in np.linspace(-3, 3, 53)]
        self.assertLessEqual(max(heights), bed.maximum_m)
        self.assertGreaterEqual(min(heights), bed.minimum_m)
        self.assertGreater(max(heights) - min(heights), 0.5)
        lo, hi = bed.height_range((-1.8, -0.7, 3.6, 1.8))
        local = [
            bed.elevation(x, y) for x in np.linspace(-1.8, 3.6, 81) for y in np.linspace(-0.7, 1.8, 53)
        ]
        self.assertLessEqual(lo, min(local))
        self.assertGreaterEqual(hi, max(local))

    def test_explicit_resolution_overrides_legacy_smooth_sampling(self):
        legacy = terrain(mode="undulating", smooth_resolution=[60, 36])
        self.assertEqual(legacy.resolution, (60, 36))
        primary = terrain(mode="undulating", resolution=[18, 12])
        both = terrain(mode="undulating", resolution=[18, 12], smooth_resolution=[60, 36])
        self.assertEqual(both.resolution, primary.resolution)
        self.assertAlmostEqual(both.elevation(1.456, 0.218), primary.elevation(1.456, 0.218))

    def test_invalid_relief(self):
        for options in (
            {"waves": [{"amplitude_m": 0.1, "wavelength_m": 0}]},
            {"gaussians": [{"center_xy": [0, 0], "sigma_xy": [1, 0], "height_m": 0.3}]},
            {"resolution": [4.5, 8]},
            {"resolution": [5]},
            {"resolution": [2, 161]},
            {"ridge_amp_m": math.inf},
            {"wave_amp_m": math.nan},
            {"slope_x": True},
            {"smooth_resolution": [1, 4]},
            {"unknown": 1},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                terrain(mode="undulating", **options)


@unittest.skipUnless(find_spec("gmsh"), "install the occ extra")
class TerrainSolidTests(unittest.TestCase):
    def setUp(self):
        import gmsh

        self.gmsh = gmsh
        gmsh.initialize()
        self.addCleanup(gmsh.finalize)
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")

    def test_single_continuous_surface_and_seated_cut(self):
        from regsolid_fw.cluster import _meshes

        model = self.gmsh.model
        occ = model.occ
        for bed in (terrain(mode="sloped", slope_x=0.021, slope_y=-0.013), relief()):
            with self.subTest(mode=bed.mode), TemporaryDirectory() as tmp:
                self.gmsh.clear()
                model.add("bed")
                tag = bed.solid()
                occ.synchronize()
                self.assertEqual(len(model.getEntities(2)), 6)
                self.assertEqual(len(model.getEntities(0)), 8)
                (top,) = [
                    face for _, face in model.getEntities(2) if model.getType(2, face) == "BSpline surface"
                ]
                for x, y in [(-3.2, 1.7), (0.33, 0.78), (2.0, -1.44), (1.55, 2.71)]:
                    actual = model.getValue(2, top, [x, y]) / 1000
                    np.testing.assert_allclose(actual, [x, y, bed.elevation(x, y)], atol=1e-9)
                before = occ.getMass(3, tag)
                skid = occ.addBox(-650, -550, 1000 * bed.elevation(0, 0) - 30, 1300, 1100, 550)
                cut, _ = occ.cut([(3, tag)], [(3, skid)], removeTool=False)
                occ.synchronize()
                self.assertEqual(len(cut), 1)
                after = occ.getMass(*cut[0])
                self.assertLess(after, before)
                self.assertLess(occ.getDistance(*cut[0], 3, skid)[0], 0.001)
                out = Path(tmp)
                step = str(out / "seated.step")
                self.gmsh.write(step)
                report = _meshes({"BED": cut[0][1]}, out)["BED"]["topology"]
                self.assertTrue(report["is_2manifold"])
                self.assertEqual(report["shell_count"], 1)
                for key in (
                    "open_edges",
                    "non_manifold_edges",
                    "oriented_conflicts",
                    "inverted_shells",
                    "degenerate_faces",
                ):
                    self.assertEqual(report[key], 0)
                self.gmsh.clear()
                model.add("readback")
                imported = occ.importShapes(step)
                self.assertEqual(len(imported), 2)
                restored = max(occ.getMass(*solid) for solid in imported)
                self.assertTrue(math.isclose(restored, after, rel_tol=1e-6))
