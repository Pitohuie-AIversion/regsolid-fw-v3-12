import hashlib
import json
import math
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory


@unittest.skipUnless(find_spec("gmsh"), "install the occ extra")
class ClusterTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(__file__).resolve().parents[1] / "configs/regularized/cluster.json"
        self.cfg = json.loads(self.path.read_text(encoding="utf8"))

    def test_knowledge_snapshots_match_planner(self):
        """Detect stale audited snapshots even when the JSON inputs did not change."""
        from regsolid_fw.cluster import _plan

        root = Path(__file__).resolve().parents[1]
        snapshots = json.loads((root / "docs/knowledge/cluster_snapshots.json").read_bytes())
        for key, entry in snapshots.items():
            with self.subTest(config=key):
                _, routes, units, _, _ = _plan(json.loads((root / key).read_bytes()))
                self.assertEqual(units.keys(), entry["units"].keys())
                for name, unit in units.items():
                    kind, *pose = entry["units"][name]
                    self.assertEqual(kind, unit.kind)
                    self.assertLess(math.dist(pose, [*unit.xy, unit.z, unit.yaw]), 1e-8, name)
                self.assertCountEqual(
                    [[r.name, r.kind, *r.owners] for r in routes], entry["routes"]
                )
                for route in routes:
                    expected = entry["paths_xyz_m"][route.name]
                    self.assertEqual(len(expected), len(route.points), route.name)
                    for point, actual in zip(expected, route.points):
                        self.assertLess(math.dist(point, actual), 1e-8, route.name)

    def test_spacing_moves_both_endpoints_with_tree(self):
        from regsolid_fw.cluster import layout

        _, old = layout(self.cfg)
        self.cfg["tree_half_spacing_xy"][0] += 0.3
        trees, routes = layout(self.cfg)
        self.assertEqual(len(trees), 4)
        self.assertEqual(len(routes), 14)
        for a, b in zip(old, routes):
            if b.owners[1] in trees:
                self.assertAlmostEqual(abs(b.points[-1][0]) - abs(a.points[-1][0]), 0.3)
                self.assertEqual(a.points[0], b.points[0])

    def test_reject_impossible_bend(self):
        from regsolid_fw.cluster import layout

        self.cfg["jumper"]["bend"] = 0.8
        with self.assertRaises(ValueError):
            layout(self.cfg)

    def test_reject_collision(self):
        import gmsh

        from regsolid_fw.cluster import _audit_pairs

        gmsh.initialize()
        try:
            occ = gmsh.model.occ
            shapes = {
                "BED": occ.addBox(-2, -2, -1, 4, 4, 1),
                "A": occ.addBox(0, 0, 0, 1, 1, 1),
                "B": occ.addBox(0.5, 0.5, 0, 1, 1, 1),
            }
            occ.synchronize()
            with self.assertRaisesRegex(ValueError, "Unexpected contact"):
                _audit_pairs(shapes, [])
        finally:
            gmsh.finalize()

    def test_modified_field(self):
        from regsolid_fw.cluster import build_cluster

        with TemporaryDirectory() as tmp:
            config = Path(tmp) / "layout.json"
            out = Path(tmp) / "result"
            self.cfg["tree_recipe_mm"] = str(self.path.parent / self.cfg["tree_recipe_mm"])
            self.cfg["tree_half_spacing_xy"][0] = 7.8
            self.cfg["jumper"]["crest_z"] = 2.10
            config.write_text(json.dumps(self.cfg), encoding="utf8")
            build_cluster(config, out)
            report = json.loads((out / "audit.json").read_text())
            self.assertEqual(report["step_solids"], 24)
            self.assertEqual(report["ports_checked"], 26)
            self.assertGreaterEqual(len(report["contacts"]), 35)
            self.assertEqual(len(list(out.glob("*.stl"))), 24)
            self.assertEqual(report["pairs_checked"], 276)

    def test_network_export_on_relief(self):
        from regsolid_fw.cluster import build_cluster
        from regsolid_fw.cluster_terrain import ClusterTerrain

        with TemporaryDirectory() as tmp:
            config = Path(tmp) / "network.json"
            out = Path(tmp) / "result"
            c = dict(
                self.cfg,
                seabed_xyz=[19, 13, 0.75],
                spare_wells_xy=[],
                tree_recipe_mm=str(self.path.parent / self.cfg["tree_recipe_mm"]),
                equipment=[
                    {"id": "MX", "kind": "MANIFOLD", "xy": [-3, 0.4], "yaw_deg": 17},
                    {"id": "UX", "kind": "UTA", "xy": [2, 4], "yaw_deg": -21},
                ],
                wells_xy=[[6, 0], [5.1, -4]],
                well_yaw_deg=[45, 150],
                tree_ports_xyz=[[0, 0, 3.487]],
                keepouts_xy=[[1, -1, 2.5, 1]],
                clearance_m=0.08,
                terrain={
                    "mode": "undulating",
                    "resolution": [12, 9],
                    "slope_x": -0.02,
                    "gaussians": [
                        {"center_xy": [-4, 1], "sigma_xy": [2, 1], "height_m": 0.48, "yaw_deg": -20}
                    ],
                },
            )
            config.write_text(json.dumps(c), encoding="utf8")
            build_cluster(config, out)
            a = json.loads((out / "audit.json").read_text())
            ir = json.loads((out / "cluster_ir.json").read_text())
            self.assertEqual(a["config"], c)
            self.assertEqual((a["step_solids"], a["ports_checked"], a["route_count"]), (8, 6, 3))
            self.assertAlmostEqual(ir["base_z_m"]["XT-001"], ClusterTerrain(c).elevation(6, 0))
            tree_port = next(p for p in ir["ports"] if p["owner_unit_id"] == "XT-001")
            x, y, z = tree_port["face_center_xyz_m"]
            self.assertEqual([x, y], [6, 0])
            self.assertAlmostEqual(z, ir["base_z_m"]["XT-001"] + 3.487)
            self.assertEqual(ir["equipment"]["UX"]["yaw_deg"], -21)
            self.assertEqual(len({p["port_id"] for p in ir["ports"]}), 6)
            self.assertEqual(a["checked_route_pairs"], 3)
            self.assertEqual(a["route_route_contacts"], [])
            self.assertGreaterEqual(min(a["keepout_clearances_m"][0].values()), 0.08)
            self.assertLessEqual(max(a["contact_overlap_mm3"].values()), 0.001)
            self.assertEqual((out / "BED.stl").read_bytes(), (out / "BED_smooth.stl").read_bytes())
            for part in a["components"].values():
                self.assertEqual(
                    part["sha256"], hashlib.sha256((out / part["file"]).read_bytes()).hexdigest()
                )
            template = (out / "comsol_mesh_import_template.java").read_text(encoding="utf8")
            self.assertEqual(template.count("__OUTPUT_DIR__/"), 8)
            self.assertNotIn("BED_smooth", template)
