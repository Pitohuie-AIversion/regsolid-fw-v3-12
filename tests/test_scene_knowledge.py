"""Regression checks for the offline scene atlas and its geometric snapshots."""

import json
import re
import unittest
from copy import deepcopy
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit

from scripts import scene_knowledge as kb


RELIEF = "configs/regularized/cluster_relief.json"
DENSE = "configs/regularized/cluster_dense.json"
FLAT = "configs/regularized/cluster.json"


class DocumentLinks(HTMLParser):
    """Collect HTML attributes, including inline markup in the Markdown guides."""

    def __init__(self, path):
        super().__init__()
        self.links = []
        self.anchors = set()
        text = path.read_text(encoding="utf8")
        self.feed(text)
        self.close()
        if path.suffix == ".md":
            self.links.extend(re.findall(r"\]\(([^)]+)\)", text))
            for heading in re.findall(r"^#{1,6} +(.+)$", text, re.MULTILINE):
                self.anchors.add(re.sub(r"[^\w -]", "", heading.lower()).replace(" ", "-"))

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ("href", "src") and value:
                self.links.append(value)
            elif key == "id" and value:
                self.anchors.add(value)


class ScenePublicationTests(unittest.TestCase):
    def test_publication_includes_all_formats_and_matches_files(self):
        manifest = json.loads((kb.DATA / "publication.json").read_bytes(), object_pairs_hook=kb.unique)
        expected = {f"docs/{kb.STEM}.{suffix}" for suffix in ("md", "html", "pdf")}
        self.assertTrue(expected <= manifest.keys(), expected - manifest.keys())
        for key, checksum in manifest.items():
            with self.subTest(file=key):
                self.assertEqual(kb.digest(kb.file_path(key)), checksum)

    def test_relative_files_and_fragments(self):
        for name in ("README.md", "docs/knowledge/README.md", f"docs/{kb.STEM}.md", f"docs/{kb.STEM}.html"):
            path = kb.file_path(name)
            doc = DocumentLinks(path)
            self.assertTrue(doc.links, name)
            for href in doc.links:
                url = urlsplit(href)
                if url.scheme in ("http", "https") or url.netloc:
                    continue
                with self.subTest(document=name, link=href):
                    self.assertFalse(url.scheme)
                    target = kb.file_path(path.parent / unquote(url.path)) if url.path else path
                    if url.fragment:
                        linked = doc if path == target else DocumentLinks(target)
                        self.assertIn(unquote(url.fragment), linked.anchors)


class SceneKnowledgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = kb.load()
        cls.data, cls.snapshots, cls.modules, cls.scenarios = cls.bundle

    def test_catalogs_match_examples_and_scene_fixtures(self):
        self.assertEqual(self.modules.keys(), self.data["modules"].keys())
        self.assertEqual(self.scenarios.keys(), self.data["scenario_modules"].keys())
        self.assertEqual(self.snapshots.keys(), self.data["examples"].keys())
        fixtures = self.data["scene_configs"]
        self.assertIn("configs/scenes/flat_seabed_single_tree_comsol_scene.json", fixtures)
        self.assertEqual(
            {k for k, v in fixtures.items() if v["negative"]},
            {"configs/scenes/negative_validation_failure_injection_scene.json"},
        )

    def test_scenario_lookup_links_geometry_without_returning_all_neighbors(self):
        (record,) = kb.lookup(*self.bundle, "scn-015")
        self.assertEqual(record["architecture"], "subsea_cluster")
        self.assertIn("MOD-015", record["modules"])
        self.assertEqual(set(record["examples"]), set(self.snapshots))
        self.assertIn(RELIEF, record["examples"])
        self.assertIn(DENSE, record["examples"])
        (module,) = kb.lookup(*self.bundle, "MOD-015")
        self.assertIn("SCN-015", module["scenarios"])

    def test_config_lookup_includes_routing(self):
        (record,) = kb.lookup(*self.bundle, "cluster_relief.json")
        self.assertEqual(record["config"], RELIEF)
        self.assertEqual(record["units"]["MAN"][0], "MANIFOLD")
        self.assertIn(["F-EAST", "flowline", "MAN", "EAST"], record["routes"])
        self.assertEqual([row["config"] for row in kb.lookup(*self.bundle, "F-EAST")], [RELIEF])

    def test_broken_references_and_unsupported_claims(self):
        for group, uid, field, value in [
            ("scenario_modules", "SCN-015", None, ["MOD-999"]),
            ("modules", "MOD-015", "refs", ["missing"]),
            ("modules", "MOD-015", "status", "solved"),
            ("modules", "MOD-015", "configs", []),
            ("examples", RELIEF, "scenario", "SCN-999"),
            ("examples", RELIEF, "layout", "missing"),
            ("scene_configs", "configs/scenes/negative_validation_failure_injection_scene.json", "negative", False),
        ]:
            with self.subTest(group=group, uid=uid, field=field):
                data = deepcopy(self.data)
                if field is None:
                    data[group][uid] = value
                else:
                    data[group][uid][field] = value
                with self.assertRaises(ValueError):
                    kb.validate(data, self.snapshots, self.modules, self.scenarios)

    def test_snapshots_must_match_configuration_and_recipe(self):
        entry = self.snapshots[RELIEF]
        for field in ("config_sha256", "recipe_sha256"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                kb.check_snapshot(RELIEF, {**entry, field: "0" * 64})
        with self.assertRaises(ValueError):
            kb.validate(self.data, {**self.snapshots, "orphan.json": entry}, self.modules, self.scenarios)

    def test_boundary_control_lines_use_one_port_each(self):
        for key in (FLAT, "configs/regularized/cluster_undulating.json"):
            with self.subTest(config=key):
                entry = self.snapshots[key]
                self.assertCountEqual(
                    [r for r in entry["routes"] if r[3] is None],
                    [["I-S", "control", "UTA", None], ["I-N", "control", "UTA", None]],
                )
                self.assertEqual(len(entry["routes"]), 14)
                self.assertEqual(entry["ports_checked"], 26)
                kb.check_snapshot(key, entry)
                with self.assertRaises(ValueError):
                    kb.check_snapshot(key, {**entry, "ports_checked": 28})

    def test_boundary_exceptions_are_limited_to_the_two_legacy_uta_cables(self):
        for key, rid, replacement in [
            (FLAT, "I-S", ["I-S", "control", "MAN", None]),
            (FLAT, "I-N", ["I-N", "jumper", "UTA", None]),
            (FLAT, "I-N", ["I-N", "control", "UTA", "MAN"]),
            (FLAT, "U-N", ["U-N", "control", "UTA", None]),
            (DENSE, "U-UTA", ["I-S", "control", "UTA", None]),
        ]:
            with self.subTest(config=key, route=replacement):
                entry = deepcopy(self.snapshots[key])
                route = next(r for r in entry["routes"] if r[0] == rid)
                route[:] = replacement
                # Keep totals consistent so only the boundary rule can reject this edit.
                entry["ports_checked"] = sum(1 + (r[3] is not None) for r in entry["routes"])
                with self.assertRaisesRegex(ValueError, "boundary"):
                    kb.check_snapshot(key, entry)

    def test_route_must_use_existing_distinct_endpoints(self):
        for endpoint in ("MISSING", "MAN", None):
            with self.subTest(end=endpoint):
                entry = deepcopy(self.snapshots[RELIEF])
                route = next(r for r in entry["routes"] if r[0] == "F-EAST")
                route[3] = endpoint
                if endpoint is None:
                    entry["ports_checked"] -= 1
                with self.assertRaises(ValueError):
                    kb.check_snapshot(RELIEF, entry)

    def test_unconnected_tree_rejected_even_when_counts_match(self):
        entry = deepcopy(self.snapshots[RELIEF])
        route = next(r for r in entry["routes"] if r[3] == "XT-001")
        route[3] = "XT-002"
        with self.assertRaises(ValueError):
            kb.check_snapshot(RELIEF, entry)

    def test_published_counts_and_clearance_settings(self):
        fields = ("step_solids", "ports_checked", "checked_route_pairs", "required_route_clearance_m")
        for key, values in [(RELIEF, (32, 30, 105, 0.065)), (DENSE, (70, 66, 528, 0.060))]:
            entry = self.snapshots[key]
            for field, expected in zip(fields, values):
                with self.subTest(config=key, field=field):
                    self.assertEqual(entry[field], expected)
                    with self.assertRaises(ValueError):
                        kb.check_snapshot(key, {**entry, field: expected + 1})

    def test_route_paths_require_one_finite_xyz_polyline_per_route(self):
        entry = self.snapshots[RELIEF]
        paths = entry["paths_xyz_m"]
        self.assertEqual(set(paths), {route[0] for route in entry["routes"]})
        for points in [
            [], [[1, 2, 3]], [[1, 2, 3], [4, 5]],
            [[1, 2, 3], [4, 5, float("nan")]], [[1, 2, 3], [4, 5, True]],
        ]:
            with self.subTest(points=points), self.assertRaisesRegex(ValueError, "path"):
                kb.check_snapshot(RELIEF, {**entry, "paths_xyz_m": {**paths, "F-EAST": points}})
        with self.assertRaisesRegex(ValueError, "paths"):
            kb.check_snapshot(RELIEF, {**entry, "paths_xyz_m": {}})


if __name__ == "__main__":
    unittest.main()
