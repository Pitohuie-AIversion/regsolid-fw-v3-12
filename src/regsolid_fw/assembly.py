"""Remove shared caps only at witnessed, coplanar, physical STL joints.

Keep the audited per-unit triangles outside the two caps. All operations here
are on copies. The caller must weld and audit the actual binary STL on readback.
"""
from collections import defaultdict

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .kernel_manifold import concat_disjoint_components


# Same numerical scale as the CSG vertex weld. Never bridge a port policy gap.
PLANE_TOL_M = 2e-5


def _edges(face):
    a, b, c = map(int, face)
    return ((a, b), (b, c), (c, a))


def _patch(vertices, faces, seed, origin, normal):
    """Find the edge-connected coplanar cap containing the designated probe."""
    dist = (vertices - origin) @ normal
    selected = np.flatnonzero(np.all(np.abs(dist[faces]) <= PLANE_TOL_M, axis=1))
    adj = defaultdict(list)
    for i in selected:
        a, b, c = vertices[faces[i]]
        n = np.cross(b - a, c - a)
        if n @ normal <= (1 - 1e-7) * np.linalg.norm(n):
            continue
        for e in _edges(faces[i]):
            adj[tuple(sorted(e))].append(i)
    seen, todo = set(), [seed]
    while todo:
        i = todo.pop()
        if i in seen:
            continue
        seen.add(i)
        for e in _edges(faces[i]):
            neighbours = adj[tuple(sorted(e))]
            if i not in neighbours:
                raise ValueError("Witness is not on a coplanar mating cap")
            todo.extend(neighbours)
    rim = [edge for edge, ids in adj.items() if len(ids) == 1 and ids[0] in seen]
    if not rim:
        raise ValueError("Mating cap has no rim")
    return sorted(seen), rim


def _inside_segment(a, b, candidates):
    d = b - a
    if d @ d < 1e-18:
        raise ValueError("Collapsed rim edge")
    t = (candidates - a) @ d / (d @ d)
    on = np.linalg.norm(candidates - a - np.outer(t, d), axis=1) < 1e-9
    return candidates[[i for i in np.argsort(t) if on[i] and 1e-8 < t[i] < 1 - 1e-8]]


def _cap_join(vertices, faces, seed_a, seed_b, witness, removed, splits, caps):
    if not witness or witness["passed"] is not True or witness["gap_m"] > PLANE_TOL_M:
        raise ValueError("STL joint requires measured coplanar contact")
    center = witness["samples"][0]["host"]
    origin, n = map(np.asarray, (center["point_xyz_m"], center["normal_xyz"]))
    u = np.cross([0., 0., 1.], n)
    if np.linalg.norm(u) < 1e-6:
        raise ValueError("Only lateral mating caps are supported")
    u /= np.linalg.norm(u)
    basis = np.array([u, np.cross(n, u)])
    patches = [_patch(vertices, faces, seed_a, origin, n), _patch(vertices, faces, seed_b, origin, -n)]
    ids = np.unique(faces[patches[0][0] + patches[1][0]])
    xy = (vertices[ids] - origin) @ basis.T
    # Cluster near-identical stations on the two stepped flange profiles.
    for axis in xy.T:
        anchor = -np.inf
        for i in np.argsort(axis):
            if axis[i] - anchor > PLANE_TOL_M:
                anchor = axis[i]
            axis[i] = anchor
    coords = dict(zip(ids, xy))
    vertices[ids] = origin + xy @ basis
    polygons, rims = [], []
    for patch, rim in patches:
        if removed.intersection(patch):
            raise ValueError("Mating face reused")
        removed.update(patch)
        rims.extend(rim)
        poly = unary_union([Polygon([coords[k] for k in faces[i]]) for i in patch])
        if poly.geom_type != "Polygon" or not poly.is_valid or poly.is_empty:
            raise ValueError("Invalid mating face contour")
        polygons.append(poly)
    a, b = polygons
    if a.intersection(b).area <= 1e-10:
        raise ValueError("No common mating area")
    exposed = (a.difference(b), b.difference(a))
    cuts = np.unique(np.vstack([[coords[k] for edge in rims for k in edge],
                               shapely.get_coordinates(exposed)]), axis=0)
    for i, j in rims:
        points = _inside_segment(coords[i], coords[j], cuts)
        if len(points):
            splits[i, j] = origin + points @ basis

    def subdivide(ring):
        loop = list(ring.coords)
        pts = []
        for p, q in zip(loop, loop[1:]):
            pts.append(p)
            pts.extend(_inside_segment(np.asarray(p), np.asarray(q), cuts))
        return pts

    for sign, region in zip((1, -1), exposed):
        for part in shapely.get_parts(region):
            if part.is_empty or part.area == 0:
                continue
            poly = Polygon(subdivide(part.exterior), [subdivide(r) for r in part.interiors])
            for tri in shapely.constrained_delaunay_triangles(poly).geoms:
                face = origin + np.asarray(tri.exterior.coords)[:3] @ basis
                caps.append(face if tri.exterior.is_ccw == (sign > 0) else face[::-1])


def assemble_exterior(solids, connections):
    """Return triangles and expected shell count for the physical connection graph."""
    vertices, faces = concat_disjoint_components(list(solids.values()))
    offsets, parent, start = {}, {}, 0
    for uid, (_, f) in solids.items():
        offsets[uid], parent[uid] = start, uid
        start += len(f)

    def root(uid):
        while parent[uid] != uid:
            uid = parent[uid]
        return uid

    removed, splits, caps = set(), {}, []
    for link in connections:
        if link["connection_status"] == "RESERVED" and link["connection_mode"] == "reserved_layout":
            continue
        if link["connection_status"] != "CONNECTED" or link["connection_mode"] != "physical_mate":
            raise ValueError("Unverified physical STL joint")
        pipe = link["link_id"]
        for side in ("from", "to"):
            host = link[side + "_unit"]
            witness = link["local_face_" + side]
            seeds = witness["samples"][0]
            ia = offsets[host] + seeds["host"]["face_index"]
            ib = offsets[pipe] + seeds["pipe"]["face_index"]
            _cap_join(vertices, faces, ia, ib, witness, removed, splits, caps)
            parent[root(host)] = root(pipe)
    if not removed:
        return vertices, faces, len(solids)
    # Split adjacent side triangles at all newly introduced rim vertices.
    if splits:
        for i, face in enumerate(faces):
            if i in removed:
                continue
            edges = _edges(face)
            if not any(tuple(sorted(e)) in splits for e in edges):
                continue
            removed.add(i)
            ring = []
            for a, b in edges:
                ring.append(vertices[a])
                extra = splits.get(tuple(sorted((a, b))))
                if extra is not None:
                    ring.extend(extra if a < b else extra[::-1])
            center = vertices[face].mean(axis=0)
            caps.extend([center, a, b] for a, b in zip(ring, ring[1:] + ring[:1]))
    keep = np.delete(faces, sorted(removed), axis=0)
    if caps:
        extra = np.asarray(caps).reshape(-1, 3)
        keep = np.vstack([keep, len(vertices) + np.arange(len(extra)).reshape(-1, 3)])
        vertices = np.vstack([vertices, extra])
    return vertices, keep, len({root(k) for k in parent})
