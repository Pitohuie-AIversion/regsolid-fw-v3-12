"""Sample a designated port on the two compiled world meshes, in SI metres.

These external-flow solids have filled end faces. The five probes test local
contact and orientation. They do not certify seal area or rule out interference
outside the probe points. Collision and topology checks remain separate.
"""
import math

import numpy as np


def _unit(vector):
    v = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(v))
    if v.shape != (3,) or not math.isfinite(norm) or norm == 0:
        raise ValueError("Expected a finite, nonzero 3D port normal")
    return v / norm


def port_face_witness(vertices, faces, point, direction):
    """Closest intersection along either sense of a line through point.

    Use signed Möller–Trumbore intersections. Keep the original facet winding
    for the normal check, including when the line hits a back-facing triangle.
    """
    p, d = np.asarray(point, dtype=float), _unit(direction)
    if not len(faces) or p.shape != (3,) or not np.isfinite(p).all():
        return None
    tri = np.asarray(vertices, dtype=float)[np.asarray(faces)]
    if not np.isfinite(tri).all():
        return None
    a = tri[:, 0]
    ab, ac = tri[:, 1] - a, tri[:, 2] - a
    h = np.cross(d, ac)
    det = np.einsum("ij,ij->i", ab, h)
    idx = np.flatnonzero(np.abs(det) > 1e-15)
    s = p - a[idx]
    q = np.cross(s, ab[idx])
    u = np.einsum("ij,ij->i", s, h[idx]) / det[idx]
    v = (q @ d) / det[idx]
    inside = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
    if not inside.any():
        return None
    idx = idx[inside]
    offsets = np.einsum("ij,ij->i", ac[idx], q[inside]) / det[idx]
    k = int(np.argmin(np.abs(offsets)))
    i, t = int(idx[k]), float(offsets[k])
    return {
        "face_index": i,
        "point_xyz_m": (p + t * d).tolist(),
        "normal_xyz": _unit(np.cross(ab[i], ac[i])).tolist(),
        "distance_m": abs(t),
        "signed_offset_m": t,
    }


def _angle(a, b):
    return math.degrees(math.atan2(float(np.linalg.norm(np.cross(a, b))), float(np.dot(a, b))))


def audit_port_mate(host_vertices, host_faces, pipe_vertices, pipe_faces,
                    host_port, pipe_port, mesh_tol_m, angle_tol_deg):
    """Probe the common port disk, measuring each surface and their separation.

    host_port and pipe_port are the corresponding semantic_ports_world records.
    Missing samples yield null aggregate measurements. A porous approximation
    cannot provide evidence of a physical joint, irrespective of its offset.
    """
    result = {
        "passed": False,
        "gap_m": None,
        "angle_deg": None,
        "witness_xyz_m": None,
        "is_virtual": bool(host_port.get("is_virtual_lod_proxy") or pipe_port.get("is_virtual_lod_proxy")),
        "reason": "",
        "samples": [],
    }
    if result["is_virtual"]:
        result["reason"] = "Virtual LOD proxy cannot verify a physical mating face"
        return result

    host_center = np.asarray(host_port["face_center_xyz_m"], dtype=float)
    pipe_center = np.asarray(pipe_port["face_center_xyz_m"], dtype=float)
    try:
        n = _unit(host_port["outward_normal_xyz"])
        m = _unit(pipe_port["outward_normal_xyz"])
    except ValueError as exc:
        result["reason"] = str(exc)
        return result
    bores = (float(host_port["nominal_bore_m"]), float(pipe_port["nominal_bore_m"]))
    if (host_center.shape != (3,) or pipe_center.shape != (3,)
            or not np.isfinite([host_center, pipe_center]).all()
            or any(not math.isfinite(b) or b <= 0 for b in bores)
            or not math.isfinite(mesh_tol_m) or mesh_tol_m < 0
            or not 0 <= angle_tol_deg <= 180):
        result["reason"] = "Invalid port geometry or tolerances"
        return result

    # Sample halfway from the axis to the smaller nominal bore radius.
    radius = 0.25 * min(bores)
    u = _unit(np.cross(n, np.eye(3)[np.argmin(np.abs(n))]))
    v = np.cross(n, u)
    for offset in (np.zeros(3), u, -u, v, -v):
        origin = host_center + radius * offset
        h = port_face_witness(host_vertices, host_faces, origin, n)
        p = port_face_witness(pipe_vertices, pipe_faces, origin, n)
        sample = {"origin_xyz_m": origin.tolist(), "host": h, "pipe": p}
        result["samples"].append(sample)
        if h is None or p is None:
            result["reason"] = "Missing surface at a designated port probe"
            continue
        nh, npip = np.asarray(h["normal_xyz"]), np.asarray(p["normal_xyz"])
        sample["gap_m"] = abs(p["signed_offset_m"] - h["signed_offset_m"])
        sample["angle_deg"] = max(_angle(nh, n), _angle(npip, m), _angle(nh, -npip), _angle(n, -m))
        sample["face_position_error_m"] = max(
            h["distance_m"], abs(float(np.dot(np.asarray(p["point_xyz_m"]) - pipe_center, m)))
        )

    if result["reason"]:
        return result
    worst = max(result["samples"], key=lambda s: s["gap_m"])
    result["witness_xyz_m"] = worst["host"]["point_xyz_m"]
    for key in ("gap_m", "angle_deg", "face_position_error_m"):
        result[key] = max(s[key] for s in result["samples"])
    if not all(math.isfinite(result[key]) for key in ("gap_m", "angle_deg", "face_position_error_m")):
        result["reason"] = "Non-finite local surface measurement"
    elif result["face_position_error_m"] > mesh_tol_m:
        result["reason"] = "Compiled surface displaced from declared port plane"
    elif result["gap_m"] > mesh_tol_m:
        result["reason"] = "Local separation exceeds mesh tolerance"
    elif result["angle_deg"] > angle_tol_deg:
        result["reason"] = "Compiled face normal mismatch"
    else:
        result["passed"] = True
    return result
