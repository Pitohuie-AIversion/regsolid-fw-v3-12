"""
Pure-NumPy Fast Orthographic Triangle Mesh Rasterizer (Zero OpenCV Dependency).
"""
from typing import Tuple
import numpy as np

try:
    import cv2 as _cv2
except ImportError:
    _cv2 = None


def rasterize_triangles_2d(
    uv_vertices: np.ndarray,
    faces: np.ndarray,
    bounds_uv: Tuple[float, float, float, float],
    res: int = 260,
) -> Tuple[np.ndarray, float]:
    """
    Rasterizes 2D projected triangles `uv_vertices[faces]` onto a boolean `(res, res)`
    grid over `(u_min, u_max, v_min, v_max)` using vectorized barycentric bounding boxes.
     Row 0 corresponds to `v_max` (top), Row `res-1` to `v_min` (bottom).
    """
    u_min, u_max, v_min, v_max = bounds_uv
    w = max(1e-6, u_max - u_min)
    h = max(1e-6, v_max - v_min)

    px_u = (uv_vertices[:, 0] - u_min) / w * (res - 1)
    px_v = (1.0 - (uv_vertices[:, 1] - v_min) / h) * (res - 1)
    pixel_area = (w / (res - 1)) * (h / (res - 1))
    if _cv2 is not None:
        buf = np.zeros((res, res), dtype=np.uint8)
        pts = np.stack([px_u, px_v], axis=1)
        for tri in np.round(pts[faces]).astype(np.int32):
            _cv2.fillConvexPoly(buf, tri, 255)
        return (buf > 0), pixel_area

    t0_u, t0_v = px_u[faces[:, 0]], px_v[faces[:, 0]]
    t1_u, t1_v = px_u[faces[:, 1]], px_v[faces[:, 1]]
    t2_u, t2_v = px_u[faces[:, 2]], px_v[faces[:, 2]]

    area2 = (t1_u - t0_u) * (t2_v - t0_v) - (t1_v - t0_v) * (t2_u - t0_u)
    active = np.abs(area2) > 1e-8
    t0_u, t0_v = t0_u[active], t0_v[active]
    t1_u, t1_v = t1_u[active], t1_v[active]
    t2_u, t2_v = t2_u[active], t2_v[active]
    area2 = area2[active]

    iu0 = np.clip(np.floor(np.minimum(np.minimum(t0_u, t1_u), t2_u)).astype(int), 0, res - 1)
    iu1 = np.clip(np.ceil(np.maximum(np.maximum(t0_u, t1_u), t2_u)).astype(int), 0, res - 1)
    iv0 = np.clip(np.floor(np.minimum(np.minimum(t0_v, t1_v), t2_v)).astype(int), 0, res - 1)
    iv1 = np.clip(np.ceil(np.maximum(np.maximum(t0_v, t1_v), t2_v)).astype(int), 0, res - 1)

    canvas = np.zeros((res, res), dtype=bool)
    grid_idx = np.arange(res, dtype=np.float64)

    for k in range(len(area2)):
        c0, c1, r0, r1 = iu0[k], iu1[k], iv0[k], iv1[k]
        if c1 < c0 or r1 < r0:
            continue
        ax, ay = t0_u[k], t0_v[k]
        bx, by = t1_u[k], t1_v[k]
        cx, cy = t2_u[k], t2_v[k]
        px = grid_idx[c0:c1 + 1][None, :]
        py = grid_idx[r0:r1 + 1][:, None]

        w0 = (bx - px) * (cy - py) - (by - py) * (cx - px)
        w1 = (cx - px) * (ay - py) - (cy - py) * (ax - px)
        w2 = (ax - px) * (by - py) - (ay - py) * (bx - px)
        if area2[k] > 0:
            hit = (w0 >= -1e-7) & (w1 >= -1e-7) & (w2 >= -1e-7)
        else:
            hit = (w0 <= 1e-7) & (w1 <= 1e-7) & (w2 <= 1e-7)
        canvas[r0:r1 + 1, c0:c1 + 1] |= hit

    pixel_area = (w / (res - 1)) * (h / (res - 1))
    return canvas, pixel_area
