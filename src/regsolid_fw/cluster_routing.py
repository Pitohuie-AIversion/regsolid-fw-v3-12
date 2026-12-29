"""Rectilinear routing on a finite visibility grid, in scene coordinates."""

from bisect import bisect_left, bisect_right
from heapq import heappop, heappush
from math import inf, isfinite, nextafter


def _coordinates(values, size, name):
    try:
        coords = tuple(map(float, values))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid {name}") from exc
    if len(coords) != size or not all(map(isfinite, coords)):
        raise ValueError(f"Expected {size} finite coordinates for {name}")
    if size == 4 and (coords[0] > coords[2] or coords[1] > coords[3]):
        raise ValueError(f"Reversed limits in {name}")
    return coords


def _lanes(start, goal, spans, lower, upper, minimum):
    # Place lanes just outside closed obstacles. Shrink the 1 mm offset
    # inside narrow passages so the offset itself never closes a corridor.
    lanes = {start, goal}
    faces = sorted({p for span in spans for p in span} | {lower, upper, start, goal})
    for lo, hi in spans:
        left = bisect_left(faces, lo)
        right = bisect_right(faces, hi)
        if left:
            step = min(0.001, (lo - faces[left - 1]) / 3)
            lanes.add(min(lo - step, nextafter(lo, -inf)))
        if right < len(faces):
            step = min(0.001, (faces[right] - hi) / 3)
            lanes.add(max(hi + step, nextafter(hi, inf)))
    if minimum:
        # A small endpoint offset may require overshooting the target and
        # returning along a different lane to leave room for two elbows.
        for p in (start, goal):
            lanes.update((p - minimum - 0.001, p + minimum + 0.001))
    lanes.update((lower, upper))
    return sorted(p for p in lanes if isfinite(p) and lower <= p <= upper)


def _intersects_previous(path, end, axis):
    """Exclude non-adjacent crossings, including a return to the first leg."""
    lo, hi = sorted((path[-1][axis], end[axis]))
    cross = 1 - axis
    for a, b in zip(path, path[1:-1]):
        if (
            min(a[axis], b[axis]) <= hi
            and max(a[axis], b[axis]) >= lo
            and min(a[cross], b[cross]) <= end[cross] <= max(a[cross], b[cross])
        ):
            return True
    return False


def _clear_segment(a, b, boxes):
    """Check an axis-aligned segment against closed, already expanded boxes."""
    left, right = sorted((a[0], b[0]))
    bottom, top = sorted((a[1], b[1]))
    return not any(
        x0 <= right and x1 >= left and y0 <= top and y1 >= bottom
        for x0, y0, x1, y1 in boxes
    )


def choose_axis_route(start, end, obstacles=(), clearance=0.0, min_segment=0.0, *, bounds=None):
    """Find a simple XY polyline, preferring short paths and then few turns.

    Rectangles are (xmin, ymin, xmax, ymax). Clearance expands all four
    closed obstacle faces. Optional bounds limit the centre line inclusively.
    Each edge in the search is a *complete* straight segment between turns,
    strictly longer than min_segment. Only the given endpoints may coincide,
    in which case the result is a single point. Raises ValueError if no path
    is found on the visibility grid.
    """
    start = _coordinates(start, 2, "start")
    goal = _coordinates(end, 2, "end")
    clearance, minimum = _coordinates((clearance, min_segment), 2, "routing distances")
    if clearance < 0 or minimum < 0:
        raise ValueError("clearance and min_segment must be non-negative")
    limits = (-inf, -inf, inf, inf) if bounds is None else _coordinates(bounds, 4, "bounds")
    for x, y in (start, goal):
        if not (limits[0] <= x <= limits[2] and limits[1] <= y <= limits[3]):
            raise ValueError("Route endpoint outside bounds")
    boxes = []
    for obstacle in obstacles:
        x0, y0, x1, y1 = _coordinates(obstacle, 4, "obstacle")
        x0, y0, x1, y1 = x0 - clearance, y0 - clearance, x1 + clearance, y1 + clearance
        if x1 < limits[0] or x0 > limits[2] or y1 < limits[1] or y0 > limits[3]:
            continue
        if any(x0 <= x <= x1 and y0 <= y <= y1 for x, y in (start, goal)):
            raise ValueError("No collision-free Manhattan route: endpoint inside obstacle")
        boxes.append((x0, y0, x1, y1))
    if start == goal:
        return [start]

    # Straight and single-elbow paths attain the Manhattan lower bound
    # with the fewest possible turns. A* breaks ties at the goal by next
    # axis (X before Y), so try the path ending in a Y segment first.
    dx, dy = abs(goal[0] - start[0]), abs(goal[1] - start[1])
    if not dx or not dy:
        if max(dx, dy) > minimum and _clear_segment(start, goal, boxes):
            return [start, goal]
    elif min(dx, dy) > minimum:
        for elbow in ((goal[0], start[1]), (start[0], goal[1])):
            if _clear_segment(start, elbow, boxes) and _clear_segment(elbow, goal, boxes):
                return [start, elbow, goal]

    grid = [
        _lanes(start[i], goal[i], [(r[i], r[i + 2]) for r in boxes], limits[i], limits[i + 2], minimum)
        for i in (0, 1)
    ]
    # Compare lengths in integer nanometres so summing equal-length paths
    # in a different order cannot win a tie by introducing needless elbows.
    metric = [{p: round(p * 1e9) for p in lanes} for lanes in grid]

    # A* state includes the next axis. A short leg on one axis must not
    # discard a feasible approach to the same point from the other axis.
    queue = []
    best = {}
    for axis in (0, 1):
        heappush(queue, (0, 0, 0, start, axis, (start,)))
        best[start, axis] = (0, 0)
    while queue:
        _, legs, cost, point, axis, path = heappop(queue)
        if (cost, legs) != best[point, axis]:
            continue
        if point == goal:
            return list(path)

        # Clip the visible interval at the nearest obstacle in each
        # direction once, rather than testing every candidate edge.
        pos, fixed = point[axis], point[1 - axis]
        lo, hi = -inf, inf
        for box in boxes:
            if box[1 - axis] <= fixed <= box[3 - axis]:
                if box[axis + 2] < pos:
                    lo = max(lo, box[axis + 2])
                else:
                    hi = min(hi, box[axis])
        lanes = grid[axis]
        for p in lanes[bisect_right(lanes, lo) : bisect_left(lanes, hi)]:
            length = abs(p - pos)
            if length <= minimum:
                continue
            nxt = (fixed, p) if axis else (p, fixed)
            new = cost + abs(metric[axis][p] - metric[axis][pos])
            state = nxt, 1 - axis
            if (new, legs + 1) >= best.get(state, (inf, inf)):
                continue
            if minimum and _intersects_previous(path, nxt, axis):
                continue
            best[state] = new, legs + 1
            distance = abs(metric[0][nxt[0]] - metric[0][goal[0]]) + abs(
                metric[1][nxt[1]] - metric[1][goal[1]]
            )
            heappush(queue, (new + distance, legs + 1, new, nxt, 1 - axis, path + (nxt,)))
    raise ValueError("No collision-free Manhattan route")
