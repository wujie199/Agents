"""Small planar geometry toolkit for road plan drawings (pure Python, metres)."""
from __future__ import annotations

from math import ceil, cos, floor, hypot, radians, sin
from typing import Sequence

Point = tuple[float, float]


def add(a: Point, b: Point) -> Point:
    return (a[0] + b[0], a[1] + b[1])


def sub(a: Point, b: Point) -> Point:
    return (a[0] - b[0], a[1] - b[1])


def mul(a: Point, k: float) -> Point:
    return (a[0] * k, a[1] * k)


def dot(a: Point, b: Point) -> float:
    return a[0] * b[0] + a[1] * b[1]


def cross(a: Point, b: Point) -> float:
    return a[0] * b[1] - a[1] * b[0]


def dist(a: Point, b: Point) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])


def norm(v: Point) -> Point:
    length = hypot(v[0], v[1])
    return (v[0] / length, v[1] / length) if length > 1e-12 else (1.0, 0.0)


def left_normal(v: Point) -> Point:
    return (-v[1], v[0])


def lerp(a: Point, b: Point, t: float) -> Point:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def polar(center: Point, radius: float, angle_deg: float) -> Point:
    rad = radians(angle_deg)
    return (center[0] + radius * cos(rad), center[1] + radius * sin(rad))


def arc_points(cx: float, cy: float, r: float, a0: float, a1: float, n: int | None = None) -> list[Point]:
    """Sample a circular arc (degrees, CCW inclusive of both ends)."""
    if n is None:
        n = max(8, int(abs(a1 - a0) / 4.0) + 1)
    out: list[Point] = []
    for i in range(n + 1):
        a = radians(a0 + (a1 - a0) * i / n)
        out.append((cx + r * cos(a), cy + r * sin(a)))
    return out


def signed_area(points: Sequence[Point]) -> float:
    total = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return total / 2.0


def polyline_length(points: Sequence[Point]) -> float:
    return sum(dist(points[i], points[i + 1]) for i in range(len(points) - 1))


def stations(points: Sequence[Point], step: float) -> list[tuple[Point, Point, float]]:
    """Sample ``(position, unit tangent, chainage)`` every ``step`` metres along a polyline."""
    if step <= 0 or len(points) < 2:
        return []
    out: list[tuple[Point, Point, float]] = []
    total = 0.0
    next_s = 0.0
    for i in range(len(points) - 1):
        a, b = points[i], points[i + 1]
        seg = dist(a, b)
        if seg <= 1e-9:
            continue
        t = norm(sub(b, a))
        while next_s <= total + seg + 1e-9:
            s = max(0.0, min(next_s - total, seg))
            out.append((lerp(a, b, s / seg), t, next_s))
            next_s += step
        total += seg
    return out


def _line_intersect(p: Point, r: Point, q: Point, s: Point) -> Point | None:
    denom = cross(r, s)
    if abs(denom) < 1e-9:
        return None
    t = cross(sub(q, p), s) / denom
    return add(p, mul(r, t))


def offset_polyline(points: Sequence[Point], distance: float, *, closed: bool = False) -> list[Point]:
    """Offset a polyline/polygon by ``distance`` (positive = left side of travel)."""
    pts: list[Point] = []
    for p in points:
        q = (float(p[0]), float(p[1]))
        if not pts or dist(q, pts[-1]) > 1e-9:
            pts.append(q)
    if closed and len(pts) > 1 and dist(pts[0], pts[-1]) <= 1e-9:
        pts.pop()
    n = len(pts)
    if n < 2 or abs(distance) < 1e-12:
        return pts

    if not closed:
        dirs = [norm(sub(pts[i + 1], pts[i])) for i in range(n - 1)]
        normals = [left_normal(d) for d in dirs]
        out: list[Point] = [add(pts[0], mul(normals[0], distance))]
        for i in range(1, n - 1):
            n_prev, n_next = normals[i - 1], normals[i]
            if abs(cross(n_prev, n_next)) < 1e-6:
                out.append(add(pts[i], mul(n_next, distance)))
                continue
            v_prev = add(pts[i], mul(n_prev, distance))
            v_next = add(pts[i], mul(n_next, distance))
            inter = _line_intersect(v_prev, dirs[i - 1], v_next, dirs[i])
            out.append(inter if inter is not None else mul(add(v_prev, v_next), 0.5))
        out.append(add(pts[-1], mul(normals[-1], distance)))
        return out

    segs = [norm(sub(pts[(i + 1) % n], pts[i])) for i in range(n)]
    normals = [left_normal(d) for d in segs]
    out: list[Point] = []
    for i in range(n):
        n_prev, n_next = normals[(i - 1) % n], normals[i]
        if abs(cross(n_prev, n_next)) < 1e-6:
            out.append(add(pts[i], mul(n_next, distance)))
            continue
        v_prev = add(pts[i], mul(n_prev, distance))
        v_next = add(pts[i], mul(n_next, distance))
        inter = _line_intersect(v_prev, segs[(i - 1) % n], v_next, segs[i])
        out.append(inter if inter is not None else mul(add(v_prev, v_next), 0.5))
    return out


def outward_offset(points: Sequence[Point], distance: float) -> list[Point]:
    """Offset a closed polygon outwards regardless of winding direction."""
    sign = 1.0 if signed_area(points) < 0 else -1.0
    return offset_polyline(points, sign * distance, closed=True)


def hatch_lines(polygon: Sequence[Point], spacing: float, angle_deg: float = 45.0) -> list[tuple[Point, Point]]:
    """Scan-line hatch segments clipped (even-odd) inside a polygon."""
    if spacing <= 0 or len(polygon) < 3:
        return []
    a = radians(angle_deg)
    ca, sa = cos(a), sin(a)
    # rotate into hatch frame: lines become horizontal
    rot = [(x * ca + y * sa, -x * sa + y * ca) for x, y in polygon]
    ys = [p[1] for p in rot]
    ymin, ymax = min(ys), max(ys)
    if ymax - ymin < 1e-9:
        return []
    k0 = floor(ymin / spacing) + 1
    k1 = ceil(ymax / spacing) - 1
    if k1 - k0 > 4000:
        return []
    n = len(rot)
    segments: list[tuple[Point, Point]] = []
    for k in range(k0, k1 + 1):
        y = k * spacing
        xs: list[float] = []
        for i in range(n):
            x1, y1 = rot[i]
            x2, y2 = rot[(i + 1) % n]
            if (y1 <= y < y2) or (y2 <= y < y1):
                t = (y - y1) / (y2 - y1)
                xs.append(x1 + t * (x2 - x1))
        xs.sort()
        for j in range(0, len(xs) - 1, 2):
            xa, xb = xs[j], xs[j + 1]
            if xb - xa <= 1e-6:
                continue
            p1 = (xa * ca - y * sa, xa * sa + y * ca)
            p2 = (xb * ca - y * sa, xb * sa + y * ca)
            segments.append((p1, p2))
    return segments
