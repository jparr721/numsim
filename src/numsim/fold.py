from itertools import count

import numpy as np

from .collision import _candidates, _face_impact
from .fem import grid_mesh, unique_edges
from .scene import Frame


def folded_sheet(
    gravity: float = 10.0,
    tension: float = 50.0,
    thickness: float = 0.06,
    restitution: float = 0.4,
):
    width, rows = 5, 7
    _, faces = grid_mesh(width, 2 * rows)
    base = faces[: 2 * (width - 1) * (rows - 1)]
    top = faces[-len(base) :]
    edges = unique_edges(top)
    offset = rows * width
    fixed = offset + width
    moving = np.arange(fixed, 2 * offset)
    x = np.r_[np.linspace(0.95, -0.8, rows), np.linspace(-0.8, 0.75, rows)]
    z = np.tile(np.linspace(-0.55, 0.55, width), 2 * rows)
    z[offset + width :] *= 0.88
    y = np.repeat([0.0, 0.65], offset)
    points = np.column_stack((x.repeat(width), y, z))
    dt = 1 / 60
    velocity = np.zeros(len(y))
    lines = []
    for tick in count():
        yield Frame(
            (-1.3, -0.95, 1.3, 1.65),
            points,
            faces=faces,
            contacts=np.asarray(lines).reshape(-1, 2, 3),
        )
        i, j = edges.T
        force = tension * (points[j, 1] - points[i, 1])
        acceleration = np.bincount(i, force, len(y)) - np.bincount(j, force, len(y))
        load = gravity * (0.4 + 0.6 * np.cos(tick * dt * 3.0))
        acceleration -= 1.5 * velocity + load + 6 * (points[:, 1] - y)
        velocity[moving] += dt * acceleration[moving]
        end = points.copy()
        end[:, 1] += dt * velocity
        vertices, ids = _candidates(points, end, moving, base, thickness)
        lines = []
        for v, face in zip(vertices, base[ids]):
            if end[v, 1] >= thickness:
                continue
            impact = _face_impact(points, end, v, face, thickness)
            if impact is None:
                continue
            t, normal = impact
            if abs(normal[1] - 1) > 1e-8:
                continue
            foot = points[v].copy()
            foot[1] = 0.0
            hit = foot + thickness * normal
            lines.append([hit, foot])
            velocity[v] *= -restitution
            end[v, 1] = thickness + (1 - t) * dt * velocity[v]
        points = end


SCENES = {
    folded_sheet: {
        "gravity": (8.0, 12.0, 0.5),
        "tension": (30.0, 80.0, 5.0),
        "thickness": (0.03, 0.1, 0.01),
        "restitution": (0.0, 0.8, 0.05),
    }
}
