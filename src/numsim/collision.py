from itertools import islice

import numpy as np

from . import collisions as col
from . import fem, particles
from .scene import Frame

_DT = 1.0 / 60.0


def _candidates(start, end, vertices, elements, pad):
    lo = np.minimum(start, end)
    hi = np.maximum(start, end)
    overlap = np.all(
        (hi[vertices, None] + pad >= lo[elements].min(axis=1))
        & (lo[vertices, None] - pad <= hi[elements].max(axis=1)),
        axis=2,
    )
    overlap &= ~np.any(vertices[:, None, None] == elements, axis=2)
    i, j = np.nonzero(overlap)
    return vertices[i], j


def _edge_contacts(points, vertices, edges, gap):
    v, e = _candidates(points, points, vertices, edges, gap)
    a, b = points[edges[e]].transpose(1, 0, 2)
    alpha, foot, distance = col.point_segment_closest(points[v], a, b)
    order = distance.argsort()
    near = order[distance[order] < gap]
    _, first = np.unique(v[near], return_index=True)
    k = near[first]
    contacts = col.VertexEdgeContacts(
        v[k],
        e[k],
        alpha[k],
        distance[k],
        col.cross2(b[k] - a[k], points[v[k]] - a[k]) > 0,
    )
    return contacts, np.stack((points[v[k]], foot[k]), axis=1)


def _safe_fraction(start, end, vertices, edges):
    v, e = _candidates(start, end, vertices, edges, 0.0)
    fraction = 1.0
    for stencil in np.column_stack((v, edges[e])):
        hit = col.vertex_edge_impact_time(start[stencil], end[stencil])
        if hit is not None:
            fraction = min(fraction, 0.9 * hit)
    return fraction


def _planar_frames(body, rest, faces, velocity, bounds, gap, stiffness, pins=None):
    edges = col.oriented_surface_edges(faces)
    vertices = col.surface_vertices(edges)
    mesh = fem.unique_edges(faces)
    x, v = rest.ravel(), velocity.ravel()
    while True:
        points = x.reshape(-1, 2)
        contacts, lines = _edge_contacts(points, vertices, edges, gap)
        yield Frame(bounds, points, mesh, faces, contacts=lines)
        system = body
        damping = None
        if len(lines):
            stencils, weights = col.vertex_edge_stencils(edges, contacts)
            normals = col.unit_rows(lines[:, 0] - lines[:, 1])
            ks = stiffness * col.contact_weights(rest, edges, contacts)
            springs = col.PenaltySprings(stencils, weights, normals, ks, rest=gap)
            system = particles.SumSystem(body, springs)
            damping = -0.001 * springs.force_jacobian(x)
        end, v = particles.backward_euler_step(
            system, x, v, _DT, damping=damping, constraints=pins
        )
        fraction = _safe_fraction(points, end.reshape(-1, 2), vertices, edges)
        x = x + fraction * (end - x)
        v *= fraction


def letter_c(gravity: float = 9.8, stiffness: float = 4000.0):
    rest, faces, pinned = col.letter_c()
    body = fem.ElasticSystem(
        fem.TriangleMesh(rest, faces), fem.StableNeoHookean(100, 400)
    )
    pins = particles.Constraints(rest.size)
    for i in pinned:
        pins.pin(i)
    frames = _planar_frames(
        body,
        rest,
        faces,
        np.zeros_like(rest),
        (-0.18, -0.12, 1.18, 1.15),
        0.032,
        stiffness,
        pins,
    )
    for tick, frame in enumerate(frames):
        yield frame
        load = 0.45 + 0.55 * np.cos(2 * np.pi * tick / 210)
        body.weight[1::2] = -gravity * load * body.mass[1::2]


def block_pair(speed: float = 0.9, shift: float = 0.5):
    rest, faces = col.block_pair(gap=0.52, shift=shift)
    body = col.EdgeSpringBody(rest, faces, k=100.0)
    velocity = np.zeros_like(rest)
    velocity[:, 1] = np.where(rest[:, 1] < 0.75, speed, -speed)
    while True:
        frames = _planar_frames(
            body, rest, faces, velocity, (-0.55, -0.18, 1.25, 1.7), 0.065, 2400.0
        )
        yield from islice(frames, round(65 / speed))


def _face_impact(start, end, vertex, face, radius):
    a, b, c = start[face]
    motion = end[vertex] - start[vertex] - (end[face[0]] - a)
    t = 0.0
    while t <= 1.0:
        p = start[vertex] + t * motion
        _, q, distance = col.point_triangle_closest(p, a, b, c)
        if distance <= 1e-12:
            normal = col.unit_rows(np.cross(b - a, c - a))
        else:
            normal = (p - q) / distance
        approach = -motion @ normal
        if approach <= 0:
            return None
        if distance <= radius + 1e-10:
            return t, normal
        t += (distance - radius) / approach
    return None


def _paddle_step(points, faces, velocity, lift, radius, restitution):
    end = points.copy()
    end[0] += velocity * _DT
    end[1:, 1] += lift
    _, indices = _candidates(points, end, np.array([0]), faces, radius)
    earliest = None
    for face in faces[indices]:
        hit = _face_impact(points, end, 0, face, radius)
        if hit is not None and (earliest is None or hit[0] < earliest[0]):
            earliest = hit
    if earliest is not None:
        t, normal = earliest
        relative = velocity @ normal - lift / _DT * normal[1]
        impulse = -(1 + restitution) * relative * normal
        velocity = velocity + impulse
        end[0] += (1 - t) * _DT * impulse
    return end, velocity


def _face_lines(points, faces, gap):
    v, f = _candidates(points, points, np.arange(len(points)), faces, gap)
    closest = {}
    for i, j in zip(v, f):
        _, q, distance = col.point_triangle_closest(points[i], *points[faces[j]])
        if distance < gap and (i not in closest or distance < closest[i][0]):
            closest[i] = distance, q
    lines = [(points[i], q) for i, (_, q) in closest.items()]
    return np.asarray(lines).reshape(-1, 2, 3)


_TARGETS = {"interior": (0.15, -0.2), "edge": (0.85, 0.0), "corner": (0.84, 0.84)}


def vertex_face(
    speed: float = 1.5, target: str = "interior", restitution: float = 0.75
):
    radius = 0.12
    x, z = _TARGETS[target]
    faces = np.array([[1, 2, 3], [1, 3, 4]])
    edges = fem.unique_edges(faces)
    while True:
        points = np.array(
            [
                [x, 1.0, z],
                [-0.8, 0, -0.8],
                [-0.8, 0, 0.8],
                [0.8, 0, 0.8],
                [0.8, 0, -0.8],
            ]
        )
        velocity = np.array([0.0, -speed, 0.0])
        for tick in range(180):
            lines = _face_lines(points, faces, 1.6 * radius)
            yield Frame(
                (-1.55, -0.8, 1.55, 1.8),
                points,
                edges,
                faces,
                contacts=lines,
                dots=True,
            )
            lift = 0.14 * np.sin(4 * (tick + 1) * _DT) - points[1, 1]
            velocity[1] -= 4.0 * _DT
            points, velocity = _paddle_step(
                points, faces, velocity, lift, radius, restitution
            )
            if np.any(np.abs(points[0]) > 1.5) or points[0, 1] < -0.7:
                break


SCENES = {
    letter_c: {"gravity": (8.0, 12.0, 0.2), "stiffness": (3000.0, 6000.0, 250.0)},
    block_pair: {"speed": (0.5, 2.0, 0.1), "shift": (0.0, 0.8, 0.1)},
    vertex_face: {
        "speed": (0.5, 3.0, 0.1),
        "target": list(_TARGETS),
        "restitution": (0.4, 0.9, 0.05),
    },
}
