from typing import Protocol

import numpy as np


class System(Protocol):
    mass: np.ndarray

    def forces(self, x: np.ndarray, v: np.ndarray) -> np.ndarray: ...

    def force_jacobian(self, x: np.ndarray) -> np.ndarray: ...


def lumped_mass(particle_masses, dim=2):
    return np.repeat(np.asarray(particle_masses, float), dim)


def kinetic_energy(mass, v):
    return 0.5 * np.dot(v, mass * v)


class Gravity:
    def __init__(self, mass, g=(0.0, -9.8)):
        self.mass = np.asarray(mass, float)
        self.g = np.asarray(g, float)

    def forces(self, x, v):
        n = len(x) // len(self.g)
        return self.mass * np.tile(self.g, n)

    def force_jacobian(self, x):
        return np.zeros((len(x), len(x)))


class ForceField:
    def __init__(self, mass, field, dim=2, h=1e-6):
        self.mass = np.asarray(mass, float)
        self.field = field
        self.dim = dim
        self.h = h

    def forces(self, x, v):
        return self.field(x.reshape(-1, self.dim)).ravel()

    def force_jacobian(self, x):
        d, h = self.dim, self.h
        p = x.reshape(-1, d)
        jac = np.zeros((len(x), len(x)))
        for k in range(d):
            e = np.zeros(d)
            e[k] = h
            col = (self.field(p + e) - self.field(p - e)) / (2 * h)
            for i in range(len(p)):
                jac[d * i : d * i + d, d * i + k] = col[i]
        return jac


def forward_euler_step(system, x, v, dt, *, damping=None, symplectic=False):
    f = system.forces(x, v)
    if damping is not None:
        f = f - damping @ v
    v_new = v + dt * f / system.mass
    x_new = x + dt * (v_new if symplectic else v)
    return x_new, v_new


def symplectic_euler_step(system, x, v, dt, *, damping=None):
    return forward_euler_step(system, x, v, dt, damping=damping, symplectic=True)


def backward_euler_step(system, x, v, dt, *, damping=None, constraints=None):
    K = system.force_jacobian(x)
    A = np.diag(system.mass) - dt**2 * K
    if damping is not None:
        A = A + dt * damping
    f = system.forces(x, v)
    b = dt**2 * f + dt * system.mass * v
    if constraints is None:
        dx = np.linalg.solve(A, b)
    else:
        dx = constraints.filtered_solve(A, b)
    return x + dx, dx / dt


def element_dofs(indices, dim=2):
    idx = np.asarray(indices, int)
    return (dim * idx[:, None] + np.arange(dim)).ravel()


class EnergyDensity(Protocol):
    def psi(self, xe: np.ndarray) -> float: ...

    def gradient(self, xe: np.ndarray) -> np.ndarray: ...

    def hessian(self, xe: np.ndarray) -> np.ndarray: ...


def clamp_negative_eigenvalues(h):
    vals, vecs = np.linalg.eigh(h)
    return (vecs * np.maximum(vals, 0.0)) @ vecs.T


class EnergySystem:
    def __init__(self, mass, elements, dim=2, project=False):
        self.mass = np.asarray(mass, float)
        self.dim = dim
        self.project = project
        self.elements = [
            (element_dofs(idx, dim), float(a), dens) for idx, a, dens in elements
        ]

    def energy(self, x):
        return float(sum(a * dens.psi(x[dofs]) for dofs, a, dens in self.elements))

    def forces(self, x, v):
        f = np.zeros(len(x))
        for dofs, a, dens in self.elements:
            f[dofs] -= a * dens.gradient(x[dofs])
        return f

    def force_jacobian(self, x):
        jac = np.zeros((len(x), len(x)))
        for dofs, a, dens in self.elements:
            hess = dens.hessian(x[dofs])
            if self.project:
                hess = clamp_negative_eigenvalues(hess)
            jac[np.ix_(dofs, dofs)] -= a * hess
        return jac


class ZeroLengthSpring:
    def __init__(self, k=1.0):
        self.k = float(k)

    def psi(self, xe):
        half = len(xe) // 2
        u = xe[half:] - xe[:half]
        return 0.5 * self.k * float(u @ u)

    def gradient(self, xe):
        half = len(xe) // 2
        g = self.k * (xe[half:] - xe[:half])
        return np.concatenate([-g, g])

    def hessian(self, xe):
        b = self.k * np.eye(len(xe) // 2)
        return np.block([[b, -b], [-b, b]])


class RestLengthSpring:
    def __init__(self, k=1.0, rest_length=1.0):
        self.k = float(k)
        self.rest_length = float(rest_length)

    def psi(self, xe):
        half = len(xe) // 2
        u = xe[half:] - xe[:half]
        error = np.linalg.norm(u) - self.rest_length
        return 0.5 * self.k * error**2

    def gradient(self, xe):
        half = len(xe) // 2
        u = xe[half:] - xe[:half]
        length = np.linalg.norm(u)
        g = self.k * (length - self.rest_length) * u / length
        return np.concatenate([-g, g])

    def hessian(self, xe):
        half = len(xe) // 2
        u = xe[half:] - xe[:half]
        length = np.linalg.norm(u)
        along = np.outer(u, u) / length**2
        across = np.eye(half) - along
        scale = 1.0 - self.rest_length / length
        b = self.k * (along + scale * across)
        return np.block([[b, -b], [-b, b]])


class SumSystem:
    def __init__(self, *systems):
        self.systems = systems
        masses = [
            np.asarray(s.mass, float)
            for s in systems
            if getattr(s, "mass", None) is not None
        ]
        if not masses:
            raise ValueError("no part of the sum has a mass")
        m0 = masses[0]
        for m in masses[1:]:
            same = m.shape == m0.shape and np.allclose(m, m0)
            if not same:
                raise ValueError("the parts have different masses")
        self.mass = m0

    def forces(self, x, v):
        return sum(s.forces(x, v) for s in self.systems)

    def force_jacobian(self, x):
        return sum(s.force_jacobian(x) for s in self.systems)


class AnchorSprings:
    def __init__(self, mass, indices, targets, k, dim=2):
        self.mass = np.asarray(mass, float)
        self.dofs = element_dofs(indices, dim)
        self.targets = np.asarray(targets, float).ravel()
        self.k = float(k)

    def energy(self, x):
        r = x[self.dofs] - self.targets
        return 0.5 * self.k * float(r @ r)

    def forces(self, x, v):
        f = np.zeros(len(x))
        f[self.dofs] = -self.k * (x[self.dofs] - self.targets)
        return f

    def force_jacobian(self, x):
        jac = np.zeros((len(x), len(x)))
        jac[self.dofs, self.dofs] = -self.k
        return jac


def spring_grid(nx, ny, spacing):
    i, j = np.indices((nx, ny))
    points = spacing * np.stack([i.ravel(), j.ravel()], axis=1)
    ids = np.arange(nx * ny).reshape(nx, ny)

    def pairs(first, second):
        return np.stack([first.ravel(), second.ravel()], axis=1)

    edges = np.concatenate(
        [
            pairs(ids[:-1, :], ids[1:, :]),
            pairs(ids[:, :-1], ids[:, 1:]),
            pairs(ids[:-1, :-1], ids[1:, 1:]),
            pairs(ids[1:, :-1], ids[:-1, 1:]),
        ]
    )
    return points.astype(float), edges


def hanging_sheet(
    nx=7, ny=5, spacing=0.25, c=2.5, total_mass=1.0, anchor_k=1000.0, g=(0.0, -9.8)
):
    points, edges = spring_grid(nx, ny, spacing)
    n = len(points)
    mass = lumped_mass(np.full(n, total_mass / n))
    springs = []
    for e in edges:
        rest = np.linalg.norm(points[e[1]] - points[e[0]])
        density = RestLengthSpring(c / rest**2, rest)
        springs.append((e, rest, density))
    corners = [ny - 1, n - 1]
    parts = (
        EnergySystem(mass, springs, project=True),
        AnchorSprings(mass, corners, points[corners], anchor_k),
        Gravity(mass, g),
    )
    return SumSystem(*parts), points.ravel(), edges


def spring_triangle(side=2.0, k=2.5, mass=1.0):
    height = 0.5 * np.sqrt(3.0) * side
    x = np.array([-side / 2, 0.0, side / 2, 0.0, 0.0, height])
    spring = RestLengthSpring(k, side)
    edges = [(0, 1), (1, 2), (2, 0)]
    system = EnergySystem(
        lumped_mass([mass] * 3), [(e, side, spring) for e in edges], project=True
    )
    return system, x


def simulate(system, x, v, dt, steps, step=backward_euler_step, **options):
    xs, vs = [x], [v]
    for _ in range(steps):
        x, v = step(system, x, v, dt, **options)
        xs.append(x)
        vs.append(v)
    return np.array(xs), np.array(vs)


def highest_frequency(system, x):
    s = 1.0 / np.sqrt(system.mass)
    stiff = -system.force_jacobian(x) * np.outer(s, s)
    top = np.linalg.eigvalsh(stiff).max()
    return float(np.sqrt(max(top, 0.0)))


def signed_triangle_areas(x, triangles):
    p = x.reshape(-1, 2)[np.asarray(triangles)]
    u = p[:, 1] - p[:, 0]
    q = p[:, 2] - p[:, 0]
    return 0.5 * (u[:, 0] * q[:, 1] - u[:, 1] * q[:, 0])


class Constraints:
    def __init__(self, n_dofs, dim=2):
        self.dim = dim
        self.S = np.eye(n_dofs)
        self.z = np.zeros(n_dofs)
        self.reaction = np.zeros(n_dofs)

    def constrain(self, i, directions, target=None):
        d = self.dim
        p = np.atleast_2d(np.asarray(directions, float))
        along = p.T @ p
        block = slice(d * i, d * i + d)
        self.S[block, block] = np.eye(d) - along
        if target is None:
            target = np.zeros(d)
        self.z[block] = along @ np.asarray(target, float)

    def pin(self, i, target=None):
        self.constrain(i, np.eye(self.dim), target)

    def filtered_solve(self, A, b):
        S = self.S
        z = self.z - S @ self.z
        A_hat = S @ A @ S.T + np.eye(len(b)) - S
        b_hat = S @ (b - A @ z)
        dx = np.linalg.solve(A_hat, b_hat) + z
        self.reaction = A @ dx - b
        return dx

    def filter_velocity(self, v):
        return self.S @ v


def free_sheet(**options):
    system, x, edges = hanging_sheet(**options)
    springs, anchors, gravity = system.systems
    corners = anchors.dofs[::2] // 2
    return SumSystem(springs, gravity), x, edges, corners


class Obstacle(Protocol):
    def signed_distance(self, p: np.ndarray) -> np.ndarray: ...

    def normal(self, p: np.ndarray) -> np.ndarray: ...


class HalfPlane:
    def __init__(self, point, normal):
        n = np.asarray(normal, float)
        self.n = n / np.linalg.norm(n)
        self.point = np.asarray(point, float)

    def signed_distance(self, p):
        return (p - self.point) @ self.n

    def normal(self, p):
        return np.tile(self.n, (len(p), 1))


class Disk:
    def __init__(self, center, radius):
        self.center = np.asarray(center, float)
        self.radius = float(radius)

    def signed_distance(self, p):
        r = np.linalg.norm(p - self.center, axis=1)
        return r - self.radius

    def normal(self, p):
        r = p - self.center
        return r / np.linalg.norm(r, axis=1, keepdims=True)


class KinematicStepper:
    def __init__(self, obstacles=(), pins=(), dim=2, tol=1e-6):
        self.obstacles = list(obstacles)
        self.pins = [int(i) for i in pins]
        self.dim = dim
        self.tol = tol
        self.contacts = {}
        self.normals = {}
        self.constraints = None

    def find_new_contacts(self, p, u):
        for k, obstacle in enumerate(self.obstacles):
            phi = obstacle.signed_distance(p)
            inside = np.flatnonzero(phi < -self.tol)
            n = obstacle.normal(p[inside])
            speed = np.sum(u[inside] * n, axis=1)
            for i in inside[speed <= 0.0]:
                i = int(i)
                if i not in self.contacts and i not in self.pins:
                    self.contacts[i] = k

    def build_constraints(self, p):
        cons = Constraints(p.size, self.dim)
        self.normals = {}
        for i, k in self.contacts.items():
            q = p[i : i + 1]
            n = self.obstacles[k].normal(q)[0]
            depth = self.obstacles[k].signed_distance(q)[0]
            cons.constrain(i, n, -depth * n)
            self.normals[i] = n
        for i in self.pins:
            cons.pin(i)
        return cons

    def release_contacts(self, p):
        r = self.constraints.reaction.reshape(-1, self.dim)
        for i, k in list(self.contacts.items()):
            gap = self.obstacles[k].signed_distance(p[i : i + 1])[0]
            if gap > self.tol or r[i] @ self.normals[i] < 0.0:
                del self.contacts[i]

    def __call__(self, system, x, v, dt, *, damping=None):
        d = self.dim
        self.find_new_contacts(x.reshape(-1, d), v.reshape(-1, d))
        self.constraints = self.build_constraints(x.reshape(-1, d))
        x_new, _ = backward_euler_step(
            system, x, v, dt, damping=damping, constraints=self.constraints
        )
        v_new = self.constraints.filter_velocity((x_new - x) / dt)
        self.release_contacts(x_new.reshape(-1, d))
        return x_new, v_new
