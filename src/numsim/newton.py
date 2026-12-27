from dataclasses import dataclass

import numpy as np


class SolverDidNotConverge(RuntimeError):
    def __init__(self, message, x):
        super().__init__(message)
        self.x = x


def iterate_1d(update, residual, x0, tol, max_iter, trace):
    x, n = float(x0), 0
    while True:
        if trace is not None:
            trace.append(x)
        r = residual(x)
        if abs(r) < tol:
            return x, n
        if n == max_iter or not np.isfinite(r):
            raise SolverDidNotConverge(f"|r| = {abs(r):.3g} after {n} steps", x)
        x, n = update(x, r), n + 1


def newton_1d(y, dydx, x0, tol=1e-10, max_iter=50, trace=None):

    def step(x, r):
        slope = dydx(x)
        if slope == 0.0:
            raise SolverDidNotConverge("zero slope", x)
        return x - r / slope

    return iterate_1d(step, y, x0, tol, max_iter, trace)


def picard_1d(secant, load, x0, tol=1e-10, max_iter=200, trace=None):

    def residual(x):
        return load - secant(x) * x

    def step(x, r):
        return load / secant(x)

    return iterate_1d(step, residual, x0, tol, max_iter, trace)


@dataclass
class HardeningSpring:
    k: float = 1.0
    c: float = 1.0

    def energy(self, x):
        return 0.5 * self.k * x**2 + 0.25 * self.c * x**4

    def force(self, x):
        return -(self.k * x + self.c * x**3)

    def stiffness(self, x):
        return self.k + 3.0 * self.c * x**2

    def secant_stiffness(self, x):
        return self.k + self.c * x**2


def spring_equilibrium(spring, load, x0=0.0, tol=1e-10, max_iter=50, trace=None):
    return newton_1d(
        lambda x: spring.force(x) + load,
        lambda x: -spring.stiffness(x),
        x0,
        tol,
        max_iter,
        trace,
    )


def newton(residual, jacobian, x0, tol=1e-10, max_iter=50, trace=None):
    x, n = np.array(x0, dtype=float), 0
    while True:
        if trace is not None:
            trace.append(x)
        r = residual(x)
        size = np.linalg.norm(r)
        if size < tol:
            return x, n
        if n == max_iter or not np.isfinite(size):
            raise SolverDidNotConverge(f"|r| = {size:.3g} after {n} steps", x)
        try:
            dx = np.linalg.solve(jacobian(x), -r)
        except np.linalg.LinAlgError:
            raise SolverDidNotConverge("singular Jacobian", x) from None
        x, n = x + dx, n + 1


class HardeningSpringNetwork:
    def __init__(
        self, mass, edges, k=1.0, c=1.0, anchor=(0.0, 0.0), gravity=(0.0, -9.8)
    ):
        self.mass = np.asarray(mass, dtype=float)
        self.edges = np.asarray(edges, dtype=int)
        self.k, self.c = k, c
        self.anchor = np.asarray(anchor, dtype=float)
        dim = len(self.anchor)
        self.weight = self.mass * np.tile(gravity, len(self.mass) // dim)

    def springs(self, x):
        dim = len(self.anchor)
        p = np.vstack([x.reshape(-1, dim), self.anchor])
        i, j = (self.edges % len(p)).T
        return p, i, j, p[j] - p[i]

    def energy(self, x):
        _, _, _, d = self.springs(x)
        s = np.sum(d * d, axis=1)
        elastic = np.sum(0.5 * self.k * s + 0.25 * self.c * s**2)
        return elastic - self.weight @ x

    def forces(self, x, v):
        p, i, j, d = self.springs(x)
        s = np.sum(d * d, axis=1)
        pull = (self.k + self.c * s)[:, None] * d
        f = np.zeros_like(p)
        np.add.at(f, i, pull)
        np.add.at(f, j, -pull)
        return f[:-1].ravel() + self.weight

    def force_jacobian(self, x):
        p, i, j, d = self.springs(x)
        dim = d.shape[1]
        H = np.zeros((p.size, p.size))
        for a, b, e in zip(i, j, d):
            hd = (self.k + self.c * (e @ e)) * np.eye(dim) + 2.0 * self.c * np.outer(
                e, e
            )
            sa = slice(dim * a, dim * a + dim)
            sb = slice(dim * b, dim * b + dim)
            H[sa, sa] += hd
            H[sb, sb] += hd
            H[sa, sb] -= hd
            H[sb, sa] -= hd
        return -H[:-dim, :-dim]


def hanging_chain(n=4, k=10.0, c=40.0, particle_mass=0.25):
    edges = [(-1, 0)] + [(a, a + 1) for a in range(n - 1)]
    return HardeningSpringNetwork(np.full(2 * n, particle_mass), edges, k=k, c=c)


def static_equilibrium(system, x0, tol=1e-10, max_iter=50, trace=None):
    still = np.zeros(np.shape(x0))
    return newton(
        lambda x: system.forces(x, still),
        system.force_jacobian,
        x0,
        tol,
        max_iter,
        trace,
    )


def newton_backward_euler_step(
    system, x, v, dt, *, damping=None, tol=1e-8, max_iter=20, trace=None
):
    A = np.diag(system.mass)
    if damping is not None:
        A = A + dt * damping
    momentum = dt * system.mass * v

    def residual(dx):
        f = system.forces(x + dx, dx / dt)
        return A @ dx - momentum - dt**2 * f

    def jacobian(dx):
        return A - dt**2 * system.force_jacobian(x + dx)

    dx, _ = newton(residual, jacobian, np.zeros(np.shape(x)), tol, max_iter, trace)
    return x + dx, dx / dt
