from typing import Protocol

import numpy as np
import scipy.optimize


def signed_areas(points, triangles):
    p0 = points[triangles[:, 0]]
    u = points[triangles[:, 1]] - p0
    v = points[triangles[:, 2]] - p0
    return 0.5 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])


def turn_ccw(w):
    return np.stack([-w[..., 1], w[..., 0]], axis=-1)


def signed_area_gradients(points, triangles):
    p0, p1, p2 = (points[triangles[:, i]] for i in range(3))
    return 0.5 * np.stack(
        [turn_ccw(p2 - p1), turn_ccw(p0 - p2), turn_ccw(p1 - p0)], axis=1
    )


def grid_mesh(nx, ny, width=1.0, height=1.0):
    gx, gy = np.meshgrid(np.linspace(0.0, width, nx), np.linspace(0.0, height, ny))
    points = np.column_stack([gx.ravel(), gy.ravel()])
    triangles = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b, c, d = a + 1, a + nx, a + nx + 1
            if (i + j) % 2 == 0:
                triangles += [(a, b, d), (a, d, c)]
            else:
                triangles += [(a, b, c), (b, d, c)]
    return points, np.array(triangles)


def unique_edges(triangles):
    pairs = triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    return np.unique(np.sort(pairs, axis=1), axis=0)


def edge_lengths(points, edges):
    d = points[edges[:, 1]] - points[edges[:, 0]]
    return np.linalg.norm(d, axis=1)


def edge_spring_energy(x, edges, rest_lengths, k):
    lengths = edge_lengths(x.reshape(-1, 2), edges)
    return 0.5 * np.sum(k * (lengths - rest_lengths) ** 2)


def edge_spring_gradient(x, edges, rest_lengths, k):
    p = x.reshape(-1, 2)
    d = p[edges[:, 1]] - p[edges[:, 0]]
    lengths = np.linalg.norm(d, axis=1)
    g1 = (k * (lengths - rest_lengths) / lengths)[:, None] * d
    grad = np.zeros_like(p)
    np.add.at(grad, edges, np.stack([-g1, g1], axis=1))
    return grad.ravel()


def area_penalty_energy(x, triangles, rest_areas, kappa):
    areas = signed_areas(x.reshape(-1, 2), triangles)
    ratio = areas / rest_areas
    return 0.5 * kappa * np.sum(rest_areas * (ratio - 1.0) ** 2)


def area_penalty_gradient(x, triangles, rest_areas, kappa):
    p = x.reshape(-1, 2)
    ratio = signed_areas(p, triangles) / rest_areas
    corner = (kappa * (ratio - 1.0))[:, None, None] * signed_area_gradients(
        p, triangles
    )
    grad = np.zeros_like(p)
    np.add.at(grad, triangles, corner)
    return grad.ravel()


def minimize_energy(x, free, energy, gradient, gtol=1e-10):
    x = x.copy()

    def objective(z):
        x[free] = z
        return energy(x), gradient(x)[free]

    result = scipy.optimize.minimize(
        objective,
        x[free],
        jac=True,
        method="L-BFGS-B",
        options={"gtol": gtol, "maxiter": 20000},
    )
    x[free] = result.x
    return x


def squash_block(height, kappa, n=9, k=1.0):
    rest, triangles = grid_mesh(n, n)
    edges = unique_edges(triangles)
    rest_lengths = edge_lengths(rest, edges)
    rest_areas = signed_areas(rest, triangles)

    def energy(x):
        return edge_spring_energy(x, edges, rest_lengths, k) + area_penalty_energy(
            x, triangles, rest_areas, kappa
        )

    def gradient(x):
        return edge_spring_gradient(x, edges, rest_lengths, k) + area_penalty_gradient(
            x, triangles, rest_areas, kappa
        )

    top = rest[:, 1] > 1.0 - 1e-9
    bottom = rest[:, 1] < 1e-9
    start = rest.copy()
    start[:, 1] *= height
    free = np.repeat(~(top | bottom), 2)
    x = minimize_energy(start.ravel(), free, energy, gradient)
    return rest, x.reshape(-1, 2), triangles


def edge_matrices(points, triangles):
    p0 = points[triangles[:, 0]]
    u = points[triangles[:, 1]] - p0
    v = points[triangles[:, 2]] - p0
    return np.stack([u, v], axis=-1)


class TriangleMesh:
    def __init__(self, rest, triangles):
        self.rest = np.asarray(rest, dtype=float)
        self.triangles = np.asarray(triangles, dtype=int)
        self.rest_areas = signed_areas(self.rest, self.triangles)
        if np.any(self.rest_areas <= 0.0):
            raise ValueError("rest triangles must be CCW, area > 0")
        dm = edge_matrices(self.rest, self.triangles)
        self.dm_inv = np.linalg.inv(dm)

    def deformation_gradients(self, x):
        points = np.reshape(x, (-1, 2))
        return edge_matrices(points, self.triangles) @ self.dm_inv

    def surface_edges(self):
        tri = self.triangles
        directed = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        _, which, counts = np.unique(
            np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True
        )
        return directed[counts[which.ravel()] == 1]


def displacement_score(rest, x):
    return float(np.sum((np.reshape(x, rest.shape) - rest) ** 2))


def frobenius_sq(A):
    return np.sum(A * A, axis=(-2, -1))


def green_strain(F):
    C = np.swapaxes(F, -1, -2) @ F
    return 0.5 * (C - np.eye(F.shape[-1]))


def green_score(F):
    return 4.0 * frobenius_sq(green_strain(F))


def svd_rv(F):
    U, sigma, Vt = np.linalg.svd(F)
    V = np.swapaxes(Vt, -1, -2).copy()
    for M in (U, V):
        s = np.where(np.linalg.det(M) < 0.0, -1.0, 1.0)
        M[..., :, -1] *= s[..., None]
        sigma[..., -1] *= s
    return U, sigma, V


def polar_rv(F):
    U, sigma, V = svd_rv(F)
    Vt = np.swapaxes(V, -1, -2)
    return U @ Vt, (V * sigma[..., None, :]) @ Vt


def arap_energy(F):
    R, _ = polar_rv(F)
    return frobenius_sq(F - R)


def closest_rotation_2d(F):
    theta = np.arctan2(F[..., 1, 0] - F[..., 0, 1], F[..., 0, 0] + F[..., 1, 1])
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([np.stack([c, -s], axis=-1), np.stack([s, c], axis=-1)], axis=-2)


def stvk_psi(F, mu, lam):
    E = green_strain(F)
    trace = np.trace(E, axis1=-2, axis2=-1)
    return mu * frobenius_sq(E) + 0.5 * lam * trace**2


def vec(A):
    A = np.asarray(A)
    return np.swapaxes(A, -1, -2).reshape(*A.shape[:-2], -1)


def unvec(v):
    v = np.asarray(v)
    d = int(round(np.sqrt(v.shape[-1])))
    return np.swapaxes(v.reshape(*v.shape[:-1], d, d), -1, -2)


def dfdx_matrices(dm_inv):
    unit = np.eye(6).reshape(18, 2)
    ds = edge_matrices(unit, np.arange(18).reshape(6, 3))
    F = ds[None, :, :, :] @ dm_inv[:, None, :, :]
    return np.swapaxes(vec(F), 1, 2)


def element_dofs(triangles):
    corners = 2 * np.asarray(triangles)[:, :, None]
    return (corners + np.arange(2)).reshape(-1, 6)


def elastic_energy(mesh, material, x):
    Fs = mesh.deformation_gradients(x)
    psi = np.array([material.psi(F) for F in Fs])
    return float(mesh.rest_areas @ psi)


def elastic_forces(mesh, material, x):
    Fs = mesh.deformation_gradients(x)
    P = vec(np.array([material.pk1(F) for F in Fs]))
    B = dfdx_matrices(mesh.dm_inv)
    local = -mesh.rest_areas[:, None] * np.einsum("mki,mk->mi", B, P)
    f = np.zeros(mesh.rest.size)
    np.add.at(f, element_dofs(mesh.triangles), local)
    return f


def project_psd(H):
    values, vectors = np.linalg.eigh(0.5 * (H + H.T))
    return (vectors * np.maximum(values, 0.0)) @ vectors.T


def elastic_force_jacobian(mesh, material, x, project=False):
    Fs = mesh.deformation_gradients(x)
    H = np.array([material.dpdf(F) for F in Fs])
    if project:
        H = np.array([project_psd(h) for h in H])
    B = dfdx_matrices(mesh.dm_inv)
    local = -mesh.rest_areas[:, None, None] * np.einsum("mki,mkl,mlj->mij", B, H, B)
    dofs = element_dofs(mesh.triangles)
    K = np.zeros((mesh.rest.size, mesh.rest.size))
    np.add.at(K, (dofs[:, :, None], dofs[:, None, :]), local)
    return K


class Material(Protocol):
    def psi(self, F) -> float: ...

    def pk1(self, F) -> np.ndarray: ...

    def dpdf(self, F) -> np.ndarray: ...


def det_gradient_2d(F):
    return np.array([[F[1, 1], -F[1, 0]], [-F[0, 1], F[0, 0]]])


def det_hessian_2d():
    return np.array(
        [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ]
    )


class AreaPenalty:
    def __init__(self, kappa):
        self.kappa = kappa

    def psi(self, F):
        return float(0.5 * self.kappa * (np.linalg.det(F) - 1.0) ** 2)

    def pk1(self, F):
        J = np.linalg.det(F)
        return self.kappa * (J - 1.0) * det_gradient_2d(F)

    def dpdf(self, F):
        J = np.linalg.det(F)
        g = vec(det_gradient_2d(F))
        return self.kappa * (np.outer(g, g) + (J - 1.0) * det_hessian_2d())


def lame_parameters(E, nu):
    if not -1.0 < nu < 0.5:
        raise ValueError("Poisson's ratio must be in (-1, 1/2)")
    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return mu, lam


def corotational_psi(F, mu, lam):
    F = np.asarray(F)
    R, S = polar_rv(F)
    volume = np.trace(S, axis1=-2, axis2=-1) - F.shape[-1]
    return mu * frobenius_sq(F - R) + 0.5 * lam * volume**2


def rotation_gradient_2d(F):
    R = closest_rotation_2d(F)
    t = vec(R @ np.array([[0.0, -1.0], [1.0, 0.0]]))
    return np.outer(t, t) / np.trace(R.T @ F)


class CoRotational:
    def __init__(self, mu, lam):
        self.mu, self.lam = mu, lam

    def psi(self, F):
        return float(corotational_psi(F, self.mu, self.lam))

    def pk1(self, F):
        R = closest_rotation_2d(F)
        volume = np.trace(R.T @ F) - 2.0
        return 2.0 * self.mu * (F - R) + self.lam * volume * R

    def dpdf(self, F):
        R = closest_rotation_2d(F)
        r = np.trace(R.T @ F)
        g, dR = vec(R), rotation_gradient_2d(F)
        return 2.0 * self.mu * (np.eye(4) - dR) + self.lam * (
            np.outer(g, g) + (r - 2.0) * dR
        )


def clamped_block(material, height, n=9):
    rest, triangles = grid_mesh(n, n)
    mesh = TriangleMesh(rest, triangles)

    def energy(x):
        return elastic_energy(mesh, material, x)

    def gradient(x):
        return -elastic_forces(mesh, material, x)

    top = rest[:, 1] > 1.0 - 1e-9
    bottom = rest[:, 1] < 1e-9
    start = rest.copy()
    start[:, 1] *= height
    free = np.repeat(~(top | bottom), 2)
    x = minimize_energy(start.ravel(), free, energy, gradient)
    return mesh, x.reshape(-1, 2)


def dirichlet_psi(F, mu):
    F = np.asarray(F)
    return 0.5 * mu * (frobenius_sq(F) - F.shape[-1])


def positive_det(F):
    J = np.linalg.det(F)
    inside = J > 0.0
    return np.where(inside, J, 1.0), inside


def neo_hookean_psi(F, mu, lam):
    F = np.asarray(F)
    J, inside = positive_det(F)
    log_j = np.log(J)
    psi = dirichlet_psi(F, mu) - mu * log_j + 0.5 * lam * log_j**2
    return np.where(inside, psi, np.inf)


class NeoHookean:
    def __init__(self, mu, lam):
        self.mu, self.lam = mu, lam

    def psi(self, F):
        return float(neo_hookean_psi(F, self.mu, self.lam))

    def _inverse_transpose(self, F):
        J = np.linalg.det(F)
        if J <= 0.0:
            raise ValueError("neo-Hookean needs det F > 0")
        return J, det_gradient_2d(F) / J

    def pk1(self, F):
        J, inv_t = self._inverse_transpose(F)
        return self.mu * (F - inv_t) + self.lam * np.log(J) * inv_t

    def dpdf(self, F):
        J, inv_t = self._inverse_transpose(F)
        h = vec(inv_t)
        dh = det_hessian_2d() / J - np.outer(h, h)
        scale = self.lam * np.log(J) - self.mu
        return self.mu * np.eye(4) + self.lam * np.outer(h, h) + scale * dh


def ogden_psi(F, mu, lam):
    J, inside = positive_det(F)
    psi = dirichlet_psi(F, mu) - mu * np.log(J) + 0.5 * lam * (J - 1.0) ** 2
    return np.where(inside, psi, np.inf)


def isochoric_dirichlet_psi(F, mu):
    F = np.asarray(F)
    d = F.shape[-1]
    J, inside = positive_det(F)
    psi = 0.5 * mu * (J ** (-2.0 / d) * frobenius_sq(F) - d)
    return np.where(inside, psi, np.inf)


def bower_psi(F, mu, lam):
    change = np.linalg.det(F) - 1.0
    return isochoric_dirichlet_psi(F, mu) + 0.5 * lam * change**2


def wang_psi(F, mu, lam):
    change = np.linalg.det(F) - 1.0
    return isochoric_dirichlet_psi(F, mu) + 0.5 * lam * change


def smoosh_psi(F, mu, lam):
    J = np.linalg.det(F)
    return dirichlet_psi(F, mu) + 0.5 * lam * (J - 1.0) ** 2


def stable_neo_hookean_psi(F, mu, lam):
    J = np.linalg.det(F)
    return smoosh_psi(F, mu, lam) - mu * (J - 1.0)


class StableNeoHookean:
    def __init__(self, mu, lam, rest_stable=True):
        self.mu, self.lam = mu, lam
        self.shift = mu if rest_stable else 0.0

    @classmethod
    def from_lame(cls, mu, lam):
        return cls(mu, lam + mu)

    def psi(self, F):
        J = np.linalg.det(F)
        return float(smoosh_psi(F, self.mu, self.lam) - self.shift * (J - 1.0))

    def _slope(self, F):
        return self.lam * (np.linalg.det(F) - 1.0) - self.shift

    def pk1(self, F):
        return self.mu * F + self._slope(F) * det_gradient_2d(F)

    def dpdf(self, F):
        g = vec(det_gradient_2d(F))
        return (
            self.mu * np.eye(4)
            + self.lam * np.outer(g, g)
            + self._slope(F) * det_hessian_2d()
        )


class StVK:
    def __init__(self, mu, lam):
        self.mu, self.lam = mu, lam

    def psi(self, F):
        return float(stvk_psi(F, self.mu, self.lam))

    def _pk2(self, E):
        trace = np.trace(E)
        I = np.eye(len(E))
        return 2.0 * self.mu * E + self.lam * trace * I

    def pk1(self, F):
        return F @ self._pk2(green_strain(F))

    def dpdf(self, F):
        d = len(F)
        S = self._pk2(green_strain(F))
        blocks = np.zeros((d, d, d, d))
        for r in range(d):
            for c in range(d):
                U = np.zeros((d, d))
                U[r, c] = 1.0
                dE = 0.5 * (U.T @ F + F.T @ U)
                blocks[r, c] = U @ S + F @ self._pk2(dE)
        return flatten_blocks(blocks)


def dfdx_matrices_by_hand(dm_inv):
    w00, w01 = dm_inv[:, 0, 0], dm_inv[:, 0, 1]
    w10, w11 = dm_inv[:, 1, 0], dm_inv[:, 1, 1]
    c0, c1 = w00 + w10, w01 + w11
    z = np.zeros_like(w00)
    rows = [
        [-c0, z, w00, z, w10, z],
        [z, -c0, z, w00, z, w10],
        [-c1, z, w01, z, w11, z],
        [z, -c1, z, w01, z, w11],
    ]
    return np.moveaxis(np.array(rows), -1, 0)


def flatten_blocks(blocks):
    d = blocks.shape[0]
    rows = vec(np.swapaxes(blocks, 0, 1)).reshape(d * d, d * d)
    return rows.T


class ElasticSystem:
    def __init__(self, mesh, material, density=1.0, gravity=(0.0, -9.8), project=True):
        self.mesh, self.material = mesh, material
        self.project = project
        corner = np.repeat(density * mesh.rest_areas / 3.0, 3)
        vertex = np.zeros(len(mesh.rest))
        np.add.at(vertex, mesh.triangles.ravel(), corner)
        self.mass = np.repeat(vertex, 2)
        g = np.tile(np.asarray(gravity, float), len(mesh.rest))
        self.weight = self.mass * g

    def energy(self, x):
        V = elastic_energy(self.mesh, self.material, x)
        return V - float(self.weight @ np.ravel(x))

    def forces(self, x, v):
        f = elastic_forces(self.mesh, self.material, x)
        return f + self.weight

    def force_jacobian(self, x):
        return elastic_force_jacobian(self.mesh, self.material, x, project=self.project)


def cantilever(material, nx=9, ny=3, length=2.0, height=0.5, project=True):
    from numsim import particles

    rest, triangles = grid_mesh(nx, ny, length, height)
    mesh = TriangleMesh(rest, triangles)
    system = ElasticSystem(mesh, material, project=project)
    pins = particles.Constraints(rest.size)
    for i in np.flatnonzero(rest[:, 0] < 1e-9):
        pins.pin(i)
    return system, rest.ravel(), pins


def drop_cantilever(material, dt, steps, **options):
    from numsim import particles

    system, x, pins = cantilever(material, **options)
    v = np.zeros_like(x)
    xs, vs = particles.simulate(system, x, v, dt, steps, constraints=pins)
    return system, xs, vs
