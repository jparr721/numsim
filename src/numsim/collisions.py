from dataclasses import dataclass

import numpy as np


def oriented_surface_edges(triangles):
    tri = np.asarray(triangles)
    edges = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, inverse, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    return edges[counts[inverse.ravel()] == 1]


def surface_vertices(edges):
    return np.unique(edges)


def cross2(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def surface_edge_normals(points, edges):
    e = points[edges[:, 1]] - points[edges[:, 0]]
    n = np.stack([e[:, 1], -e[:, 0]], axis=1)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def surface_vertex_normals(points, edges):
    n_edge = surface_edge_normals(points, edges)
    n = np.zeros_like(points, dtype=float)
    np.add.at(n, edges[:, 0], n_edge)
    np.add.at(n, edges[:, 1], n_edge)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(length, 1e-300)


def point_segment_closest(p, a, b):
    e = b - a
    alpha = np.sum((p - a) * e, axis=-1) / np.sum(e * e, axis=-1)
    alpha = np.clip(alpha, 0.0, 1.0)
    c = a + alpha[..., None] * e
    return alpha, c, np.linalg.norm(p - c, axis=-1)


def point_triangle_closest(p, a, b, c):
    n = np.cross(b - a, c - a)
    w = np.array(
        [
            np.cross(c - b, p - b) @ n,
            np.cross(a - c, p - c) @ n,
            np.cross(b - a, p - a) @ n,
        ]
    ) / (n @ n)
    if np.all(w >= 0.0):
        q = w[0] * a + w[1] * b + w[2] * c
        return w, q, np.linalg.norm(p - q)
    corners = (a, b, c)
    best = (None, None, np.inf)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        t, q, d = point_segment_closest(p, corners[i], corners[j])
        if d < best[2]:
            w = np.zeros(3)
            w[i], w[j] = 1.0 - t, t
            best = (w, q, d)
    return best


def in_edge_cell(p, a, b, n_a, n_b):
    wall_a = np.stack([-n_a[..., 1], n_a[..., 0]], axis=-1)
    wall_b = np.stack([-n_b[..., 1], n_b[..., 0]], axis=-1)
    return (np.sum((p - a) * wall_a, axis=-1) >= 0.0) & (
        np.sum((p - b) * wall_b, axis=-1) <= 0.0
    )


@dataclass
class VertexEdgeContacts:
    vertex: np.ndarray
    edge: np.ndarray
    alpha: np.ndarray
    distance: np.ndarray
    inside: np.ndarray


def vertex_edge_contacts(points, edges, radius, tree=None):
    points = np.reshape(points, (-1, 2))
    n_edge = surface_edge_normals(points, edges)
    n_vert = surface_vertex_normals(points, edges)
    found = []
    for v in surface_vertices(edges):
        p = points[v]
        if tree is None:
            near = np.arange(len(edges))
        else:
            near = tree.query(p, p, radius)
        near = near[np.all(edges[near] != v, axis=1)]
        i, j = edges[near, 0], edges[near, 1]
        alpha, c, dist = point_segment_closest(p, points[i], points[j])
        keep = (dist < radius) & (
            ((alpha > 0.0) & (alpha < 1.0))
            | in_edge_cell(p, points[i], points[j], n_vert[i], n_vert[j])
        )
        side = np.sum((p - c) * n_edge[near], axis=1)
        for k in np.flatnonzero(keep):
            found.append((v, near[k], alpha[k], dist[k], side[k] < 0.0))
    cols = list(zip(*found)) or [[]] * 5
    return VertexEdgeContacts(
        np.array(cols[0], dtype=int),
        np.array(cols[1], dtype=int),
        np.array(cols[2], dtype=float),
        np.array(cols[3], dtype=float),
        np.array(cols[4], dtype=bool),
    )


def edge_boxes(points, edges):
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    return np.minimum(a, b), np.maximum(a, b)


class AABBTree:
    def __init__(self, lo, hi):
        self.lo, self.hi = [], []
        self.children, self.items = [], []
        self._build(np.arange(len(lo)), lo, hi)
        self.lo, self.hi = np.array(self.lo), np.array(self.hi)

    def _build(self, items, lo, hi):
        node = len(self.items)
        self.lo.append(lo[items].min(axis=0))
        self.hi.append(hi[items].max(axis=0))
        self.children.append(None)
        self.items.append(items)
        size = self.hi[node] - self.lo[node]
        axis = np.argmax(size)
        cut = self.lo[node][axis] + 0.5 * size[axis]
        center = 0.5 * (lo[items, axis] + hi[items, axis])
        left, right = items[center < cut], items[center >= cut]
        if len(left) == 0 or len(right) == 0:
            return node
        self.items[node] = None
        first = self._build(left, lo, hi)
        self.children[node] = (first, self._build(right, lo, hi))
        return node

    def refit(self, lo, hi):
        for node in reversed(range(len(self.items))):
            kids = self.children[node]
            if kids is None:
                self.lo[node] = lo[self.items[node]].min(axis=0)
                self.hi[node] = hi[self.items[node]].max(axis=0)
            else:
                self.lo[node] = np.minimum(*self.lo[list(kids)])
                self.hi[node] = np.maximum(*self.hi[list(kids)])

    def query(self, lo, hi, pad=0.0):
        found, stack = [], [0]
        while stack:
            node = stack.pop()
            if np.any(self.lo[node] - pad > hi) or np.any(self.hi[node] + pad < lo):
                continue
            if self.children[node] is None:
                found.extend(self.items[node])
            else:
                stack.extend(self.children[node])
        return np.array(sorted(found), dtype=int)


def quadratic_roots(c2, c1, c0, tol=1e-12):
    scale = max(abs(c2), abs(c1), abs(c0))
    if scale == 0.0:
        return []
    if abs(c2) <= tol * scale:
        return [] if abs(c1) <= tol * scale else [-c0 / c1]
    disc = c1 * c1 - 4.0 * c2 * c0
    if disc < 0.0:
        return []
    q = -0.5 * (c1 + np.copysign(np.sqrt(disc), c1))
    if q == 0.0:
        return [0.0]
    return sorted([q / c2, c0 / q])


def vertex_edge_impact_time(start, end, tol=1e-9):
    p0, a0, b0 = start
    p1, a1, b1 = end
    e0, q0 = b0 - a0, p0 - a0
    de, dq = (b1 - a1) - e0, (p1 - a1) - q0
    c2 = cross2(de, dq)
    c1 = cross2(e0, dq) + cross2(de, q0)
    c0 = cross2(e0, q0)
    for t in quadratic_roots(c2, c1, c0):
        if -tol <= t <= 1.0 + tol:
            e, q = e0 + t * de, q0 + t * dq
            alpha = (q @ e) / (e @ e)
            if -tol <= alpha <= 1.0 + tol:
                return float(np.clip(t, 0.0, 1.0))
    return None


def grid_mesh(nx, ny, h=1.0, hole=None):
    i, j = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), indexing="ij")
    points = h * np.stack([i.ravel(), j.ravel()], axis=1)
    tris = []
    for ci in range(nx):
        for cj in range(ny):
            if hole is not None and hole(ci, cj):
                continue
            v00 = ci * (ny + 1) + cj
            v10, v01 = v00 + ny + 1, v00 + 1
            v11 = v10 + 1
            tris += [(v00, v10, v11), (v00, v11, v01)]
    used, tris = np.unique(np.array(tris), return_inverse=True)
    return points[used].astype(float), tris.reshape(-1, 3)


def unit_rows(z):
    return z / np.linalg.norm(z, axis=-1, keepdims=True)


def face_normal(x1, x2, x3):
    z = np.cross(x1 - x2, x3 - x2)
    return unit_rows(z), z


def edge_normal(x1, x2):
    e2 = x1 - x2
    z = np.stack([e2[..., 1], -e2[..., 0]], axis=-1)
    return unit_rows(z), z


def vertex_edge_stencils(edges, contacts):
    a = edges[contacts.edge, 0]
    b = edges[contacts.edge, 1]
    alpha = contacts.alpha
    stencils = np.stack([contacts.vertex, b, a], axis=1)
    weights = np.stack([np.ones_like(alpha), -alpha, alpha - 1.0], axis=1)
    return stencils, weights


def vertex_face_stencil(vertex, face, w):
    stencil = np.array([vertex, face[2], face[1], face[0]])
    return stencil, np.array([1.0, -w[2], -w[1], -w[0]])


def contact_offsets(x, stencils, weights, dim):
    pts = np.reshape(x, (-1, dim))
    return np.einsum("ck,ckd->cd", weights, pts[stencils])


def stencil_normals(x, stencils, dim):
    s = np.reshape(x, (-1, dim))[stencils]
    if dim == 2:
        return edge_normal(s[:, 1], s[:, 2])[0]
    return face_normal(s[:, 1], s[:, 2], s[:, 3])[0]


def stencil_dofs(stencils, dim):
    dofs = dim * stencils[:, :, None] + np.arange(dim)
    return dofs.reshape(len(stencils), -1)


def scatter_vectors(local, stencils, n_dofs, dim):
    out = np.zeros(n_dofs)
    np.add.at(out, stencil_dofs(stencils, dim), local)
    return out


def scatter_matrices(local, stencils, n_dofs, dim):
    dofs = stencil_dofs(stencils, dim)
    out = np.zeros((n_dofs, n_dofs))
    np.add.at(out, (dofs[:, :, None], dofs[:, None, :]), local)
    return out


class PenaltySprings:
    def __init__(self, stencils, weights, normals, ks, kd=0.0, kt=0.0, rest=0.0):
        self.stencils = np.asarray(stencils)
        self.weights = np.asarray(weights, dtype=float)
        self.normals = np.asarray(normals, dtype=float)
        self.dim = self.normals.shape[1]
        c = len(self.stencils)
        self.ks, self.kd, self.kt, self.rest = (
            np.broadcast_to(np.asarray(p, dtype=float), (c,))
            for p in (ks, kd, kt, rest)
        )

    def gaps(self, x):
        dx = contact_offsets(x, self.stencils, self.weights, self.dim)
        return np.sum(dx * self.normals, axis=1)

    def forces(self, x, v):
        n = self.normals
        dv = contact_offsets(v, self.stencils, self.weights, self.dim)
        gap = self.gaps(x)
        rate = np.sum(dv * n, axis=1)
        push = self.ks * (gap - self.rest) + self.kd * rate
        fa = -push[:, None] * n
        fa -= self.kt[:, None] * (dv - rate[:, None] * n)
        fa *= (gap < self.rest)[:, None]
        local = self.weights[:, :, None] * fa[:, None, :]
        return scatter_vectors(
            local.reshape(len(fa), -1), self.stencils, np.size(x), self.dim
        )

    def _spread(self, x, blocks):
        c, k = self.stencils.shape
        d = self.dim
        on = (self.gaps(x) < self.rest).astype(float)
        ww = np.einsum("ci,cj,c->cij", self.weights, self.weights, on)
        local = np.einsum("cij,cab->ciajb", ww, blocks)
        return scatter_matrices(
            local.reshape(c, k * d, k * d), self.stencils, np.size(x), d
        )

    def force_jacobian(self, x):
        n = self.normals
        nn = n[:, :, None] * n[:, None, :]
        return self._spread(x, -self.ks[:, None, None] * nn)

    def velocity_jacobian(self, x):
        n = self.normals
        nn = n[:, :, None] * n[:, None, :]
        tangent = np.eye(self.dim) - nn
        blocks = -self.kd[:, None, None] * nn - self.kt[:, None, None] * tangent
        return self._spread(x, blocks)


def drop_vertex_on_edge(
    ks, kd=2.0, rest=0.05, radius=0.1, normal="face", dt=0.01, steps=120
):
    x = np.array([0.1, 0.3, 1.0, 0.0, -1.0, 0.0])
    v = np.zeros(6)
    edges = np.array([[1, 2]])
    gravity = np.array([0.0, -9.8, 0.0, 0.0, 0.0, 0.0])
    heights = []
    for _ in range(steps):
        p = x.reshape(-1, 2)
        alpha, _, dist = point_segment_closest(p[0], p[1], p[2])
        f, jx, jv = gravity.copy(), np.zeros((6, 6)), 0.0
        if dist < radius:
            contact = VertexEdgeContacts(
                np.array([0]),
                np.array([0]),
                np.array([alpha]),
                np.array([dist]),
                np.array([p[0, 1] < 0.0]),
            )
            st, w = vertex_edge_stencils(edges, contact)
            if normal == "face":
                n = stencil_normals(x, st, 2)
            else:
                n = unit_rows(contact_offsets(x, st, w, 2))
            springs = PenaltySprings(st, w, n, ks, kd=kd, rest=rest)
            f += springs.forces(x, v)
            jx = springs.force_jacobian(x)
            jv = springs.velocity_jacobian(x)[:2, :2]
        a = np.eye(2) - dt * jv - dt * dt * jx[:2, :2]
        b = dt * (f[:2] + dt * jx[:2, :2] @ v[:2])
        v[:2] += np.linalg.solve(a, b)
        x[:2] += dt * v[:2]
        heights.append(x[1])
    return np.array(heights)


def cross_matrix(u):
    ux, uy, uz = u
    return np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]])


def face_cross_gradient(xs):
    xs = np.reshape(xs, (4, 3))
    dz1 = -cross_matrix(xs[3] - xs[2])
    dz3 = cross_matrix(xs[1] - xs[2])
    return np.hstack([np.zeros((3, 3)), dz1, -dz1 - dz3, dz3])


def face_normal_gradient(xs):
    xs = np.reshape(xs, (4, 3))
    n, z = face_normal(xs[1], xs[2], xs[3])
    proj = np.eye(3) - np.outer(n, n)
    return n, proj @ face_cross_gradient(xs) / np.linalg.norm(z)


E2_OF_X = np.kron([[0.0, 1.0, -1.0, 0.0]], np.eye(3))
E0_OF_X = np.kron([[0.0, 0.0, -1.0, 1.0]], np.eye(3))


def face_normal_hessian_dot(xs, c):
    xs = np.reshape(xs, (4, 3))
    n, z = face_normal(xs[1], xs[2], xs[3])
    length = np.linalg.norm(z)
    proj = np.eye(3) - np.outer(n, n)
    pc = proj @ c
    hz = -(np.outer(pc, n) + np.outer(n, pc) + (n @ c) * proj) / length**2
    jz = face_cross_gradient(xs)
    m = -E2_OF_X.T @ cross_matrix(pc / length) @ E0_OF_X
    return jz.T @ hz @ jz + m + m.T


VF_WEIGHTS = np.array([1.0, 0.0, -1.0, 0.0])


class NormalVertexFaceEnergy:
    def __init__(self, kappa, eps=0.0, weights=VF_WEIGHTS):
        self.kappa = kappa
        self.eps = eps
        self.weights = np.asarray(weights, dtype=float)
        self.dtdx = np.kron(self.weights[None], np.eye(3))

    def _terms(self, xs):
        xs = np.reshape(xs, (4, 3))
        t = self.weights @ xs
        n, dndx = face_normal_gradient(xs)
        g = self.dtdx.T @ n + dndx.T @ t
        return t, n, dndx, n @ t - self.eps, g

    def psi(self, xs):
        s = min(self._terms(xs)[3], 0.0)
        return self.kappa * s * s

    def gradient(self, xs):
        _, _, _, s, g = self._terms(xs)
        return 2.0 * self.kappa * min(s, 0.0) * g

    def gauss_newton(self, xs):
        _, _, _, s, g = self._terms(xs)
        return 2.0 * self.kappa * (s < 0.0) * np.outer(g, g)

    def hessian(self, xs):
        t, n, dndx, s, g = self._terms(xs)
        if s >= 0.0:
            return np.zeros((12, 12))
        mixed = self.dtdx.T @ dndx
        curve = mixed + mixed.T + face_normal_hessian_dot(xs, t)
        return 2.0 * self.kappa * (np.outer(g, g) + s * curve)


class SqrtVertexFaceEnergy:
    def __init__(self, kappa, weights, eps=0.0, tiny=1e-12):
        self.kappa = kappa
        self.eps = eps
        self.tiny = tiny
        self.weights = np.asarray(weights, dtype=float)
        self.dim = len(self.weights) - 1
        self.dtdx = np.kron(self.weights[None], np.eye(self.dim))

    def _terms(self, xs):
        xs = np.reshape(xs, (-1, self.dim))
        t = self.weights @ xs
        whole = np.arange(len(xs))[None]
        n = stencil_normals(xs, whole, self.dim)[0]
        length = np.linalg.norm(t)
        side = 1.0 if n @ t >= 0.0 or length < self.tiny else -1.0
        return t, length, side, side * length - self.eps

    def _unit(self, xs, t, length):
        if length >= self.tiny:
            return t / length
        xs = np.reshape(xs, (-1, self.dim))
        whole = np.arange(len(xs))[None]
        return stencil_normals(xs, whole, self.dim)[0]

    def side(self, xs):
        return self._terms(xs)[2]

    def psi(self, xs):
        s = min(self._terms(xs)[3], 0.0)
        return self.kappa * s * s

    def gradient(self, xs):
        t, length, side, s = self._terms(xs)
        if s >= 0.0:
            return np.zeros(self.dtdx.shape[1])
        u = self._unit(xs, t, length)
        return 2.0 * self.kappa * s * side * self.dtdx.T @ u

    def t_hessian(self, xs, clamp=False):
        t, length, side, s = self._terms(xs)
        if s >= 0.0:
            return np.zeros((self.dim, self.dim))
        u = self._unit(xs, t, length)
        along = np.outer(u, u)
        if length < self.tiny:
            return 2.0 * self.kappa * along
        across = side * s / length
        if clamp:
            across = max(across, 0.0)
        eye = np.eye(self.dim)
        return 2.0 * self.kappa * (along + across * (eye - along))

    def hessian(self, xs):
        return self.dtdx.T @ self.t_hessian(xs) @ self.dtdx

    def clamped_hessian(self, xs):
        return self.dtdx.T @ self.t_hessian(xs, True) @ self.dtdx


FD_STEPS = 10.0 ** -np.arange(4.0, 9.0)


def fd_errors(fun, x, exact, steps=FD_STEPS, central=False):
    x = np.asarray(x, dtype=float).ravel()
    exact = np.asarray(exact, dtype=float)
    f0 = np.asarray(fun(x))
    errors = []
    for h in steps:
        cols = []
        for e in np.eye(len(x)):
            hi = np.asarray(fun(x + h * e))
            lo = np.asarray(fun(x - h * e)) if central else f0
            cols.append((hi - lo) / ((1.0 + central) * h))
        fd = np.stack(cols, axis=-1)
        errors.append(np.linalg.norm(fd - exact) / np.linalg.norm(exact))
    return np.array(errors)


def observed_order(errors, steps=FD_STEPS):
    return np.diff(np.log(errors)) / np.diff(np.log(steps))


from numsim import particles


def rayleigh_damping(system, x_rest, alpha, beta):
    h0 = -system.force_jacobian(x_rest)
    return alpha * np.diag(system.mass) + beta * h0


def triangle_areas(points, triangles):
    p = np.reshape(points, (-1, 2))
    t = np.asarray(triangles)
    e1 = p[t[:, 1]] - p[t[:, 0]]
    e2 = p[t[:, 2]] - p[t[:, 0]]
    return 0.5 * np.abs(cross2(e1, e2))


def one_ring_areas(points, triangles):
    t = np.asarray(triangles)
    third = triangle_areas(points, t) / 3.0
    out = np.zeros(len(np.reshape(points, (-1, 2))))
    np.add.at(out, t, third[:, None])
    return out


def surface_vertex_lengths(points, edges):
    p = np.reshape(points, (-1, 2))
    d = p[edges[:, 1]] - p[edges[:, 0]]
    half = 0.5 * np.linalg.norm(d, axis=1)
    out = np.zeros(len(p))
    np.add.at(out, edges, half[:, None])
    return out


def contact_weights(rest, edges, contacts):
    rest = np.reshape(rest, (-1, 2))
    p = contacts.vertex
    a = edges[contacts.edge, 0]
    b = edges[contacts.edge, 1]
    edge = np.linalg.norm(rest[b] - rest[a], axis=1)
    return edge + surface_vertex_lengths(rest, edges)[p]


class SelfContacts:
    def __init__(self, rest, triangles, kappa, eps, radius, beta=1e-4):
        self.rest = np.reshape(rest, (-1, 2)).astype(float)
        self.triangles = np.asarray(triangles)
        self.edges = oriented_surface_edges(self.triangles)
        self.kappa, self.eps = kappa, eps
        self.radius, self.beta = radius, beta
        self.update(self.rest)

    def update(self, x):
        self.contacts = vertex_edge_contacts(x, self.edges, self.radius)
        self.stencils, w = vertex_edge_stencils(self.edges, self.contacts)
        self.areas = contact_weights(self.rest, self.edges, self.contacts)
        self.energies = [SqrtVertexFaceEnergy(self.kappa, wi, self.eps) for wi in w]

    def _each(self, x, method):
        p = np.reshape(x, (-1, 2))
        return np.array(
            [
                a * getattr(e, method)(p[s])
                for a, e, s in zip(self.areas, self.energies, self.stencils)
            ]
        )

    def energy(self, x):
        return float(np.sum(self._each(x, "psi")))

    def forces(self, x, v):
        if not self.energies:
            return np.zeros(np.size(x))
        grads = self._each(x, "gradient")
        return -scatter_vectors(grads, self.stencils, np.size(x), 2)

    def hessian(self, x):
        n = np.size(x)
        if not self.energies:
            return np.zeros((n, n))
        hs = self._each(x, "clamped_hessian")
        return scatter_matrices(hs, self.stencils, n, 2)

    def force_jacobian(self, x):
        return -self.hessian(x)

    def damping_matrix(self, x):
        return self.beta * self.hessian(x)


class EdgeSpringBody:
    def __init__(self, rest, triangles, k=50.0, density=1.0):
        rest = np.reshape(rest, (-1, 2))
        tri = np.asarray(triangles)
        pairs = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        self.edges = np.unique(np.sort(pairs, axis=1), axis=0)
        self.rest_lengths = self._springs(rest)[1]
        self.k = k
        ring = one_ring_areas(rest, tri)
        self.mass = np.repeat(density * ring, 2)

    def _springs(self, x):
        p = np.reshape(x, (-1, 2))
        d = p[self.edges[:, 1]] - p[self.edges[:, 0]]
        length = np.linalg.norm(d, axis=1)
        return d / length[:, None], length

    def energy(self, x):
        stretch = self._springs(x)[1] - self.rest_lengths
        return 0.5 * self.k * np.sum(stretch**2)

    def forces(self, x, v):
        u, length = self._springs(x)
        g = (self.k * (length - self.rest_lengths))[:, None] * u
        local = np.concatenate([g, -g], axis=1)
        return scatter_vectors(local, self.edges, np.size(x), 2)

    def force_jacobian(self, x):
        u, length = self._springs(x)
        along = u[:, :, None] * u[:, None, :]
        across = np.maximum(1 - self.rest_lengths / length, 0)
        b = self.k * (along + across[:, None, None] * (np.eye(2) - along))
        local = np.block([[-b, b], [b, -b]])
        return scatter_matrices(local, self.edges, np.size(x), 2)


def contact_step(body, contacts, x, v, dt, rayleigh=None, constraints=None):
    contacts.update(x)
    damping = contacts.damping_matrix(x)
    if rayleigh is not None:
        damping = damping + rayleigh
    return particles.backward_euler_step(
        particles.SumSystem(body, contacts),
        x,
        v,
        dt,
        damping=damping,
        constraints=constraints,
    )


def block_pair(n=2, h=0.25, gap=0.1, shift=0.5):
    pts, tri = grid_mesh(n, n, h)
    top = pts + np.array([shift * h, n * h + gap])
    return (np.vstack([pts, top]), np.vstack([tri, tri + len(pts)]))


def edge_stencil_weights(xs):
    xs = np.reshape(xs, (3, 2))
    alpha, _, _ = point_segment_closest(xs[0], xs[2], xs[1])
    alpha = float(alpha)
    return np.array([1.0, -alpha, alpha - 1.0])


def edge_alpha_gradient(xs):
    xs = np.reshape(xs, (3, 2))
    q, e = xs[0] - xs[2], xs[1] - xs[2]
    ee = e @ e
    alpha = q @ e / ee
    if not 0.0 < alpha < 1.0:
        return np.zeros(6)
    t = q - alpha * e
    w = np.array([1.0, -alpha, alpha - 1.0])
    return (np.kron(w, e) + np.kron([0.0, 1.0, -1.0], t)) / ee


def sqrt_edge_exact_hessian(kappa, xs, eps=0.0):
    xs = np.reshape(xs, (3, 2))
    w = edge_stencil_weights(xs)
    energy = SqrtVertexFaceEnergy(kappa, w, eps)
    t, r, side, s = energy._terms(xs)
    if s >= 0.0:
        return np.zeros((6, 6))
    if r < energy.tiny:
        return energy.hessian(xs)
    e = xs[1] - xs[2]
    grad = edge_alpha_gradient(xs)
    eta = side * s / r
    tangent = 2.0 * kappa * eta * (e @ e) * np.outer(grad, grad)
    return energy.hessian(xs) - tangent


from numsim import fem

QUARTER_TURN = np.array([[0.0, 1.0], [-1.0, 0.0]])
EDGE_OF_X = np.kron([[0.0, 1.0, -1.0]], np.eye(2))


def edge_normal_gradient(xs):
    xs = np.reshape(xs, (3, 2))
    n, z = edge_normal(xs[1], xs[2])
    proj = np.eye(2) - np.outer(n, n)
    dzdx = QUARTER_TURN @ EDGE_OF_X
    return n, proj @ dzdx / np.linalg.norm(z)


def edge_normal_hessian_dot(xs, c):
    xs = np.reshape(xs, (3, 2))
    n, z = edge_normal(xs[1], xs[2])
    e_hat = QUARTER_TURN.T @ n
    N = (
        (e_hat @ c) * (np.outer(n, e_hat) + np.outer(e_hat, n))
        - (n @ c) * np.outer(n, n)
    ) / (z @ z)
    return EDGE_OF_X.T @ N @ EDGE_OF_X


class NormalVertexEdgeEnergy:
    def __init__(self, kappa, eps=0.0):
        self.kappa, self.eps = kappa, eps

    def _terms(self, xs):
        xs = np.reshape(xs, (3, 2))
        n, z = edge_normal(xs[1], xs[2])
        length = np.linalg.norm(z)
        e_hat = QUARTER_TURN.T @ n
        t = xs[0] - xs[2]
        a = e_hat @ t / length
        w = np.array([1.0, -a, a - 1.0])
        d = n @ t
        g, tau = np.kron(w, n), np.kron(w, e_hat)
        rho = np.kron([0.0, 1.0, -1.0], n)
        return d - self.eps, d, length, g, tau, rho

    def psi(self, xs):
        s = min(self._terms(xs)[0], 0.0)
        return self.kappa * s * s

    def gradient(self, xs):
        s, _, _, g, _, _ = self._terms(xs)
        return 2.0 * self.kappa * min(s, 0.0) * g

    def gauss_newton(self, xs):
        s, _, _, g, _, _ = self._terms(xs)
        return 2.0 * self.kappa * (s < 0.0) * np.outer(g, g)

    def hessian(self, xs):
        s, d, length, g, tau, rho = self._terms(xs)
        if s >= 0.0:
            return np.zeros((6, 6))
        turn = np.outer(tau, rho)
        return (
            2.0
            * self.kappa
            * (
                np.outer(g, g)
                - s / length * (turn + turn.T)
                - s * d / length**2 * np.outer(rho, rho)
            )
        )

    def clamped_hessian(self, xs):
        return fem.project_psd(self.hessian(xs))


class NormalSelfContacts(SelfContacts):
    def update(self, x):
        super().update(x)
        energy = NormalVertexEdgeEnergy(self.kappa, self.eps)
        self.energies = [energy] * len(self.areas)


def letter_c(h=0.125):
    pts, tri = grid_mesh(8, 7, h, hole=lambda i, j: i >= 2 and j == 3)
    return pts, tri, np.flatnonzero(pts[:, 1] < 1e-9)


def close_letter_c(
    steps,
    dt=1.0 / 30.0,
    contacts=True,
    material=None,
    kappa=2000.0,
    eps=0.02,
    radius=0.04,
):
    if material is None:
        material = fem.StableNeoHookean(100.0, 400.0)
    rest, tri, pinned = letter_c()
    body = fem.ElasticSystem(fem.TriangleMesh(rest, tri), material)
    con = NormalSelfContacts(rest, tri, kappa, eps, radius)
    pins = particles.Constraints(rest.size)
    for i in pinned:
        pins.pin(i)
    x, v = rest.ravel(), np.zeros(rest.size)
    xs = [x]
    for _ in range(steps):
        if contacts:
            x, v = contact_step(body, con, x, v, dt, constraints=pins)
        else:
            x, v = particles.backward_euler_step(body, x, v, dt, constraints=pins)
        xs.append(x)
    return rest, tri, np.array(xs)
