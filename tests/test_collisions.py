import numpy as np
import pytest

from numsim import collisions as col


def bent_c(h=0.125, bend=0.9):
    pts, tri = col.grid_mesh(8, 7, h, hole=lambda i, j: i >= 2 and j == 3)
    top = pts[:, 1] > 3.5 * h
    reach = (pts[top, 0] / pts[:, 0].max()) ** 2
    pts[top, 1] -= bend * h * reach
    return pts, tri, col.oriented_surface_edges(tri)


def test_surface_edges_are_a_closed_outward_loop():
    pts, tri = col.grid_mesh(3, 2)
    edges = col.oriented_surface_edges(tri)
    assert len(edges) == 10
    assert sorted(edges[:, 0]) == sorted(edges[:, 1])
    n = col.surface_edge_normals(pts, edges)
    mid = 0.5 * (pts[edges[:, 0]] + pts[edges[:, 1]])
    assert np.all(np.sum(n * (mid - pts.mean(axis=0)), 1) > 0)


@pytest.mark.parametrize("d", [2, 3])
def test_point_segment_matches_dense_sampling(d):
    rng = np.random.default_rng(4)
    s = np.linspace(0.0, 1.0, 20001)[:, None]
    for _ in range(20):
        p, a, b = rng.normal(size=(3, d))
        alpha, c, dist = col.point_segment_closest(p, a, b)
        samples = a + s * (b - a)
        best = np.linalg.norm(samples - p, axis=1).min()
        assert dist == pytest.approx(best, abs=1e-6)
        assert np.allclose(c, a + alpha * (b - a))


def test_point_triangle_matches_dense_sampling():
    rng = np.random.default_rng(5)
    u, v = np.meshgrid(np.linspace(0, 1, 401), np.linspace(0, 1, 401))
    u, v = u[u + v <= 1], v[u + v <= 1]
    for _ in range(20):
        p, a, b, c = rng.normal(size=(4, 3))
        w, q, dist = col.point_triangle_closest(p, a, b, c)
        samples = a + u[:, None] * (b - a) + v[:, None] * (c - a)
        best = np.linalg.norm(samples - p, axis=1).min()
        assert dist <= best + 1e-12
        assert dist == pytest.approx(best, abs=2e-2)
        assert w.sum() == pytest.approx(1.0)
        assert np.all(w >= -1e-12)
        assert np.allclose(q, w[0] * a + w[1] * b + w[2] * c)


def test_tree_finds_every_overlapping_box():
    rng = np.random.default_rng(6)
    pts, tri, edges = bent_c()
    tree = col.AABBTree(*col.edge_boxes(pts, edges))
    for moved in (pts, pts + 0.02 * rng.normal(size=pts.shape)):
        lo, hi = col.edge_boxes(moved, edges)
        tree.refit(lo, hi)
        for q in rng.uniform(-0.1, 1.1, size=(50, 2)):
            pad = 0.05
            hit = np.all((lo - pad <= q) & (q <= hi + pad), 1)
            found = tree.query(q, q, pad)
            assert set(np.flatnonzero(hit)) <= set(found)


def test_tree_query_equals_brute_force():
    pts, tri, edges = bent_c()
    tree = col.AABBTree(*col.edge_boxes(pts, edges))
    r = 0.3 * 0.125
    slow = col.vertex_edge_contacts(pts, edges, r)
    fast = col.vertex_edge_contacts(pts, edges, r, tree)
    assert len(slow.vertex) > 0
    assert np.array_equal(slow.vertex, fast.vertex)
    assert np.array_equal(slow.edge, fast.edge)
    assert np.all(slow.distance < r)
    assert not np.any(slow.inside)


def test_flat_surface_at_rest_has_no_contacts():
    pts, tri = col.grid_mesh(4, 3, h=0.1)
    edges = col.oriented_surface_edges(tri)
    contacts = col.vertex_edge_contacts(pts.ravel(), edges, 0.15)
    assert len(contacts.vertex) == 0


def test_inside_flag_for_a_vertex_through_an_edge():
    pts, tri, edges = bent_c(bend=1.1)
    contacts = col.vertex_edge_contacts(pts, edges, 0.3 * 0.125)
    assert np.any(contacts.inside)


def test_ccd_finds_a_crossing_that_proximity_misses():
    a0, b0 = np.array([0.0, 0.0]), np.array([1.0, 0.0])
    p0, p1 = np.array([0.4, 1.0]), np.array([0.6, -1.0])
    a1, b1 = a0 + [0.0, 0.5], b0 + [0.0, 0.5]
    for p, a, b in ((p0, a0, b0), (p1, a1, b1)):
        assert col.point_segment_closest(p, a, b)[2] > 0.1
    t = col.vertex_edge_impact_time(np.array([p0, a0, b0]), np.array([p1, a1, b1]))
    assert t == pytest.approx(1.0 / 2.5)
    p, a, b = (1 - t) * np.array([p0, a0, b0]) + t * np.array([p1, a1, b1])
    assert col.point_segment_closest(p, a, b)[2] < 1e-12


def test_ccd_ignores_a_pass_beyond_the_end():
    start = np.array([[1.5, 1.0], [0.0, 0.0], [1.0, 0.0]])
    end = np.array([[1.5, -1.0], [0.0, 0.0], [1.0, 0.0]])
    assert col.vertex_edge_impact_time(start, end) is None


def test_ccd_with_a_rotating_edge():
    start = np.array([[0.5, 0.2], [0.0, 0.0], [1.0, 0.0]])
    end = np.array([[0.5, 0.2], [0.0, 0.0], [0.0, 1.0]])
    t = col.vertex_edge_impact_time(start, end)
    e = (1 - t) * start[2] + t * end[2]
    assert abs(col.cross2(e, start[0])) < 1e-12
    assert t == pytest.approx(2.0 / 7.0)


def test_convex_corner_counts_once():
    pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [1.05, 1.03], [2, 1.03], [1.05, 2]])
    tri = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]])
    edges = col.oriented_surface_edges(tri)
    contacts = col.vertex_edge_contacts(pts, edges, 0.1)
    assert sorted(contacts.vertex) == [2, 4]


def test_quadratic_roots_stable_and_degenerate():
    small, big = col.quadratic_roots(1.0, -1e8, 1.0)
    assert small == pytest.approx(1e-8, rel=1e-12)
    assert big == pytest.approx(1e8, rel=1e-12)
    assert col.quadratic_roots(1.0, -3.0, 2.0) == [1.0, 2.0]
    assert col.quadratic_roots(1e-20, 2.0, -1.0) == [0.5]
    assert col.quadratic_roots(1.0, 0.0, 1.0) == []


def test_contact_normals_point_outward():
    f0, f1, f2 = np.eye(3)
    n, z = col.face_normal(f2, f1, f0)
    assert np.allclose(n, np.ones(3) / np.sqrt(3.0))
    assert np.linalg.norm(z) == pytest.approx(np.sqrt(3.0))
    pts, tri = col.grid_mesh(3, 2)
    edges = col.oriented_surface_edges(tri)
    n2, _ = col.edge_normal(pts[edges[:, 1]], pts[edges[:, 0]])
    assert np.allclose(n2, col.surface_edge_normals(pts, edges))


def test_signed_offsets_match_the_query():
    pts, tri, edges = bent_c(bend=1.1)
    contacts = col.vertex_edge_contacts(pts, edges, 0.04)
    assert np.any(contacts.inside)
    st, w = col.vertex_edge_stencils(edges, contacts)
    assert np.allclose(w.sum(axis=1), 0.0)
    dx = col.contact_offsets(pts.ravel(), st, w, 2)
    dist = np.linalg.norm(dx, axis=1)
    assert np.allclose(dist, contacts.distance)
    gap = np.sum(dx * col.stencil_normals(pts, st, 2), axis=1)
    assert np.array_equal(gap < 0.0, contacts.inside)
    p, a, b, c = np.random.default_rng(7).normal(size=(4, 3))
    bw, q, _ = col.point_triangle_closest(p, a, b, c)
    s3, w3 = col.vertex_face_stencil(0, [1, 2, 3], bw)
    x = np.stack([p, a, b, c]).ravel()
    off = col.contact_offsets(x, s3[None], w3[None], 3)
    assert np.allclose(off[0], p - q)


def springs_on_bent_c(kd=0.0, kt=0.0):
    pts, tri, edges = bent_c(bend=1.1)
    contacts = col.vertex_edge_contacts(pts, edges, 0.04)
    st, w = col.vertex_edge_stencils(edges, contacts)
    n = col.stencil_normals(pts, st, 2)
    springs = col.PenaltySprings(st, w, n, 30.0, kd=kd, kt=kt, rest=0.04)
    return springs, pts.ravel()


def test_penalty_forces_balance_and_follow_the_normal():
    springs, x = springs_on_bent_c()
    assert np.all(springs.gaps(x) < 0.04)
    f = springs.forces(x, np.zeros_like(x)).reshape(-1, 2)
    assert np.abs(f).max() > 0.1
    assert np.allclose(f.sum(axis=0), 0.0, atol=1e-12)
    for k, n in zip(springs.stencils[:, 0], springs.normals):
        if np.sum(springs.stencils == k) == 1:
            assert abs(col.cross2(n, f[k])) < 1e-12
            assert n @ f[k] > 0.0


def test_penalty_jacobians_match_finite_differences():
    springs, x = springs_on_bent_c(kd=0.7, kt=0.3)
    rng = np.random.default_rng(8)
    v = rng.normal(size=x.shape)
    h = 1e-6
    for jac, wrt in ((springs.force_jacobian(x), 0), (springs.velocity_jacobian(x), 1)):
        fd = np.zeros_like(jac)
        for k in range(len(x)):
            e = np.zeros_like(x)
            e[k] = h
            args_p = (x + e, v) if wrt == 0 else (x, v + e)
            args_m = (x - e, v) if wrt == 0 else (x, v - e)
            fd[:, k] = (springs.forces(*args_p) - springs.forces(*args_m)) / (2 * h)
        scale = np.abs(jac).max()
        assert scale > 0.0
        assert np.allclose(jac, fd, rtol=1e-5, atol=1e-5 * scale)
        assert np.allclose(jac, jac.T)


def test_normal_spring_has_no_tangent_stiffness():
    many, x = springs_on_bent_c()
    springs = col.PenaltySprings(
        many.stencils[:1], many.weights[:1], many.normals[:1], 30.0, rest=0.04
    )
    jac = springs.force_jacobian(x)
    assert np.all(np.linalg.eigvalsh(many.force_jacobian(x)) <= 1e-9)
    k = springs.stencils[0, 0]
    n = springs.normals[0]
    slide = np.zeros_like(x)
    slide[2 * k : 2 * k + 2] = [-n[1], n[0]]
    push = np.zeros_like(x)
    push[2 * k : 2 * k + 2] = n
    assert np.abs(jac @ slide).max() < 1e-12
    assert push @ jac @ push == pytest.approx(-30.0)


def test_offset_spring_transverse_term():
    ks, eps, h = 3.0, 0.5, 1e-6
    dx = np.array([0.2, 0.1, -0.05])

    def force(y):
        length = np.linalg.norm(y)
        return -ks * (length - eps) * y / length

    fd = np.stack(
        [(force(dx + h * e) - force(dx - h * e)) / (2 * h) for e in np.eye(3)], axis=1
    )
    length = np.linalg.norm(dx)
    nn = np.outer(dx, dx) / length**2
    exact = -ks * nn - ks * (1 - eps / length) * (np.eye(3) - nn)
    printed = -ks * nn - ks * (length - eps) * (np.eye(3) - nn)
    assert np.allclose(exact, fd, rtol=1e-5, atol=1e-8)
    assert not np.allclose(printed, fd, rtol=1e-2)
    assert np.linalg.eigvalsh(-exact).min() < 0.0


def test_springs_switch_off_beyond_the_rest_length():
    springs, x = springs_on_bent_c()
    far = col.PenaltySprings(
        springs.stencils, springs.weights, springs.normals, 30.0, rest=-1.0
    )
    assert not np.any(far.forces(x, x))
    assert not np.any(far.force_jacobian(x))


def test_dropped_vertex_rests_at_the_static_gap():
    ks = 4000.0
    y = col.drop_vertex_on_edge(ks, steps=400)
    assert y.min() > 0.0
    assert y[-1] == pytest.approx(0.05 - 9.8 / ks, abs=1e-5)
    soft = col.drop_vertex_on_edge(400.0, steps=400)
    assert soft.min() < 0.0
    assert soft[-1] == pytest.approx(0.05 - 9.8 / 400, abs=1e-4)
    offset = col.drop_vertex_on_edge(400.0, normal="offset")
    assert offset[-1] < -1.0
    assert col.drop_vertex_on_edge(50.0)[-1] < -1.0


def vf_state(seed=11, height=0.02):
    rng = np.random.default_rng(seed)
    f = np.array([[0.0, 0.0, 0.0], [1.0, 0.1, 0.0], [0.2, 0.9, 0.0]])
    f += 0.05 * rng.normal(size=(3, 3))
    n, _ = col.face_normal(f[2], f[1], f[0])
    p = f.mean(axis=0) + 0.1 * (f[1] - f[0]) + height * n
    return np.stack([p, f[2], f[1], f[0]]), f


def central(fun, x, h=1e-6):
    cols = []
    for e in np.eye(len(x)):
        cols.append((np.asarray(fun(x + h * e)) - np.asarray(fun(x - h * e))) / (2 * h))
    return np.stack(cols, axis=-1)


def test_normal_gradient_matches_finite_differences():
    x = np.random.default_rng(12).normal(size=12)
    n, dndx = col.face_normal_gradient(x)
    fd = central(lambda y: col.face_normal_gradient(y)[0], x)
    assert np.allclose(dndx, fd, rtol=1e-5, atol=1e-8)
    assert not np.any(dndx[:, :3])
    assert np.allclose(n @ dndx, 0.0)
    xs = x.reshape(4, 3)
    z = np.cross(xs[1] - xs[2], xs[3] - xs[2])
    dz = col.face_cross_gradient(x)
    raw = dz / np.linalg.norm(z) - np.outer(z, z @ dz) / (z @ z) ** 1.5
    assert np.allclose(raw, dndx)


def test_weighted_normal_hessian_matches_finite_differences():
    x = np.random.default_rng(13).normal(size=12)
    full = np.stack([col.face_normal_hessian_dot(x, c) for c in np.eye(3)])
    fd = central(lambda y: col.face_normal_gradient(y)[1], x)
    assert np.allclose(full, fd, rtol=1e-5, atol=1e-7)
    c = np.array([0.3, -1.2, 0.7])
    assert np.allclose(
        col.face_normal_hessian_dot(x, c), np.einsum("a,aij->ij", c, full)
    )


def test_vf_energy_derivatives_match_finite_differences():
    xs, _ = vf_state(height=-0.01)
    x = xs.ravel()
    e = col.NormalVertexFaceEnergy(3.0, eps=0.05)
    g = e.gradient(x)
    assert e.psi(x) > 0.0
    assert np.allclose(g, central(e.psi, x), rtol=1e-5, atol=1e-9)
    h = e.hessian(x)
    fd = central(e.gradient, x)
    assert np.allclose(h, fd, rtol=1e-5, atol=1e-7)
    assert np.allclose(h, h.T)


def test_vf_energy_switches_off_beyond_eps():
    xs, _ = vf_state(height=0.08)
    e = col.NormalVertexFaceEnergy(3.0, eps=0.05)
    assert e.psi(xs) == 0.0
    assert not np.any(e.gradient(xs))
    assert not np.any(e.hessian(xs))


def test_any_face_point_gives_the_same_energy():
    xs, _ = vf_state(seed=14, height=0.01)
    rng = np.random.default_rng(15)
    base = col.NormalVertexFaceEnergy(2.0, eps=0.05)
    for bary in rng.dirichlet(np.ones(3), size=4):
        w = np.concatenate([[1.0], -bary])
        other = col.NormalVertexFaceEnergy(2.0, 0.05, w)
        assert other.psi(xs) == pytest.approx(base.psi(xs))
        assert np.allclose(other.gradient(xs), base.gradient(xs))
        assert np.allclose(other.hessian(xs), base.hessian(xs))
    dumb = col.NormalVertexFaceEnergy(2.0, 0.05, [1, 0, 0, 0])
    assert dumb.psi(xs + 1.0) != pytest.approx(dumb.psi(xs))
    assert base.psi(xs + 1.0) == pytest.approx(base.psi(xs))


def test_vf_energy_matches_penalty_springs_at_closest_point():
    xs, f = vf_state(seed=16, height=-0.015)
    kappa, eps = 4.0, 0.05
    pts = np.concatenate([xs[:1], f])
    w, q, _ = col.point_triangle_closest(pts[0], *f)
    stencil, weights = col.vertex_face_stencil(0, [1, 2, 3], w)
    x = pts.ravel()
    normals = col.stencil_normals(x, stencil[None], 3)
    springs = col.PenaltySprings(
        stencil[None], weights[None], normals, 2 * kappa, rest=eps
    )
    e = col.NormalVertexFaceEnergy(kappa, eps)
    local = pts[stencil].ravel()
    grad = col.scatter_vectors(e.gradient(local)[None], stencil[None], 12, 3)
    assert np.allclose(springs.forces(x, np.zeros(12)), -grad)
    gn = col.scatter_matrices(e.gauss_newton(local)[None], stencil[None], 12, 3)
    assert np.allclose(springs.force_jacobian(x), -gn)
    full = col.scatter_matrices(e.hessian(local)[None], stencil[None], 12, 3)
    assert not np.allclose(full, gn)


def test_vf_forces_keep_momentum_and_torque():
    xs, _ = vf_state(seed=17, height=-0.02)
    e = col.NormalVertexFaceEnergy(5.0, eps=0.05)
    f = -e.gradient(xs).reshape(4, 3)
    assert np.allclose(f.sum(axis=0), 0.0, atol=1e-12)
    assert np.allclose(np.cross(xs, f).sum(axis=0), 0.0, atol=1e-12)
    t, n, _, s, _ = e._terms(xs)
    frozen = -2 * e.kappa * s * np.outer(e.weights, n)
    assert np.allclose(frozen.sum(axis=0), 0.0)
    torque = np.cross(xs, frozen).sum(axis=0)
    assert np.linalg.norm(torque) > 1e-3


def test_vf_hessian_is_indefinite_in_compression():
    xs, _ = vf_state(seed=18, height=-0.03)
    e = col.NormalVertexFaceEnergy(5.0, eps=0.05)
    assert np.linalg.eigvalsh(e.hessian(xs)).min() < -1e-6
    assert np.linalg.eigvalsh(e.gauss_newton(xs)).min() > -1e-9


def edge_pair(height, along=0.3, seed=21):
    rng = np.random.default_rng(seed)
    a = np.array([1.0, 0.0]) + 0.05 * rng.normal(size=2)
    b = 0.05 * rng.normal(size=2)
    n, _ = col.edge_normal(b, a)
    p = a + along * (b - a) + height * n
    alpha, _, _ = col.point_segment_closest(p, a, b)
    xs = np.stack([p, b, a])
    return xs, np.array([1.0, -alpha, alpha - 1.0])


def face_pair(height, seed=11):
    xs, f = vf_state(seed=seed, height=height)
    w, _, _ = col.point_triangle_closest(xs[0], *f)
    _, weights = col.vertex_face_stencil(0, [1, 2, 3], w)
    return xs, weights


@pytest.mark.parametrize("pair", [edge_pair, face_pair])
@pytest.mark.parametrize("height", [0.02, -0.02])
def test_sqrt_energy_derivatives_pass_the_sweep(pair, height):
    xs, w = pair(height)
    e = col.SqrtVertexFaceEnergy(3.0, w, eps=0.05)
    x = xs.ravel()
    assert e.side(x) == np.sign(height)
    g, h = e.gradient(x), e.hessian(x)
    for fun, exact in [(e.psi, g), (e.gradient, h)]:
        err = col.fd_errors(fun, x, exact)
        assert err.min() < 1e-5
        slope = col.observed_order(err)[0]
        assert slope == pytest.approx(1.0, rel=0.05)
        cen = col.fd_errors(fun, x, exact, central=True)
        slope = col.observed_order(cen)[0]
        assert slope == pytest.approx(2.0, rel=0.05)
    assert np.allclose(h, central(e.gradient, x), atol=1e-7)


def test_rounding_error_grows_below_the_best_step():
    xs, w = edge_pair(-0.03)
    e = col.SqrtVertexFaceEnergy(3.0, w, eps=0.05)
    steps = np.array([1e-8, 1e-12])
    err = col.fd_errors(e.psi, xs, e.gradient(xs), steps)
    assert err[1] > 10 * err[0]


@pytest.mark.parametrize("height", [0.02, -0.02])
def test_sqrt_energy_matches_normal_energy_above_face(height):
    xs, w = face_pair(height)
    sq = col.SqrtVertexFaceEnergy(3.0, w, eps=0.05)
    nm = col.NormalVertexFaceEnergy(3.0, eps=0.05)
    expect = 3.0 * (abs(height) + 0.05 * np.sign(-height)) ** 2
    assert sq.psi(xs) == pytest.approx(expect)
    assert nm.psi(xs) == pytest.approx(expect)
    assert np.allclose(sq.gradient(xs), nm.gradient(xs))
    assert not np.allclose(sq.hessian(xs), nm.hessian(xs))


def test_sqrt_energy_is_continuous_and_one_sided():
    eps = 0.05
    up, w_up = edge_pair(1e-9)
    down, w_down = edge_pair(-1e-9)
    above = col.SqrtVertexFaceEnergy(2.0, w_up, eps)
    below = col.SqrtVertexFaceEnergy(2.0, w_down, eps)
    assert (above.side(up), below.side(down)) == (1.0, -1.0)
    assert above.psi(up) == pytest.approx(below.psi(down))
    assert np.allclose(above.gradient(up), below.gradient(down), atol=1e-7)
    for height in [eps, 0.06]:
        xs, w = edge_pair(height)
        e = col.SqrtVertexFaceEnergy(2.0, w, eps)
        assert e.psi(xs) == pytest.approx(0.0, abs=1e-20)
        assert np.allclose(e.gradient(xs), 0.0, atol=1e-9)


@pytest.mark.parametrize(
    "height, eps, sign", [(-0.02, 0.0, 1), (0.02, 0.05, -1), (-0.02, 0.05, 1)]
)
def test_frozen_point_acts_as_a_tangent_spring(height, eps, sign):
    xs, w = edge_pair(height)
    e = col.SqrtVertexFaceEnergy(2.0, w, eps)
    r = np.linalg.norm(w @ xs)
    tangent = xs[1] - xs[2]
    delta = 1e-6 * tangent / np.linalg.norm(tangent)
    moved = xs.copy()
    moved[0] += delta
    change = -(e.gradient(moved) - e.gradient(xs))[:2]
    stiff = 2.0 * e.kappa * (1.0 - e.side(xs) * eps / r)
    assert np.sign(stiff) == sign
    assert np.allclose(change, -stiff * delta, rtol=1e-4)


def test_frozen_tangent_stiffness_grows_near_the_face():
    kappa, eps, depth = 2.0, 0.05, 1e-3
    xs, w = edge_pair(-depth)
    e = col.SqrtVertexFaceEnergy(kappa, w, eps)
    tangent = xs[1] - xs[2]
    tangent /= np.linalg.norm(tangent)
    stiff = tangent @ e.t_hessian(xs) @ tangent
    assert stiff == pytest.approx(2 * kappa * (1 + eps / depth), rel=1e-6)
    assert stiff > 50 * 2 * kappa


def test_vertex_on_the_face_keeps_its_force():
    kappa, eps = 2.0, 0.05
    xs, w = edge_pair(0.0)
    e = col.SqrtVertexFaceEnergy(kappa, w, eps)
    assert np.linalg.norm(w @ xs) < e.tiny
    n, _ = col.edge_normal(xs[1], xs[2])
    force = -e.gradient(xs)[:2]
    assert np.allclose(force, 2 * kappa * eps * n)
    below, w_below = edge_pair(-1e-9)
    near = col.SqrtVertexFaceEnergy(kappa, w_below, eps)
    assert np.allclose(force, -near.gradient(below)[:2], atol=1e-7)
    assert np.all(np.isfinite(e.hessian(xs)))


def test_sqrt_hessian_clamp_is_psd():
    xs, w = edge_pair(0.02)
    e = col.SqrtVertexFaceEnergy(3.0, w, eps=0.05)
    assert np.linalg.eigvalsh(e.hessian(xs)).min() < -1.0
    lam = np.linalg.eigvalsh(e.clamped_hessian(xs))
    assert lam.min() > -1e-9 and lam.max() > 1.0
    inside, w_in = edge_pair(-0.02)
    e_in = col.SqrtVertexFaceEnergy(3.0, w_in, eps=0.05)
    assert np.allclose(e_in.hessian(inside), e_in.clamped_hessian(inside))


def test_side_matches_the_inside_flag_on_a_mesh():
    pts, tri, edges = bent_c(bend=1.1)
    contacts = col.vertex_edge_contacts(pts, edges, 0.04)
    st, w = col.vertex_edge_stencils(edges, contacts)
    sides = [
        col.SqrtVertexFaceEnergy(1.0, wi, 0.02).side(pts[si]) for si, wi in zip(st, w)
    ]
    assert np.any(contacts.inside) and not np.all(contacts.inside)
    assert np.array_equal(np.array(sides) < 0, contacts.inside)


def test_sweep_catches_wrong_gradients():
    kappa, eps = 1.5, 0.05
    xs, w = edge_pair(-0.02)
    x = xs.ravel()
    e = col.SqrtVertexFaceEnergy(kappa, w, eps)
    assert e.side(x) == -1.0
    t = w @ xs
    r = np.linalg.norm(t)
    u = t / r
    flipped = -2 * kappa * (r + eps) * e.dtdx.T @ u
    err = col.fd_errors(e.psi, x, flipped)
    assert err.min() == pytest.approx(2.0, rel=1e-3)
    alpha = -w[1]
    bad_b = np.kron([[1.0, alpha - 2.0, 1.0 - alpha]], np.eye(2))
    bad_grad = 2 * kappa * (r + eps) * bad_b.T @ u
    assert col.fd_errors(e.psi, x, bad_grad).min() > 0.1


def test_sweep_misses_an_always_inside_energy():
    kappa, eps = 1.5, 0.05
    xs, w = edge_pair(eps)
    b = np.kron(w[None], np.eye(2))

    def psi(y):
        return kappa * (np.linalg.norm(b @ y) + eps) ** 2

    def grad(y):
        t = b @ y
        r = np.linalg.norm(t)
        return 2 * kappa * (r + eps) * b.T @ (t / r)

    x = xs.ravel()
    assert col.fd_errors(psi, x, grad(x)).min() < 1e-5
    assert psi(x) > 0.01
    e = col.SqrtVertexFaceEnergy(kappa, w, eps)
    assert e.psi(x) == pytest.approx(0.0, abs=1e-20)


def pressed_blocks(depth, slide=0.01):
    pts, tri = col.block_pair()
    top = pts[:, 1] > 0.55
    x = pts.copy()
    x[top] += [slide, -depth]
    return pts, tri, x.ravel(), top


def test_edge_spring_body_derivatives():
    pts, tri = col.block_pair()
    rng = np.random.default_rng(5)
    x = (1.1 * pts + 0.005 * rng.normal(size=pts.shape)).ravel()
    body = col.EdgeSpringBody(pts, tri, k=40.0)
    assert np.allclose(-body.forces(x, None), central(body.energy, x), atol=1e-6)
    fd = central(lambda y: body.forces(y, None), x)
    assert np.allclose(body.force_jacobian(x), fd, atol=1e-5)
    area = col.triangle_areas(pts, tri).sum()
    assert body.mass.sum() == pytest.approx(2 * area)


def test_self_contact_derivatives_inside():
    pts, tri, x, _ = pressed_blocks(0.12)
    con = col.SelfContacts(pts, tri, 500.0, 0.05, 0.08)
    con.update(x)
    assert len(con.energies) == 4
    assert np.all(con.contacts.inside)
    f = con.forces(x, None)
    assert np.allclose(-f, central(con.energy, x), atol=1e-6)
    assert np.allclose(f.reshape(-1, 2).sum(axis=0), 0.0)
    k = con.force_jacobian(x)
    fd = central(lambda y: con.forces(y, None), x)
    assert np.allclose(k, fd, atol=1e-4)
    assert np.linalg.eigvalsh(k).max() < 1e-9
    assert np.allclose(con.damping_matrix(x), -1e-4 * k)


def test_rayleigh_damping_is_diagonal_in_the_modes():
    pts, tri = col.grid_mesh(3, 2, 0.25)
    body = col.EdgeSpringBody(pts, tri, k=50.0)
    x0 = pts.ravel()
    alpha, beta = 0.1, 0.2
    c = col.rayleigh_damping(body, x0, alpha, beta)
    h0 = -body.force_jacobian(x0)
    s = 1.0 / np.sqrt(body.mass)
    w2, q = np.linalg.eigh(s[:, None] * h0 * s[None, :])
    phi = s[:, None] * q
    w2 = np.maximum(w2, 0.0)
    assert np.sum(w2 < 1e-9) == 3
    expect = np.diag(alpha + beta * w2)
    assert np.allclose(phi.T @ c @ phi, expect, atol=1e-8)
    assert np.linalg.eigvalsh(c).min() > 0.0


def test_frozen_rayleigh_damps_a_turned_spin():
    pts, tri = col.grid_mesh(3, 2, 0.25)
    body = col.EdgeSpringBody(pts, tri, k=50.0)
    h0 = -body.force_jacobian(pts.ravel())
    center = pts.mean(axis=0)
    frozen, current = [], []
    for theta in [0.0, 0.5 * np.pi]:
        c, s = np.cos(theta), np.sin(theta)
        r = (pts - center) @ np.array([[c, s], [-s, c]])
        v = np.stack([-r[:, 1], r[:, 0]], axis=1).ravel()
        h = -body.force_jacobian((center + r).ravel())
        frozen.append(v @ h0 @ v)
        current.append(v @ h @ v)
    assert frozen[0] == pytest.approx(0.0, abs=1e-10)
    assert frozen[1] > 10.0
    assert np.allclose(current, 0.0, atol=1e-10)


def pushed_slabs(h, rest_gap, unit=False):
    n, m = int(round(1.2 / h)), int(round(0.4 / h))
    lo, tri = col.grid_mesh(n, m, h)
    hi = lo + [0.5 * h, 0.4 + rest_gap]
    rest = np.vstack([lo, hi])
    tri = np.vstack([tri, tri + len(lo)])
    x = rest.copy()
    x[len(lo) :, 1] -= rest_gap - 0.01
    con = col.SelfContacts(rest, tri, 100.0, 0.03, 0.04)
    con.update(x)
    if unit:
        con.areas = np.ones_like(con.areas)
    f = con.forces(x, None).reshape(-1, 2)
    return f[len(lo) :, 1].sum(), len(con.energies)


def test_length_weight_does_not_depend_on_the_mesh():
    cases = [(0.2, 0.1), (0.1, 0.1), (0.1, 0.3)]
    (f1, c1), (f2, c2), (f3, _) = [pushed_slabs(*c) for c in cases]
    assert c2 == 2 * c1
    assert f1 > 0.0
    assert f2 == pytest.approx(f1) and f3 == pytest.approx(f1)
    u1, u2 = (pushed_slabs(h, 0.1, unit=True)[0] for h in (0.2, 0.1))
    assert u2 == pytest.approx(2 * u1)


def test_contact_step_divides_momentum_by_the_mass_term():
    pts, tri = col.block_pair()
    body = col.EdgeSpringBody(pts, tri, k=100.0)
    con = col.SelfContacts(pts, tri, 300.0, 0.05, 0.08)
    top = pts[:, 1] > 0.55
    x = pts.ravel().copy()
    v = np.zeros_like(pts)
    v[top] = [0.2, -1.0]
    v = v.ravel()
    alpha, dt = 0.3, 1.0 / 30.0
    c = col.rayleigh_damping(body, x, alpha, 0.2)
    hits = 0
    for _ in range(10):
        p = (body.mass * v).reshape(-1, 2).sum(axis=0)
        x, v = col.contact_step(body, con, x, v, dt, rayleigh=c)
        hits += len(con.energies)
        after = (body.mass * v).reshape(-1, 2).sum(axis=0)
        assert np.allclose(after, p / (1 + alpha * dt))
    assert hits > 0


def negate_first_step(body, con, x, v, dt):
    con.update(x)
    p = x.reshape(-1, 2)
    kc = np.zeros((x.size, x.size))
    for a, e, s in zip(con.areas, con.energies, con.stencils):
        lam, vec = np.linalg.eigh(-a * e.hessian(p[s]))
        dofs = col.stencil_dofs(s[None], 2)[0]
        local = (vec * np.maximum(lam, 0.0)) @ vec.T
        kc[np.ix_(dofs, dofs)] += local
    k = body.force_jacobian(x) + kc
    m = np.diag(body.mass)
    a_mat = m - dt * con.beta * kc - dt**2 * k
    f = body.forces(x, v) + con.forces(x, v)
    dx = np.linalg.solve(a_mat, dt**2 * f + dt * body.mass * v)
    return x + dx, dx / dt


def colliding_blocks_energy(negate_first, steps=45):
    pts, tri = col.block_pair()
    body = col.EdgeSpringBody(pts, tri, k=100.0)
    con = col.SelfContacts(pts, tri, 300.0, 0.05, 0.08)
    top = pts[:, 1] > 0.55
    x = pts.ravel().copy()
    v = np.zeros_like(pts)
    v[top, 1], v[~top, 1] = -1.0, 1.0
    v = v.ravel()
    energy = [0.5 * v @ (body.mass * v)]
    for _ in range(steps):
        if negate_first:
            x, v = negate_first_step(body, con, x, v, 1 / 30)
        else:
            x, v = col.contact_step(body, con, x, v, 1 / 30)
        energy.append(0.5 * v @ (body.mass * v) + body.energy(x) + con.energy(x))
    return np.array(energy)


def test_contact_step_never_adds_energy():
    book = colliding_blocks_energy(negate_first=False)
    assert np.all(np.diff(book) < 1e-12)
    assert book[-1] < 0.5 * book[0]
    wrong = colliding_blocks_energy(negate_first=True)
    assert wrong.max() > 2.0 * wrong[0]


def test_negating_before_the_clamp_drops_the_normal_stiffness():
    kappa, a = 3.0, 0.5
    xs, w = edge_pair(0.02)
    e = col.SqrtVertexFaceEnergy(kappa, w, eps=0.05)
    assert e.side(xs) == 1.0
    lam, vec = np.linalg.eigh(-a * e.hessian(xs))
    wrong = (vec * np.maximum(lam, 0.0)) @ vec.T
    book = -a * e.clamped_hessian(xs)
    n = np.zeros(6)
    n[:2] = col.stencil_normals(xs, np.array([[0, 1, 2]]), 2)[0]
    assert n @ book @ n == pytest.approx(-2 * kappa * a)
    assert n @ wrong @ n == pytest.approx(0.0, abs=1e-12)
    assert np.linalg.eigvalsh(wrong).max() > 0.1
    assert np.linalg.eigvalsh(book).max() < 1e-12


def moving_edge_energy(kappa, eps):
    def energy(y):
        w = col.edge_stencil_weights(y)
        return col.SqrtVertexFaceEnergy(kappa, w, eps)

    return (lambda y: energy(y).psi(y), lambda y: energy(y).gradient(y))


@pytest.mark.parametrize("height", [0.02, -0.02])
def test_hand_entries_match_the_closed_form(height):
    kappa, eps = 3.0, 0.05
    xs, w = edge_pair(height)
    e = col.SqrtVertexFaceEnergy(kappa, w, eps)
    t = w @ xs
    r = np.linalg.norm(t)
    side = e.side(xs)
    s = side * r - eps
    u = t / r
    grad = np.zeros(6)
    hess = np.zeros((6, 6))
    for i, k in np.ndindex(3, 2):
        grad[2 * i + k] = 2 * kappa * s * side * w[i] * u[k]
        for j, l in np.ndindex(3, 2):
            h_kl = u[k] * u[l] + side * s / r * ((k == l) - u[k] * u[l])
            hess[2 * i + k, 2 * j + l] = 2 * kappa * w[i] * w[j] * h_kl
    assert np.allclose(grad, e.gradient(xs))
    assert np.allclose(hess, e.hessian(xs))
    blocks = np.kron(np.outer(w, w), e.t_hessian(xs))
    assert np.allclose(blocks, e.hessian(xs))


@pytest.mark.parametrize(
    "height, along", [(0.02, 0.3), (-0.02, 0.6), (-0.015, 1.02), (0.01, -0.03)]
)
def test_frozen_weights_give_the_exact_gradient(height, along):
    kappa, eps = 3.0, 0.05
    xs, w = edge_pair(height, along)
    x = xs.ravel()
    assert np.allclose(col.edge_stencil_weights(x), w)
    psi, _ = moving_edge_energy(kappa, eps)
    frozen = col.SqrtVertexFaceEnergy(kappa, w, eps)
    assert np.abs(frozen.gradient(x)).max() > 0.01
    assert np.allclose(central(psi, x), frozen.gradient(x), atol=1e-8)


@pytest.mark.parametrize("height", [0.02, -0.02])
def test_exact_hessian_drops_the_tangent_spring(height):
    kappa, eps = 3.0, 0.05
    xs, w = edge_pair(height)
    x = xs.ravel()
    _, grad = moving_edge_energy(kappa, eps)
    exact = col.sqrt_edge_exact_hessian(kappa, x, eps)
    assert np.allclose(exact, central(grad, x), atol=1e-6)
    e = col.SqrtVertexFaceEnergy(kappa, w, eps)
    frozen = e.hessian(x)
    assert np.linalg.matrix_rank(frozen - exact, tol=1e-8) == 1
    slide = np.zeros(6)
    edge = xs[1] - xs[2]
    slide[:2] = edge / np.linalg.norm(edge)
    r = np.linalg.norm(w @ xs)
    eta = 1.0 - e.side(x) * eps / r
    assert slide @ exact @ slide == pytest.approx(0.0, abs=1e-9)
    stiff = 2 * kappa * eta
    assert slide @ frozen @ slide == pytest.approx(stiff)
    assert np.linalg.eigvalsh(exact).min() < -1e-3


def test_frozen_hessian_is_exact_beyond_the_edge():
    kappa, eps = 3.0, 0.05
    xs, w = edge_pair(-0.015, along=1.02)
    x = xs.ravel()
    assert np.allclose(col.edge_alpha_gradient(x), 0.0)
    frozen = col.SqrtVertexFaceEnergy(kappa, w, eps).hessian(x)
    exact = col.sqrt_edge_exact_hessian(kappa, x, eps)
    assert np.abs(frozen).max() > 1.0
    assert np.allclose(exact, frozen)
    _, grad = moving_edge_energy(kappa, eps)
    assert np.allclose(exact, central(grad, x), atol=1e-6)


@pytest.mark.parametrize("height", [0.02, -0.02])
def test_moving_energy_is_the_normal_energy(height):
    kappa, eps = 3.0, 0.05
    xs, _ = edge_pair(height)
    psi, _ = moving_edge_energy(kappa, eps)
    n, _ = col.edge_normal(xs[1], xs[2])
    gap = n @ (xs[0] - xs[2])
    assert gap == pytest.approx(height)
    expect = kappa * (gap - eps) ** 2
    assert psi(xs.ravel()) == pytest.approx(expect)


def test_edge_normal_gradient_matches_finite_differences():
    xs, _ = edge_pair(0.03)
    x = xs.ravel()
    n, dndx = col.edge_normal_gradient(x)
    fd = central(lambda y: col.edge_normal_gradient(y)[0], x)
    assert np.allclose(dndx, fd, rtol=1e-5, atol=1e-8)
    e = xs[1] - xs[2]
    length = np.linalg.norm(e)
    short = -np.outer(e / length, n) @ col.EDGE_OF_X / length
    assert np.allclose(dndx, short)
    z = np.array([e[1], -e[0]])
    line = (np.array([0.0, -1.0]) + z * (xs[2, 0] - xs[1, 0]) / length**2) / length
    assert np.allclose(dndx[:, 2], line)


def test_edge_normal_hessian_matches_finite_differences():
    x = np.random.default_rng(31).normal(size=6)
    full = np.stack([col.edge_normal_hessian_dot(x, c) for c in np.eye(2)])
    fd = central(lambda y: col.edge_normal_gradient(y)[1], x)
    assert np.allclose(full, fd, rtol=1e-5, atol=1e-7)
    assert not np.any(full[:, :2]) and not np.any(full[:, :, :2])
    k11 = full[:, 2:4, 2:4]
    assert np.allclose(full[:, 4:, 4:], k11)
    assert np.allclose(full[:, 2:4, 4:], -k11)
    c = np.array([0.4, -1.1])
    assert np.allclose(
        col.edge_normal_hessian_dot(x, c), np.einsum("a,aij->ij", c, full)
    )


@pytest.mark.parametrize("height", [0.02, -0.02])
def test_ve_energy_derivatives_match_finite_differences(height):
    xs, _ = edge_pair(height)
    x = xs.ravel()
    e = col.NormalVertexEdgeEnergy(3.0, eps=0.05)
    assert e.psi(x) > 0.0
    assert np.allclose(e.gradient(x), central(e.psi, x), rtol=1e-5, atol=1e-9)
    h = e.hessian(x)
    assert np.allclose(h, central(e.gradient, x), rtol=1e-5, atol=1e-7)
    assert np.allclose(h, h.T)
    assert not np.allclose(h[:2, 2:4], h[:2, 2:4].T)
    s, _, _, g, _, _ = e._terms(x)
    n, dndx = col.edge_normal_gradient(x)
    dt = np.kron([[1.0, 0.0, -1.0]], np.eye(2))
    t = xs[0] - xs[2]
    mixed = dt.T @ dndx
    dg = mixed + mixed.T + col.edge_normal_hessian_dot(x, t)
    assert np.allclose(h, 2 * e.kappa * (np.outer(g, g) + s * dg))
    assert not np.allclose(h, 2 * e.kappa * s * dg, rtol=1e-2)


def test_ve_energy_switches_off_beyond_eps():
    xs, _ = edge_pair(0.08)
    e = col.NormalVertexEdgeEnergy(3.0, eps=0.05)
    assert e.psi(xs) == 0.0
    assert not np.any(e.gradient(xs))
    assert not np.any(e.hessian(xs))


@pytest.mark.parametrize("along", [0.3, 1.2])
def test_ve_force_is_the_push_at_the_foot_point(along):
    kappa, eps = 4.0, 0.05
    xs, w = edge_pair(-0.02, along)
    e = col.NormalVertexEdgeEnergy(kappa, eps)
    n, _ = col.edge_normal(xs[1], xs[2])
    s = n @ (xs[0] - xs[2]) - eps
    foot = np.array([1.0, -along, along - 1.0])
    f = -e.gradient(xs).reshape(3, 2)
    assert np.allclose(f, -2 * kappa * s * np.outer(foot, n))
    assert np.allclose(f.sum(axis=0), 0.0, atol=1e-12)
    torque = col.cross2(xs, f).sum()
    assert torque == pytest.approx(0.0, abs=1e-12)
    sqrt = col.SqrtVertexFaceEnergy(kappa, w, eps)
    same = np.allclose(sqrt.gradient(xs), e.gradient(xs))
    assert same == (0.0 < along < 1.0)


@pytest.mark.parametrize("height", [0.02, -0.02])
def test_ve_hessian_is_the_moving_sqrt_hessian(height):
    kappa, eps = 3.0, 0.05
    xs, _ = edge_pair(height)
    h = col.NormalVertexEdgeEnergy(kappa, eps).hessian(xs)
    exact = col.sqrt_edge_exact_hessian(kappa, xs, eps)
    assert np.allclose(h, exact)
    assert np.linalg.eigvalsh(h).min() < -1e-3
    beyond, _ = edge_pair(height, along=1.2)
    h = col.NormalVertexEdgeEnergy(kappa, eps).hessian(beyond)
    exact = col.sqrt_edge_exact_hessian(kappa, beyond, eps)
    assert not np.allclose(h, exact, rtol=1e-2)


def test_normal_self_contacts_derivatives():
    pts, tri, x, _ = pressed_blocks(0.12)
    con = col.NormalSelfContacts(pts, tri, 500.0, 0.05, 0.08)
    con.update(x)
    assert len(con.energies) == 4
    f = con.forces(x, None)
    assert np.allclose(-f, central(con.energy, x), atol=1e-6)
    assert np.allclose(f.reshape(-1, 2).sum(axis=0), 0.0)
    assert np.linalg.eigvalsh(con.force_jacobian(x)).max() < 1e-9


def test_letter_c_stays_open_only_with_contacts():
    low = {}
    for contacts in (True, False):
        rest, tri, xs = col.close_letter_c(24, contacts=contacts)
        top = rest[:, 1] > 0.45
        low[contacts] = xs[:, 1::2][:, top].min()
        if contacts:
            p = xs[-1].reshape(-1, 2)
            assert np.all(
                col.cross2(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
                > 0.0
            )
            con = col.NormalSelfContacts(rest, tri, 2000.0, 0.02, 0.04)
            for x in xs:
                con.update(x)
                p = x.reshape(-1, 2)
                for s in con.stencils:
                    assert con.energies[0]._terms(p[s])[1] > 0.0
    assert low[True] > 0.36
    assert low[False] < 0.25
