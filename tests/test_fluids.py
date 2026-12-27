import numpy as np

from numsim import fluids

IN = fluids.INTERIOR


def grid(nx=14, ny=11, dx=0.1):
    X, Y = fluids.cell_centers(nx, ny, dx)
    return X, Y, dx


def refined_grids():
    for n in (16, 32, 64):
        dx = 1.0 / n
        X, Y = fluids.cell_centers(n + 2, n + 2, dx)
        yield X, Y, dx


def order_of(errors):
    e = np.asarray(errors)
    return np.log2(e[:-1] / e[1:])


def test_central_differences_exact_on_quadratics():
    X, Y, dx = grid()
    q = X**2 + 3 * X * Y - 2 * Y**2
    assert np.allclose(fluids.ddx(q, dx)[IN], (2 * X + 3 * Y)[IN])
    assert np.allclose(fluids.ddy(q, dx)[IN], (3 * X - 4 * Y)[IN])


def test_central_differences_are_second_order():
    errors = []
    for X, Y, dx in refined_grids():
        q = np.sin(2 * X) * np.cos(3 * Y)
        exact = 2 * np.cos(2 * X) * np.cos(3 * Y)
        errors.append(np.abs(fluids.ddx(q, dx) - exact)[IN].max())
    assert np.all(np.abs(order_of(errors) - 2.0) < 0.2)


def test_operators_leave_ghost_ring_zero():
    X, Y, dx = grid()
    q = np.exp(X) * np.sin(Y)
    ring = np.ones(q.shape, dtype=bool)
    ring[IN] = False
    for out in (
        fluids.ddx(q, dx),
        fluids.ddy(q, dx),
        fluids.laplacian(q, dx),
        fluids.divergence(q, q, dx),
    ):
        assert np.all(out[ring] == 0.0)


def test_laplacian_exact_on_quadratics():
    X, Y, dx = grid()
    lap = fluids.laplacian(X**2 + Y**2, dx)
    assert np.allclose(lap[IN], 4.0)


def test_vector_laplacian_does_not_mix_components():
    X, Y, dx = grid()
    lap_u, lap_v = fluids.vector_laplacian(0 * X, X**2, dx)
    assert np.allclose(lap_u[IN], 0.0)
    assert np.allclose(lap_v[IN], 2.0)


def test_laplacian_is_second_order():
    errors = []
    for X, Y, dx in refined_grids():
        q = np.sin(2 * X) * np.cos(3 * Y)
        err = fluids.laplacian(q, dx) + 13.0 * q
        errors.append(np.abs(err)[IN].max())
    assert np.all(np.abs(order_of(errors) - 2.0) < 0.2)


def test_divergence_of_simple_fields():
    X, Y, dx = grid()
    assert np.allclose(fluids.divergence(X, Y, dx)[IN], 2.0)
    assert np.allclose(fluids.divergence(-Y, X, dx)[IN], 0.0)


def test_stream_function_velocity_is_divergence_free():
    rng = np.random.default_rng(5)
    psi = rng.standard_normal((20, 17))
    dx = 0.05
    u = fluids.ddy(psi, dx)
    v = -fluids.ddx(psi, dx)
    div = fluids.divergence(u, v, dx)
    assert np.abs(div[2:-2, 2:-2]).max() < 1e-9


def test_jacobian_trace_is_divergence():
    rng = np.random.default_rng(6)
    u, v = rng.standard_normal((2, 12, 9))
    J = fluids.velocity_gradient(u, v, 0.1)
    trace = J[..., 0, 0] + J[..., 1, 1]
    assert np.allclose(trace, fluids.divergence(u, v, 0.1))


def test_velocity_gradient_of_known_field():
    X, Y, dx = grid()
    J = fluids.velocity_gradient(X * Y, X**2 - Y, dx)
    assert np.allclose(J[..., 0, 0][IN], Y[IN])
    assert np.allclose(J[..., 0, 1][IN], X[IN])
    assert np.allclose(J[..., 1, 0][IN], 2 * X[IN])
    assert np.allclose(J[..., 1, 1][IN], -1.0)


def test_self_advection_is_jacobian_times_velocity():
    rng = np.random.default_rng(7)
    u, v = rng.standard_normal((2, 12, 9))
    adv_u, adv_v = fluids.self_advection(u, v, 0.1)
    J = fluids.velocity_gradient(u, v, 0.1)
    Ju = np.einsum("ijab,ijb->ija", J, np.stack([u, v], -1))
    assert np.allclose(adv_u, Ju[..., 0])
    assert np.allclose(adv_v, Ju[..., 1])


def test_self_advection_of_linear_field():
    X, Y, dx = grid()
    adv_u, adv_v = fluids.self_advection(X, -Y, dx)
    assert np.allclose(adv_u[IN], X[IN])
    assert np.allclose(adv_v[IN], Y[IN])


def test_checkerboard_has_zero_gradient():
    i, j = np.indices((10, 8))
    p = (-1.0) ** (i + j)
    px, py = fluids.gradient(p, 0.1)
    assert np.allclose(px[IN], 0.0)
    assert np.allclose(py[IN], 0.0)


def test_divergence_of_gradient_is_wide_laplacian():
    rng = np.random.default_rng(8)
    p = rng.standard_normal((14, 12))
    dx = 0.1
    div_grad = fluids.divergence(*fluids.gradient(p, dx), dx)
    wide = (
        p[4:, 2:-2] + p[:-4, 2:-2] + p[2:-2, 4:] + p[2:-2, :-4] - 4 * p[2:-2, 2:-2]
    ) / (2 * dx) ** 2
    assert np.allclose(div_grad[2:-2, 2:-2], wide)


def test_hydrostatic_fluid_stays_at_rest():
    X, Y, dx = grid()
    rho, g = 1.3, 9.8
    zero = np.zeros(X.shape)
    force = (zero, -g * np.ones(X.shape))
    du, dv = fluids.navier_stokes_rhs(
        zero, zero, -rho * g * Y, dx, rho=rho, force=force
    )
    assert np.allclose(du, 0.0)
    assert np.allclose(dv, 0.0)


def test_rhs_combines_the_terms():
    rng = np.random.default_rng(9)
    u, v, p, fx, fy = rng.standard_normal((5, 12, 10))
    dx, rho, nu = 0.2, 2.0, 0.3
    du, dv = fluids.navier_stokes_rhs(u, v, p, dx, rho=rho, nu=nu, force=(fx, fy))
    adv_u, adv_v = fluids.self_advection(u, v, dx)
    want_u = -adv_u - fluids.ddx(p, dx) / rho + nu * fluids.laplacian(u, dx) + fx
    want_v = -adv_v - fluids.ddy(p, dx) / rho + nu * fluids.laplacian(v, dx) + fy
    assert np.allclose(du[IN], want_u[IN])
    assert np.allclose(dv[IN], want_v[IN])
    assert np.all(du[0, :] == 0.0)
    assert np.all(dv[:, -1] == 0.0)


BOUNDARIES = ("dirichlet", "neumann", "periodic")


def test_ghost_ring_fill_modes():
    q = np.arange(20.0).reshape(5, 4)
    d = fluids.fill_ghost_ring(q, "dirichlet")
    n = fluids.fill_ghost_ring(q, "neumann")
    p = fluids.fill_ghost_ring(q, "periodic")
    assert np.all(d[IN] == q[IN]) and d[0, 1] == 0.0
    assert n[0, 1] == q[1, 1] and n[1, -1] == q[1, -2]
    assert p[0, 1] == q[-2, 1] and p[1, 0] == q[1, -2]
    assert p[0, 0] == q[-2, -2]


def test_poisson_matrix_matches_matrix_free():
    rng = np.random.default_rng(10)
    p = rng.standard_normal((9, 7))
    for boundary in BOUNDARIES:
        A = fluids.poisson_matrix(9, 7, 0.1, boundary)
        flat = (A @ p[IN].ravel()).reshape(7, 5)
        free = fluids.poisson_apply(p, 0.1, boundary)
        assert np.allclose(flat, free[IN])
        assert np.all(free[0, :] == 0.0)


def test_dirichlet_eigenvalues_match_formula():
    mx, my, dx = 6, 4, 0.2
    A = fluids.poisson_matrix(mx + 2, my + 2, dx).toarray()
    assert np.allclose(A, A.T)
    k = np.arange(1, mx + 1)[:, None]
    l = np.arange(1, my + 1)[None, :]
    lam = (
        4
        / dx**2
        * (
            np.sin(k * np.pi / (2 * (mx + 1))) ** 2
            + np.sin(l * np.pi / (2 * (my + 1))) ** 2
        )
    )
    want = np.sort(lam.ravel())
    assert np.allclose(np.linalg.eigvalsh(A), want)


def test_singular_boundaries_have_constant_null_space():
    for boundary in ("neumann", "periodic"):
        A = fluids.poisson_matrix(8, 7, 0.1, boundary)
        assert np.allclose(A @ np.ones(A.shape[0]), 0.0)
        eigs = np.linalg.eigvalsh(A.toarray())
        assert abs(eigs[0]) < 1e-9 and eigs[1] > 1e-3


def random_rhs(nx, ny, seed):
    b = np.zeros((nx, ny))
    b[IN] = np.random.default_rng(seed).standard_normal((nx - 2, ny - 2))
    return b


def test_cholesky_matches_direct_solve():
    from scipy.linalg import cho_factor, cho_solve

    b, dx = random_rhs(9, 8, 11), 0.1
    A = fluids.poisson_matrix(9, 8, dx).toarray()
    x = cho_solve(cho_factor(A), b[IN].ravel())
    p = fluids.solve_pressure(b, dx)
    assert np.allclose(p[IN].ravel(), x)
    assert np.all(p[0, :] == 0.0)


def test_cg_matches_direct_solve():
    b, dx = random_rhs(18, 14, 12), 0.05
    direct = fluids.solve_pressure(b, dx)
    cg = fluids.solve_pressure(b, dx, method="cg", tol=1e-12)
    assert np.allclose(cg, direct, atol=1e-10)


def test_periodic_solves_agree_up_to_a_constant():
    b, dx = random_rhs(14, 12, 13), 0.1
    direct = fluids.solve_pressure(b, dx, "periodic")
    cg = fluids.solve_pressure(b, dx, "periodic", method="cg", tol=1e-12)
    diff = (cg - direct)[IN]
    assert np.allclose(diff, diff.mean(), atol=1e-9)
    r = b[IN] - b[IN].mean()
    Ap = fluids.poisson_apply(direct, dx, "periodic")[IN]
    assert np.allclose(Ap, r)


def test_gauss_seidel_reaches_direct_solve():
    for boundary in ("dirichlet", "periodic"):
        b, dx = random_rhs(8, 7, 14), 0.1
        b[IN] -= b[IN].mean()
        p, history = fluids.gauss_seidel(b, np.zeros(b.shape), dx, 400, boundary)
        direct = fluids.solve_pressure(b, dx, boundary)
        diff = (p - direct)[IN]
        assert np.allclose(diff, diff.mean(), atol=1e-8)
        assert history[-1] < 1e-8 * history[0]


def iterations_to(history, factor):
    rel = np.asarray(history) / history[0]
    assert rel.min() < factor
    return int(np.argmax(rel < factor))


def test_cg_scales_like_n_and_gauss_seidel_like_n2():
    cg, gs = [], []
    for n in (8, 16):
        b, dx = random_rhs(n + 2, n + 2, 15), 1.0 / n

        def apply_a(q):
            return fluids.poisson_apply(q, dx)

        zero = np.zeros(b.shape)
        _, h_cg = fluids.conjugate_gradient(apply_a, b, zero, 1e-7)
        _, h_gs = fluids.gauss_seidel(b, zero, dx, 600)
        cg.append(iterations_to(h_cg, 1e-6))
        gs.append(iterations_to(h_gs, 1e-6))
    assert 1.5 < cg[1] / cg[0] < 2.5
    assert 3.0 < gs[1] / gs[0] < 4.5
    assert gs[1] > 4 * cg[1]


def periodic_split(n):
    dx = 1.0 / n
    X, Y = fluids.cell_centers(n + 2, n + 2, dx)
    s, c, t = np.sin, np.cos, 2 * np.pi
    w = (s(t * X) * c(t * Y), -c(t * X) * s(t * Y))
    phi = c(t * X) * c(2 * t * Y)
    grad = (-t * s(t * X) * c(2 * t * Y), -2 * t * c(t * X) * s(2 * t * Y))
    return dx, w, phi, grad


def test_projection_recovers_divergence_free_part():
    dt, rho = 0.1, 1.3
    errors, p_errors, divs = [], [], []
    for n in (16, 32, 64):
        dx, w, phi, grad = periodic_split(n)
        us, vs = w[0] + grad[0], w[1] + grad[1]
        u, v, p = fluids.project(us, vs, dx, dt, rho, "periodic")
        errors.append(max(np.abs(u - w[0])[IN].max(), np.abs(v - w[1])[IN].max()))
        dp = (p - rho / dt * phi)[IN]
        p_errors.append(np.abs(dp - dp.mean()).max())
        u = fluids.fill_ghost_ring(u, "periodic")
        v = fluids.fill_ghost_ring(v, "periodic")
        divs.append(np.abs(fluids.divergence(u, v, dx))[IN].max())
    assert np.all(order_of(errors) > 1.8)
    assert np.all(order_of(p_errors) > 1.8)
    assert np.all(order_of(divs) > 1.6)


def test_checkerboard_velocity_survives_projection():
    i, j = np.indices((12, 12))
    u = (-1.0) ** (i + j)
    v = 0.5 * u
    un, vn, p = fluids.project(u, v, 0.1, 0.1, 1.0, "periodic")
    assert np.allclose(un, u) and np.allclose(vn, v)
    assert np.allclose(p, 0.0)


def test_intermediate_velocity_keeps_old_velocity():
    u = np.full((10, 8), 2.0)
    v = np.full((10, 8), -1.0)
    us, vs = fluids.intermediate_velocity(u, v, 0.1, 0.05, nu=0.3)
    assert np.allclose(us, u) and np.allclose(vs, v)


def test_cg_projection_matches_direct_projection():
    rng = np.random.default_rng(17)
    u, v = rng.standard_normal((2, 16, 12))
    direct = fluids.project(u, v, 0.1, 0.05)
    cg = fluids.project(u, v, 0.1, 0.05, method="cg", tol=1e-12)
    for a, b in zip(direct, cg):
        assert np.allclose(a, b, atol=1e-8)


def test_stam_scaling_gives_the_same_velocity():
    rng = np.random.default_rng(18)
    n, dt, rho = 10, 0.1, 1.7
    h = 1.0 / n
    u, v = rng.standard_normal((2, n + 2, n + 2))
    un, vn, p = fluids.project(u, v, h, dt, rho)
    d = -0.5 * (u[2:, 1:-1] - u[:-2, 1:-1] + v[1:-1, 2:] - v[1:-1, :-2]) / n
    A = fluids.poisson_matrix(n + 2, n + 2, 1.0)
    pt = np.zeros((n + 2, n + 2))
    x = fluids.spla.spsolve(A.tocsc(), d.ravel())
    pt[IN] = x.reshape(n, n)
    assert np.allclose(pt, dt / rho * p)
    uc, vc = u.copy(), v.copy()
    uc[IN] -= 0.5 * n * (pt[2:, 1:-1] - pt[:-2, 1:-1])
    vc[IN] -= 0.5 * n * (pt[1:-1, 2:] - pt[1:-1, :-2])
    assert np.allclose(uc, un) and np.allclose(vc, vn)


def test_upwind_term_exact_on_linear_fields():
    X, Y, dx = grid()
    rng = np.random.default_rng(19)
    u, v = rng.standard_normal((2,) + X.shape)
    term = fluids.upwind_advection_term(u, v, 2 * X - 3 * Y, dx)
    assert np.allclose(term[IN], (2 * u - 3 * v)[IN])
    assert np.all(term[0, :] == 0.0)


def test_upwind_and_central_rates_on_one_cell():
    d = np.zeros((6, 3))
    d[2, 1] = 1.0
    u, v, dx = np.ones(d.shape), np.zeros(d.shape), 0.5
    central = -fluids.advection_term(u, v, d, dx)[1:5, 1]
    upwind = -fluids.upwind_advection_term(u, v, d, dx)[1:5, 1]
    left = -fluids.upwind_advection_term(-u, v, d, dx)[1:5, 1]
    assert np.allclose(central * dx, [-0.5, 0.0, 0.5, 0.0])
    assert np.allclose(upwind * dx, [0.0, -1.0, 1.0, 0.0])
    assert np.allclose(left * dx, [1.0, -1.0, 0.0, 0.0])


def test_courant_number_one_shifts_one_cell():
    rng = np.random.default_rng(20)
    q = fluids.fill_ghost_ring(rng.random((12, 9)), "periodic")
    one, zero, dx = np.ones(q.shape), np.zeros(q.shape), 0.1
    right = fluids.step_density(q, one, zero, dx, dx, boundary="periodic")
    down = fluids.step_density(q, zero, -one, dx, dx, boundary="periodic")
    assert np.allclose(right[IN], np.roll(q[IN], 1, axis=0))
    assert np.allclose(down[IN], np.roll(q[IN], -1, axis=1))


def test_amplification_factors_match_von_neumann():
    n, dx = 16, 0.1
    i = np.arange(n + 2)[:, None] * np.ones((1, 5))
    q = fluids.fill_ghost_ring(np.cos(np.pi * (i - 1) / 2), "periodic")
    one, zero = np.ones(q.shape), np.zeros(q.shape)
    schemes = (fluids.advect_central, fluids.advect_upwind)
    for C in (0.3, 0.8, 1.3):
        growth = []
        for advect in schemes:
            out = fluids.step_density(
                q, one, zero, dx, C * dx, boundary="periodic", advect=advect
            )
            growth.append(np.sum(out[IN] ** 2) / np.sum(q[IN] ** 2))
        assert np.isclose(growth[0], 1 + C**2)
        assert np.isclose(growth[1], 1 - 2 * C * (1 - C))


def test_central_advection_blows_up_and_upwind_does_not():
    n = 16
    dx = 1.0 / n
    X, _ = fluids.cell_centers(n + 2, n + 2, dx)
    q0 = fluids.fill_ghost_ring(np.sin(2 * np.pi * X), "periodic")
    one, zero = np.ones(q0.shape), np.zeros(q0.shape)
    peaks = {}
    for advect in (fluids.advect_central, fluids.advect_upwind):
        q = q0
        for _ in range(400):
            q = fluids.step_density(
                q, one, zero, dx, 0.5 * dx, boundary="periodic", advect=advect
            )
        peaks[advect] = np.abs(q[IN]).max()
    assert peaks[fluids.advect_central] > 100.0
    assert peaks[fluids.advect_upwind] <= 1.0


def test_courant_sum_above_one_blows_up():
    n = 24
    dx = 1.0 / n
    rng = np.random.default_rng(21)
    q0 = fluids.fill_ghost_ring(rng.random((n + 2, n + 2)), "periodic")
    one = np.ones(q0.shape)
    dt = fluids.cfl_time_step(one, one, dx)
    assert np.isclose(dt, 0.5 * dx)
    for C, stable in ((0.5, True), (0.6, False)):
        q = q0
        for _ in range(200):
            q = fluids.step_density(q, one, one, dx, C * dx, boundary="periodic")
        if stable:
            assert q[IN].min() >= q0[IN].min()
            assert q[IN].max() <= q0[IN].max()
        else:
            assert np.abs(q[IN]).max() > 1e3


def test_explicit_diffusion_limit_is_sharp():
    n, dx, kappa = 16, 0.1, 0.3
    i, j = np.indices((n + 2, n + 2))
    q = fluids.fill_ghost_ring((-1.0) ** (i + j), "periodic")
    zero = np.zeros(q.shape)
    limit = fluids.cfl_time_step(zero, zero, dx, nu=kappa)
    assert np.isclose(limit, dx**2 / (4 * kappa))
    for f in (0.99, 1.01):
        out = fluids.step_density(
            q, zero, zero, dx, f * limit, kappa=kappa, boundary="periodic"
        )
        assert np.allclose(out[IN], (1 - 2 * f) * q[IN])


def test_cfl_time_step_formula():
    zero = np.zeros((8, 7))
    assert fluids.cfl_time_step(zero, zero, 0.1) == np.inf
    u, v = zero.copy(), zero.copy()
    u[3, 2], v[3, 2], v[5, 5] = -2.0, 1.0, 2.5
    u[0, 0] = 100.0
    dt = fluids.cfl_time_step(u, v, 0.1, nu=0.01, courant=0.5)
    assert np.isclose(dt, 0.5 / (3.0 / 0.1 + 0.04 / 0.01))


def test_density_step_adds_only_the_source():
    n, dx, dt = 20, 0.05, 0.01
    rng = np.random.default_rng(22)
    d = fluids.fill_ghost_ring(rng.random((n + 2, n + 2)), "periodic")
    u, v = np.full(d.shape, 1.5), np.full(d.shape, -0.7)
    S = np.zeros(d.shape)
    S[5:8, 9:11] = 4.0
    out = fluids.step_density(
        d, u, v, dx, dt, source=S, kappa=0.02, boundary="periodic"
    )
    want = d[IN].sum() + dt * S[IN].sum()
    assert np.isclose(out[IN].sum(), want)
    assert out[IN].min() >= 0.0
    walled = fluids.step_density(d, u, v, dx, dt, source=S)
    assert np.allclose(walled[0, 1:-1], walled[1, 1:-1])


def test_upwind_is_first_order():
    errors = []
    for n in (32, 64, 128):
        dx = 1.0 / n
        dt = 0.5 * dx
        X, _ = fluids.cell_centers(n + 2, 3, dx)
        q = fluids.fill_ghost_ring(np.sin(2 * np.pi * X), "periodic")
        one, zero = np.ones(q.shape), np.zeros(q.shape)
        steps = round(0.25 / dt)
        for _ in range(steps):
            q = fluids.step_density(q, one, zero, dx, dt, boundary="periodic")
        exact = np.sin(2 * np.pi * (X - steps * dt))
        errors.append(np.abs(q - exact)[IN].max())
    assert np.all(np.abs(order_of(errors) - 1.0) < 0.15)


def test_bilinear_sampling_is_exact_on_bilinear_fields():
    i, j = np.indices((9, 7)).astype(float)
    q = 2.0 + 3.0 * i - j + 0.5 * i * j
    rng = np.random.default_rng(30)
    a, b = rng.uniform(0.5, 7.5, 50), rng.uniform(0.5, 5.5, 50)
    got = fluids.sample_grid(q, a, b)
    assert np.allclose(got, 2.0 + 3.0 * a - b + 0.5 * a * b)
    clamped = fluids.sample_grid(q, np.array([-4.0]), np.array([20.0]))
    assert np.allclose(clamped, fluids.sample_grid(q, np.array([0.5]), np.array([5.5])))
    near = fluids.sample_grid(q, a, b, sample="nearest")
    assert np.allclose(near, q[np.rint(a).astype(int), np.rint(b).astype(int)])
    wall = fluids.sample_grid(q, np.array([20.0]), np.array([-3.0]), sample="nearest")
    assert np.allclose(wall, q[7, 1])


def test_periodic_index_wraps_both_sides():
    a = np.array([0.7, -0.3, 127.2, 1.0, 126.5, -252.5])
    want = [126.7, 125.7, 1.2, 1.0, 126.5, 125.5]
    assert np.allclose(fluids.periodic_index(a, 126), want)


def test_semi_lagrangian_is_upwind_for_courant_below_one():
    rng = np.random.default_rng(31)
    q = fluids.fill_ghost_ring(rng.random((12, 9)), "periodic")
    one, zero, dx = np.ones(q.shape), np.zeros(q.shape), 0.1
    for u in (one, -one):
        sl = fluids.advect_semi_lagrangian(q, 0.7 * u, zero, dx, dx, wrap=True)
        up = fluids.advect_upwind(q, 0.7 * u, zero, dx, dx)
        assert np.allclose(sl[IN], up[IN])


def test_whole_courant_number_is_an_exact_shift():
    rng = np.random.default_rng(32)
    q = fluids.fill_ghost_ring(rng.random((14, 9)), "periodic")
    one, zero, dx = np.ones(q.shape), np.zeros(q.shape), 0.1
    left = fluids.advect_semi_lagrangian(q, -one, zero, dx, 10 * dx, wrap=True)
    up = fluids.advect_semi_lagrangian(q, zero, one, dx, 3 * dx, wrap=True)
    assert np.allclose(left[IN], np.roll(q[IN], -10, axis=0))
    assert np.allclose(up[IN], np.roll(q[IN], 3, axis=1))


def test_semi_lagrangian_damping_depends_on_the_fraction():
    n, dx = 16, 0.1
    i = np.arange(n + 2)[:, None] * np.ones((1, 5))
    q = fluids.fill_ghost_ring(np.cos(np.pi * (i - 1) / 2), "periodic")
    one, zero = np.ones(q.shape), np.zeros(q.shape)
    for C in (0.3, 2.3, 5.75, 7.0, 12.6):
        out = fluids.advect_semi_lagrangian(q, one, zero, dx, C * dx, wrap=True)
        alpha = C % 1.0
        growth = np.sum(out[IN] ** 2) / np.sum(q[IN] ** 2)
        assert np.isclose(growth, 1 - 2 * alpha * (1 - alpha))


def test_nearest_cell_freezes_a_slow_flow():
    rng = np.random.default_rng(34)
    q = fluids.fill_ghost_ring(rng.random((12, 9)), "periodic")
    one, zero, dx = np.ones(q.shape), np.zeros(q.shape), 0.1
    slow = fluids.advect_semi_lagrangian(
        q, 0.4 * one, zero, dx, dx, wrap=True, sample="nearest"
    )
    fast = fluids.advect_semi_lagrangian(
        q, 0.6 * one, zero, dx, dx, wrap=True, sample="nearest"
    )
    assert np.array_equal(slow, q)
    assert np.allclose(fast[IN], np.roll(q[IN], 1, axis=0))


def test_semi_lagrangian_keeps_the_range_for_any_dt():
    n = 24
    rng = np.random.default_rng(33)
    q0 = rng.random((n + 2, n + 2))
    u, v = 20.0 * rng.standard_normal((2,) + q0.shape)
    for wrap in (False, True):
        q = q0
        for _ in range(20):
            q = fluids.advect_semi_lagrangian(q, u, v, 1.0 / n, 1.0 / n, wrap=wrap)
        assert q[IN].min() >= q0.min()
        assert q[IN].max() <= q0.max()
    one = np.ones(q0.shape)
    q = fluids.advect_semi_lagrangian(
        q0, 2.3 * one, -0.4 * one, 1.0 / n, 1.0 / n, wrap=True
    )
    assert np.isclose(q[IN].sum(), q0[IN].sum())


def test_trace_radius_in_a_rotation():
    n, w, dt = 40, 2 * np.pi, 0.04
    dx = 1.0 / n
    X, Y = fluids.cell_centers(n + 2, n + 2, dx)
    u, v = -w * (Y - 0.5), w * (X - 0.5)
    r0 = np.hypot(X - 0.5, Y - 0.5)[IN] / dx
    near = r0 < n / 4
    c = 0.5 / dx + 0.5
    h = w * dt
    for trace, factor in (("euler", 1 + h**2), ("rk2", 1 + h**4 / 4)):
        a, b = fluids.foot_points(u, v, dx, dt, trace=trace)
        r1 = np.hypot(a - c, b - c)
        assert np.allclose(r1[near] ** 2, factor * r0[near] ** 2)


def test_self_advection_uses_the_old_velocity():
    rng = np.random.default_rng(36)
    u, v = rng.standard_normal((2, 12, 10))
    dx, dt = 0.1, 0.25
    un, vn = fluids.self_advect_semi_lagrangian(u, v, dx, dt)
    assert np.allclose(un, fluids.advect_semi_lagrangian(u, u, v, dx, dt))
    assert np.allclose(vn, fluids.advect_semi_lagrangian(v, u, v, dx, dt))


def test_shear_flow_is_kept_exactly():
    n = 16
    dx = 1.0 / n
    _, Y = fluids.cell_centers(n + 2, n + 2, dx)
    u = fluids.fill_ghost_ring(np.sin(2 * np.pi * Y), "periodic")
    v = np.zeros(u.shape)
    dt = 7.3 * dx
    un, vn = fluids.self_advect_semi_lagrangian(u, v, dx, dt, wrap=True)
    assert np.allclose(un, u) and np.allclose(vn, v)


def test_density_step_with_semi_lagrangian_advection():
    from functools import partial

    n = 20
    dx = 1.0 / n
    rng = np.random.default_rng(37)
    d0 = fluids.fill_ghost_ring(rng.random((n + 2, n + 2)), "periodic")
    u, v = np.full(d0.shape, 3.0), np.full(d0.shape, -1.2)
    dt = 8.0 * fluids.cfl_time_step(u, v, dx)
    advect = partial(fluids.advect_semi_lagrangian, wrap=True)
    d = fluids.step_density(d0, u, v, dx, dt, boundary="periodic", advect=advect)
    assert d[IN].min() >= d0[IN].min()
    assert d[IN].max() <= d0[IN].max()


def test_semi_lagrangian_keeps_the_input_ghosts():
    rng = np.random.default_rng(35)
    q = rng.random((10, 8))
    u, v = 3.0 * rng.standard_normal((2, 10, 8))
    got = fluids.advect_semi_lagrangian(q, u, v, 1.0 / 8, 0.3)
    ring = np.ones(q.shape, dtype=bool)
    ring[IN] = False
    assert np.array_equal(got[ring], q[ring])


def test_stable_fluids_step_keeps_a_uniform_flow():
    u, v = np.full((14, 12), 0.8), np.full((14, 12), -2.5)
    un, vn, p = fluids.stable_fluids_step(u, v, 0.1, 3.0)
    assert np.allclose(un, 0.8) and np.allclose(vn, -2.5)
    assert np.allclose(p, 0.0)


def taylor_green(n):
    dx = 1.0 / n
    X, Y = fluids.cell_centers(n + 2, n + 2, dx)
    u = np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    v = -np.cos(2 * np.pi * X) * np.sin(2 * np.pi * Y)
    return (
        fluids.fill_ghost_ring(u, "periodic"),
        fluids.fill_ghost_ring(v, "periodic"),
        dx,
    )


def test_stable_but_not_accurate_for_large_steps():
    u0, v0, dx = taylor_green(32)
    energy0 = np.sum(u0[IN] ** 2 + v0[IN] ** 2)
    kept = {}
    for C in (1, 10):
        u, v = u0, v0
        for _ in range(20 // C):
            u, v, _ = fluids.stable_fluids_step(u, v, dx, C * dx)
        kept[C] = np.sum(u[IN] ** 2 + v[IN] ** 2) / energy0
    assert 0.5 < kept[1] <= 1.0
    assert kept[10] < 0.5 * kept[1]
    u, v = u0, v0
    with np.errstate(all="ignore"):
        for _ in range(6):
            u, v, _ = fluids.chorin_step(u, v, dx, 10 * dx, boundary="periodic")
            u = fluids.fill_ghost_ring(u, "periodic")
            v = fluids.fill_ghost_ring(v, "periodic")
    assert not np.abs(u[IN]).max() < 1e3


def test_two_cell_copy_zeroes_the_border_difference():
    q = np.random.default_rng(40).random((9, 8))
    two = fluids.fill_ghost_ring_two_cell(q)
    one = fluids.fill_ghost_ring(q, "neumann")
    assert two[0, 3] == q[2, 3] and two[-1, 3] == q[-3, 3]
    assert two[4, 0] == q[4, 2] and two[4, -1] == q[4, -3]
    assert np.allclose(fluids.ddx(two, 0.1)[[1, -2], 1:-1], 0.0)
    assert np.allclose(fluids.ddy(two, 0.1)[1:-1, [1, -2]], 0.0)
    assert np.allclose(one[[0, -1], 1:-1], one[[1, -2], 1:-1])
    assert np.allclose(one[1:-1, [0, -1]], one[1:-1, [1, -2]])


def operator_matrix(apply, nx, ny):
    m = (nx - 2) * (ny - 2)
    A = np.zeros((m, m))
    for k in range(m):
        e = np.zeros(m)
        e[k] = 1.0
        q = np.pad(e.reshape(nx - 2, ny - 2), 1)
        A[:, k] = apply(q)[IN].ravel()
    return A


def test_two_cell_copy_breaks_the_symmetry():
    dx = 0.1

    def two(p):
        q = fluids.fill_ghost_ring_two_cell(p)
        return -fluids.laplacian(q, dx)

    one = operator_matrix(lambda p: fluids.poisson_apply(p, dx, "neumann"), 7, 6)
    A = fluids.poisson_matrix(7, 6, dx, "neumann").toarray()
    assert np.allclose(one, A) and np.allclose(one, one.T)
    B = operator_matrix(two, 7, 6)
    assert np.isclose(B[0, 4], -2 / dx**2)
    assert np.isclose(B[4, 0], -1 / dx**2)
    w = np.ones((5, 4))
    w[[0, -1]] *= 0.5
    w[:, [0, -1]] *= 0.5
    scaled = w.reshape(-1, 1) * B
    assert np.allclose(scaled, scaled.T)


def test_wall_ghosts_follow_the_signs():
    u, v = np.random.default_rng(41).standard_normal((2, 8, 7))
    us, vs = fluids.fill_velocity_ghosts(u, v, "slip")
    assert np.allclose(us[0, 1:-1], -u[1, 1:-1])
    assert np.allclose(us[1:-1, 0], u[1:-1, 1])
    assert np.allclose(vs[1:-1, -1], -v[1:-1, -2])
    assert np.allclose(vs[-1, 1:-1], v[-2, 1:-1])
    assert us[0, 0] == 0.0 and vs[-1, -1] == 0.0
    uo, vo = fluids.fill_velocity_ghosts(u, v, "outflow")
    assert np.allclose(uo, fluids.fill_ghost_ring(u, "neumann"))
    assert np.allclose(vo, fluids.fill_ghost_ring(v, "neumann"))


def test_walls_have_zero_face_velocity():
    u, v = np.random.default_rng(42).standard_normal((2, 9, 8))
    for wall in ("slip", "no-slip"):
        us, vs = fluids.fill_velocity_ghosts(u, v, wall)
        assert np.allclose(fluids.wall_velocity(us, vs), 0.0)
    un, vn = fluids.fill_velocity_ghosts(u, v, "no-slip")
    assert np.allclose(un[1:-1, 0] + un[1:-1, 1], 0.0)
    assert np.allclose(vn[0, 1:-1] + vn[1, 1:-1], 0.0)


def test_divergence_sums_to_the_wall_flux():
    u, v = np.random.default_rng(43).standard_normal((2, 9, 8))
    dx = 0.1
    total = dx**2 * fluids.divergence(u, v, dx)[IN].sum()
    flux = dx * fluids.wall_velocity(u, v).sum()
    assert np.isclose(total, flux)
    for wall, closed in (("slip", True), ("outflow", False)):
        us, vs = fluids.fill_velocity_ghosts(u, v, wall)
        div = fluids.divergence(us, vs, dx)[IN]
        small = abs(div.sum()) < 1e-12 * np.abs(div).sum()
        assert small == closed


def test_clip_stays_on_the_ray_and_clamp_does_not():
    shape = (8, 6)
    i, j = np.indices(shape)
    i, j = i[IN], j[IN]
    a, b = i + 5.0, j + 2.0
    ca, cb = fluids.clip_foot_points(a, b, shape)
    assert np.isclose(ca[2, 1], 6.5) and np.isclose(cb[2, 1], 3.4)
    assert np.allclose((ca - i) * (b - j), (cb - j) * (a - i))
    eps = 1e-12
    assert np.all((ca > 0.5 - eps) & (ca < 6.5 + eps))
    assert np.all((cb > 0.5 - eps) & (cb < 4.5 + eps))
    q = np.indices(shape)[1].astype(float)
    u, v = np.full(shape, -5.0), np.full(shape, -2.0)
    clip = fluids.advect_clipped(q, u, v, 1.0, 1.0)
    clamp = fluids.advect_semi_lagrangian(q, u, v, 1.0, 1.0)
    assert np.isclose(clip[IN][2, 1], 3.4)
    assert np.isclose(clamp[IN][2, 1], 4.0)


def test_box_step_keeps_the_walls_closed():
    n, dt = 16, 0.05
    dx = 1.0 / n
    X, Y = fluids.cell_centers(n + 2, n + 2, dx)
    blob = np.exp(-((X - 0.3) ** 2 + (Y - 0.5) ** 2) / 0.01)
    force = (20.0 * blob, np.zeros(blob.shape))
    for wall in ("slip", "no-slip", "outflow"):
        u, v = np.zeros((2,) + blob.shape)
        for _ in range(10):
            u, v, _ = fluids.box_fluids_step(u, v, dx, dt, force=force, wall=wall)
        through = np.abs(fluids.wall_velocity(u, v)).max()
        div = fluids.divergence(u, v, dx)[IN]
        if wall == "outflow":
            assert through > 0.2 * np.abs(u).max()
        else:
            assert through == 0.0
            assert abs(div.sum()) < 1e-9 * np.abs(div).sum()


def test_vorticity_of_rotation_and_of_a_gradient():
    X, Y, dx = grid()
    omega = fluids.vorticity(-3.0 * Y, 3.0 * X, dx)
    assert np.allclose(omega[IN], 6.0)
    p = np.random.default_rng(60).standard_normal(X.shape)
    curl = fluids.vorticity(*fluids.gradient(p, dx), dx)
    assert np.abs(curl[2:-2, 2:-2]).max() < 1e-9


def lamb_oseen(n, gamma=1.0, sigma=0.1):
    dx = 1.0 / n
    X, Y = fluids.cell_centers(n + 2, n + 2, dx)
    rx, ry = X - 0.5, Y - 0.5
    r2 = rx**2 + ry**2
    k = -gamma / (2 * np.pi) * np.expm1(-r2 / sigma**2) / r2
    return -k * ry, k * rx, rx, ry, dx


def test_lamb_oseen_has_gaussian_vorticity():
    errors = []
    for n in (32, 64, 128):
        u, v, rx, ry, dx = lamb_oseen(n)
        peak = 1.0 / (np.pi * 0.1**2)
        exact = peak * np.exp(-(rx**2 + ry**2) / 0.1**2)
        omega = fluids.vorticity(u, v, dx)
        errors.append(np.abs(omega - exact)[IN].max() / peak)
    assert np.all(np.abs(order_of(errors) - 2.0) < 0.15)


def test_normals_point_in_and_force_follows_the_flow():
    for gamma in (1.0, -1.0):
        u, v, rx, ry, dx = lamb_oseen(32, gamma)
        omega = fluids.vorticity(u, v, dx)
        n_x, n_y = fluids.confinement_normals(omega, dx)
        fx, fy = fluids.vorticity_confinement(u, v, dx, 2.0)
        r = np.hypot(rx, ry)
        core = (r > 1.5 * dx) & (r < 0.2)
        inward = -(n_x * rx + n_y * ry)[core] / r[core]
        assert inward.min() > 0.99
        sizes = np.hypot(fx, fy) * np.hypot(u, v)
        along = (fx * u + fy * v)[core] / sizes[core]
        assert along.min() > 0.99


def test_floor_hides_round_off_in_a_flat_core():
    n, eps = 30, 2.0
    dx = 1.0 / n
    X, Y = fluids.cell_centers(n + 2, n + 2, dx)
    u, v = -(Y - 0.37), X - 0.37
    full = eps * dx * 2.0
    fx, _ = fluids.vorticity_confinement(u, v, dx, eps)
    raw, _ = fluids.vorticity_confinement(u, v, dx, eps, 0.0)
    assert np.abs(fx[2:-2, 2:-2]).max() < 1e-6 * full
    assert np.abs(raw[2:-2, 2:-2]).max() > 0.5 * full


def test_confinement_force_is_first_order_in_dx():
    tops = []
    for n in (32, 64, 128):
        u, v, _, _, dx = lamb_oseen(n)
        fx, fy = fluids.vorticity_confinement(u, v, dx, 2.0)
        tops.append(np.hypot(fx, fy)[IN].max())
    assert np.all(np.abs(order_of(tops) - 1.0) < 0.15)


def test_force_obeys_the_step_bound():
    u, v = np.random.default_rng(61).standard_normal((2, 20, 17))
    eps, dt = 3.0, 0.1
    fx, fy = fluids.vorticity_confinement(u, v, 0.05, eps)
    top = max(np.abs(u).max(), np.abs(v).max())
    change = dt * max(np.abs(fx).max(), np.abs(fy).max())
    assert change <= 2 * eps * dt * top


def test_confinement_keeps_a_small_vortex():
    peaks = []
    for eps in (0.0, 10.0):
        u, v, _, _, dx = lamb_oseen(32, sigma=2.5 / 32)
        u, v = fluids.fill_velocity_ghosts(u, v)
        start = fluids.vorticity(u, v, dx)[IN].max()
        d = np.zeros(u.shape)
        for _ in range(20):
            u, v, d = fluids.smoke_step(u, v, d, dx, 0.02, eps=eps)
        peaks.append(fluids.vorticity(u, v, dx)[IN].max() / start)
    assert peaks[0] < 0.5 and peaks[1] > 0.85


def test_buoyancy_lifts_hot_smoke_and_sinks_heavy_smoke():
    n, dt = 24, 0.05
    dx = 1.0 / n
    X, Y = fluids.cell_centers(n + 2, n + 2, dx)
    d0 = np.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2) / 0.01)
    for alpha, beta, sign in ((0.0, 2.0, 1.0), (2.0, 0.0, -1.0)):
        u, v, d = np.zeros(X.shape), np.zeros(X.shape), d0
        for _ in range(10):
            u, v, d = fluids.smoke_step(u, v, d, dx, dt, alpha=alpha, beta=beta)
        height = (d * Y)[IN].sum() / d[IN].sum()
        assert sign * (height - 0.5) > 0.01


def test_per_step_buoyancy_is_a_force_over_dt():
    rng = np.random.default_rng(63)
    u, v = 0.1 * rng.standard_normal((2, 12, 12))
    d = rng.random((12, 12))
    dx, dt = 0.1, 0.1
    beta = 0.001 / dt
    su, sv, _ = fluids.smoke_step(u, v, d, dx, dt, beta=beta)
    cu, cv, _ = fluids.box_fluids_step(u, v + 0.001 * d, dx, dt)
    assert np.allclose(su, cu) and np.allclose(sv, cv)


def test_wavelet_filters_keep_constants_and_drop_the_top():
    for periodic in (False, True):
        down = fluids.wavelet_downsample(np.ones(20), 0, periodic)
        assert np.allclose(down, 0.999999, atol=1e-12)
        top = (-1.0) ** np.arange(40)
        top_down = fluids.wavelet_downsample(top, 0, periodic)
        assert np.abs(top_down[8:-8]).max() < 2e-6
        up = fluids.wavelet_upsample(np.ones(10), 0, 19, periodic)
        assert np.allclose(up, 1.0)


def test_noise_tile_is_band_limited():
    n = 64
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(n) * n, np.fft.fftfreq(n) * n))
    low = k < n / 8
    for seed in (0, 1):
        tile = fluids.wavelet_noise_tile(n, seed)
        power = np.abs(np.fft.fft2(tile)) ** 2
        assert power[low].sum() < 1e-4 * power.sum()
        assert abs(tile.mean()) < 1e-6


def test_band_zero_sits_in_the_top_coarse_octave():
    n, q = 64, 4
    tile = fluids.wavelet_noise_tile(n, 5)
    p = np.arange(n * q) / q
    w_x, w_y = fluids.curl_noise(tile, *np.meshgrid(p, p))
    power = sum(np.abs(np.fft.fft2(w)) ** 2 for w in (w_x, w_y))
    f = np.fft.fftfreq(n * q, 1.0 / q)
    k = np.hypot(*np.meshgrid(f, f))
    top = power[(k >= 0.25) & (k < 0.5)].sum()
    assert top > 0.6 * power.sum()
    assert power[k >= 0.5].sum() < 0.35 * power.sum()


def test_noise_derivatives_match_finite_differences():
    tile = fluids.wavelet_noise_tile(32, 2)
    px, py = np.random.default_rng(70).uniform(0, 32, (2, 200))
    h = 1e-6
    _, d_x, d_y = fluids.noise_derivatives(tile, px, py)

    def value(a, b):
        return fluids.noise_derivatives(tile, a, b)[0]

    fd_x = (value(px + h, py) - value(px - h, py)) / (2 * h)
    fd_y = (value(px, py + h) - value(px, py - h)) / (2 * h)
    for exact, fd in ((d_x, fd_x), (d_y, fd_y)):
        error = np.abs(exact - fd).max()
        assert error < 1e-5 * np.abs(exact).max()


def test_curl_noise_needs_the_texture_jacobian():
    tile = fluids.wavelet_noise_tile(64, 3)
    shear = np.array([[1.0, 1.2], [0.0, 1.0]])
    x, y = np.random.default_rng(71).uniform(0, 20, (2, 300))
    jac = np.broadcast_to(shear, x.shape + (2, 2))
    forms = {
        "J": lambda p, q: fluids.curl_noise(tile, p, q, jac),
        "no J": lambda p, q: fluids.curl_noise(tile, p, q),
    }
    h, ratio = 1e-4, {}
    for name, w in forms.items():

        def at(a, b):
            return w(a + 1.2 * b, b)

        div = (
            at(x + h, y)[0] - at(x - h, y)[0] + at(x, y + h)[1] - at(x, y - h)[1]
        ) / (2 * h)
        size = np.hypot(*at(x, y)).mean()
        ratio[name] = np.abs(div).mean() / size
    assert ratio["J"] < 1e-6
    assert ratio["no J"] > 0.5


def test_energy_high_band_finds_small_scales():
    n = 32
    X, Y = fluids.cell_centers(n + 2, n + 2, 1.0 / n)
    flat = fluids.energy_high_band(np.full(X.shape, 3.0))
    assert np.abs(flat).max() < 1e-5
    u, v = np.sin(2 * np.pi * Y), np.cos(2 * np.pi * X)
    smooth = fluids.energy_high_band(fluids.kinetic_energy(u, v))
    assert np.abs(smooth[4:-4, 4:-4]).max() < 0.01
    rng = np.random.default_rng(72)
    u, v = rng.standard_normal((2,) + X.shape)
    e = fluids.kinetic_energy(u, v)
    rough = fluids.energy_high_band(e)
    spread = np.abs(e[IN] - e[IN].mean()).mean()
    assert np.abs(rough[IN]).mean() > 0.5 * spread
    assert np.all(rough[0] == 0.0) and np.all(rough[:, -1] == 0.0)


def test_shear_stretches_the_texture_coordinates():
    n, dt = 32, 0.05
    dx = 1.0 / n
    X, Y = fluids.cell_centers(n + 2, n + 2, dx)
    u, v = Y - 0.5, np.zeros(X.shape)
    s, t = X, Y
    for _ in range(30):
        s, t = fluids.advect_texture_coordinates(s, t, u, v, dx, dt)
    core = (np.abs(Y - 0.5) < 0.1) & (np.abs(X - 0.5) < 0.25)
    assert np.allclose(s[core], (X - 1.5 * (Y - 0.5))[core])
    jac = fluids.velocity_gradient(s, t, dx)[core]
    assert np.allclose(jac[:, 0, 1], -1.5)
    big, _ = fluids.texture_stretch(jac)
    eig, _ = fluids.texture_stretch(jac, "eigenvalues")
    assert np.allclose(big, 2.0) and np.allclose(eig, 1.0)


def test_stretch_measures_on_rotation_and_scaling():
    turn = np.array([[np.cos(0.7), -np.sin(0.7)], [np.sin(0.7), np.cos(0.7)]])
    scale = np.diag([2.0, 0.5])
    for measure in ("singular", "eigenvalues"):
        stretch = fluids.texture_stretch(turn, measure)
        assert np.allclose(stretch, 1.0)
        big, small = fluids.texture_stretch(scale, measure)
        assert np.isclose(big, 2.0) and np.isclose(small, 0.5)
    spin = np.array([[1.0, -2.0], [1.5, 0.5]])
    det = np.linalg.det(spin)
    eig = fluids.texture_stretch(spin, "eigenvalues")
    assert np.allclose(eig, np.sqrt(det))
    big, small = fluids.texture_stretch(spin)
    assert np.isclose(big * small, det)
    assert np.allclose([big, small], np.linalg.svd(spin, compute_uv=False))


def test_regeneration_resets_only_stretched_cells():
    n, dx = 6, 0.1
    X, Y = fluids.cell_centers(n, n, dx)
    s, t = X + 0.3, Y - 0.2
    big, small = np.ones((2, n, n))
    big[2, 3], small[3, 1], big[0, 0] = 2.0, 0.4, 5.0
    s2, t2, reset = fluids.regenerate_texture_coordinates(s, t, dx, big, small)
    assert set(zip(*np.nonzero(reset))) == {(2, 3), (3, 1)}
    assert np.allclose(s2[reset], X[reset])
    assert np.allclose(t2[~reset], t[~reset])


def test_coarse_to_fine_is_exact_on_linear_fields():
    dx = 0.1
    X, Y = fluids.cell_centers(9, 7, dx)
    for r in (2, 4):
        Xf, Yf = fluids.cell_centers(7 * r + 2, 5 * r + 2, dx / r)
        fine = fluids.coarse_to_fine(1 + 2 * X - 3 * Y, r)
        assert fine.shape == Xf.shape
        assert np.allclose(fine[IN], (1 + 2 * Xf - 3 * Yf)[IN])


def test_synthesis_adds_detail_only_where_the_band_is():
    n, r = 12, 4
    dx = 1.0 / n
    X, Y = fluids.cell_centers(n + 2, n + 2, dx)
    u, v = 0.3 * np.cos(3 * Y), 0.2 * np.sin(2 * X)
    tile = fluids.wavelet_noise_tile(32, 4)
    band = np.zeros(X.shape)
    band[6, 6] = 0.5
    big_u, _ = fluids.turbulence_velocity(u, v, X, Y, band, dx, tile, r)
    near = fluids.coarse_to_fine(band, r) > 0
    plain = fluids.coarse_to_fine(u, r)
    assert np.array_equal(big_u[~near], plain[~near])
    assert np.abs(big_u - plain)[near].max() > 0.05
    calm, _ = fluids.turbulence_velocity(u, v, X, Y, 0 * band, dx, tile, r)
    assert np.array_equal(calm, plain)


def test_synthesis_at_rest_is_curl_noise_up_to_the_walls():
    n, dx = 12, 1.0 / 12
    X, Y = fluids.cell_centers(n + 2, n + 2, dx)
    u, v = 0.3 * np.cos(3 * Y), 0.2 * np.sin(2 * X)
    tile = fluids.wavelet_noise_tile(32, 4)
    band = np.full(X.shape, 0.5)
    big = fluids.turbulence_velocity(u, v, X, Y, band, dx, tile, 2)
    Xf, Yf = fluids.cell_centers(2 * n + 2, 2 * n + 2, dx / 2)
    energy = fluids.coarse_to_fine(band, 2)
    size = 2 ** (-5 / 6) * np.sqrt(2 * energy)
    noise = fluids.curl_noise(tile, Xf / dx, Yf / dx)
    for got, flow, w in zip(big, (u, v), noise):
        expect = fluids.coarse_to_fine(flow, 2) + size * w
        assert np.allclose(got[IN], expect[IN], atol=1e-12)


def test_wavelet_turbulence_step_stirs_the_fine_smoke():
    n, dt = 16, 0.05
    dx = 1.0 / n
    X, Y = fluids.cell_centers(n + 2, n + 2, dx)
    u, v = 0.3 * np.random.default_rng(73).standard_normal((2,) + X.shape)
    u, v, _ = fluids.project(u, v, dx, dt, boundary="neumann")
    u, v = fluids.fill_velocity_ghosts(u, v)
    Xf, _ = fluids.cell_centers(2 * n + 2, 2 * n + 2, dx / 2)
    tile = fluids.wavelet_noise_tile(32, 1)
    edges = []
    for strength in (0.0, 4.0):
        s, t, d = X, Y, (np.abs(Xf - 0.5) < 0.2).astype(float)
        for _ in range(10):
            s, t, d, _, _ = fluids.wavelet_turbulence_step(
                u, v, s, t, d, dx, dt, tile, 2, strength
            )
        assert d.min() >= 0.0 and d.max() <= 1.0
        slope = np.hypot(*fluids.gradient(d, dx / 2))
        edges.append(slope[IN].mean())
    assert edges[1] > 1.2 * edges[0]


def test_two_cell_sweeps_match_the_hand_updates():
    b = np.zeros((4, 3))
    b[1, 1], b[2, 1] = 3.0, -2.0
    b0, b1 = 3.0, -2.0
    zero = np.zeros(b.shape)
    pj, _ = fluids.jacobi(b, zero, 1.0, 1)
    pg, _ = fluids.gauss_seidel(b, zero, 1.0, 1)
    assert np.allclose(pj[1:3, 1], [b0 / 4, b1 / 4])
    assert np.allclose(pg[1:3, 1], [b0 / 4, b1 / 4 + b0 / 16])
    rg = (b - fluids.poisson_apply(pg, 1.0))[1:3, 1]
    assert abs(rg[1]) < 1e-14 and np.isclose(rg[0], pg[2, 1])
    exact = np.array([4 * b0 + b1, b0 + 4 * b1]) / 15

    def error(solver, sweeps):
        p, _ = solver(b, zero, 1.0, sweeps)
        return np.abs(p[1:3, 1] - exact).max()

    ej = [error(fluids.jacobi, s) for s in (2, 3)]
    eg = [error(fluids.gauss_seidel, s) for s in (2, 3)]
    assert np.isclose(ej[1] / ej[0], 1 / 4)
    assert np.isclose(eg[1] / eg[0], 1 / 16)


def test_jacobi_moves_information_one_cell_per_sweep():
    n, c = 15, 8
    b = np.zeros((n + 2, n + 2))
    b[c, c] = 1.0
    i, j = np.indices(b.shape)
    steps = np.abs(i - c) + np.abs(j - c)
    for s in (1, 3, 6):
        p, _ = fluids.jacobi(b, np.zeros(b.shape), 0.1, s)
        reached = np.abs(p[IN]) > 0
        assert np.array_equal(reached, (steps < s)[IN])


def test_jacobi_and_gauss_seidel_rates():
    mx, my, dx = 7, 5, 0.1
    A = fluids.poisson_matrix(mx + 2, my + 2, dx).toarray()
    G = np.eye(A.shape[0]) - dx * dx / 4 * A
    tk = np.arange(1, mx + 1)[:, None] * np.pi / (mx + 1)
    tl = np.arange(1, my + 1)[None, :] * np.pi / (my + 1)
    mu = np.sort(((np.cos(tk) + np.cos(tl)) / 2).ravel())
    assert np.allclose(np.linalg.eigvalsh(G), mu)
    gs = -np.linalg.solve(np.tril(A), np.triu(A, 1))
    rho_gs = np.abs(np.linalg.eigvals(gs)).max()
    assert np.isclose(rho_gs, mu.max() ** 2)


def test_weighted_jacobi_damps_rough_modes():
    n, dx = 15, 0.1
    i, j = np.indices((n + 2, n + 2))
    zero = np.zeros(i.shape)

    def factor(k, l, omega):
        mode = np.sin(k * np.pi * i / (n + 1)) * np.sin(l * np.pi * j / (n + 1))
        p, _ = fluids.jacobi(zero, mode, dx, 1, omega=omega)
        return np.abs(p[IN]).max() / np.abs(mode[IN]).max()

    rough = [
        factor(k, l, 0.8)
        for k in range(1, n + 1)
        for l in range(1, n + 1)
        if max(k, l) >= 8
    ]
    assert max(rough) <= 0.6 + 1e-12
    assert factor(1, 1, 0.8) > 0.95
    assert factor(n, n, 1.0) > 0.95


def test_jacobi_reaches_direct_solve():
    for boundary in BOUNDARIES:
        b, dx = random_rhs(8, 8, 30), 0.1
        b[IN] -= b[IN].mean()
        p, history = fluids.jacobi(b, np.zeros(b.shape), dx, 400, boundary, omega=0.8)
        direct = fluids.solve_pressure(b, dx, boundary)
        diff = (p - direct)[IN]
        assert np.allclose(diff, diff.mean(), atol=1e-8)
        assert history[-1] < 1e-8 * history[0]


def test_prolongation_weights():
    P = fluids.prolongation_1d(4).toarray()
    assert np.allclose(P[2], [0.25, 0.75, 0, 0])
    assert np.allclose(P[3], [0, 0.75, 0.25, 0])
    assert np.isclose(P[0].sum(), 0.75)
    for boundary in ("neumann", "periodic"):
        Pb = fluids.prolongation_matrix(4, 3, boundary)
        assert np.allclose(Pb @ np.ones(12), 1.0)
    I, J = np.indices((4, 3))
    coarse = (1 + 2 * I - J).ravel()
    fine = fluids.prolongation_matrix(4, 3) @ coarse
    f, g = np.indices((8, 6))
    want = 1 + 2 * (f - 0.5) / 2 - (g - 0.5) / 2
    inner = np.s_[1:-1, 1:-1]
    assert np.allclose(fine.reshape(8, 6)[inner], want[inner])


def test_galerkin_coarse_operators():
    n = 16
    dx, H, c = 1.0 / n, 2.0 / n, n // 4
    mg = fluids.Multigrid(n + 2, n + 2, dx)
    for A in mg.A:
        assert abs(A - A.T).max() < 1e-9 / dx**2
    K = np.array([-1 / 8, -1 / 2, 5 / 4, -1 / 2, -1 / 8])
    M = np.array([0, 3 / 16, 5 / 8, 3 / 16, 0])
    row = mg.A[1].toarray()[c * (n // 2) + c].reshape(n // 2, -1)
    stencil = row[c - 2 : c + 3, c - 2 : c + 3] * H**2
    assert np.allclose(stencil, np.outer(K, M) + np.outer(M, K))
    const = fluids.Multigrid(n + 2, n + 2, dx, prolong="constant")
    m = n // 2 + 2
    redis = fluids.poisson_matrix(m, m, H)
    assert abs(const.A[1] - 2 * redis).max() < 1e-9 / dx**2
    e = np.random.default_rng(31).standard_normal(n * n)
    A, P = mg.A[0], mg.P[0]
    ec = np.linalg.solve(mg.A[1].toarray(), P.T @ (A @ e) / 4)
    assert np.allclose(P.T @ (A @ (e - P @ ec)), 0, atol=1e-6)


def test_multigrid_cycles_do_not_grow_with_the_grid():
    counts = {"V": [], "W": [], "constant": []}
    for n in (16, 32, 64):
        b = np.random.default_rng(32).standard_normal(n * n)
        x0 = np.zeros(n * n)
        mg = fluids.Multigrid(n + 2, n + 2, 1.0 / n)
        for kind in ("V", "W"):
            _, h = mg.solve(b, x0, 1e-8, 100, kind)
            counts[kind].append(len(h) - 1)
        const = fluids.Multigrid(n + 2, n + 2, 1.0 / n, prolong="constant")
        _, h = const.solve(b, x0, 1e-8, 300)
        counts["constant"].append(len(h) - 1)
    assert max(counts["V"]) - min(counts["V"]) <= 1
    assert max(counts["V"]) <= 20
    assert all(w <= v for w, v in zip(counts["W"], counts["V"]))
    c = counts["constant"]
    assert c[0] > 2 * counts["V"][0] and c[2] > 1.5 * c[0]


def test_vcycle_preconditioner_is_spd():
    mg = fluids.Multigrid(10, 10, 0.125)
    B = np.column_stack([mg.precondition(e) for e in np.eye(64)])
    assert np.allclose(B, B.T, atol=1e-12)
    assert np.linalg.eigvalsh(B).min() > 0


def test_pcg_with_identity_is_cg():
    b, dx = random_rhs(12, 10, 33), 0.1

    def apply_a(q):
        return fluids.poisson_apply(q, dx)

    zero = np.zeros(b.shape)
    x1, h1 = fluids.conjugate_gradient(apply_a, b, zero, 1e-9)
    x2, h2 = fluids.preconditioned_conjugate_gradient(
        apply_a, b, zero, lambda r: r, 1e-9
    )
    assert np.allclose(h1, h2) and np.allclose(x1, x2)


def test_multigrid_matches_direct_solve():
    for boundary in BOUNDARIES:
        b, dx = random_rhs(18, 10, 34), 0.1
        direct = fluids.solve_pressure(b, dx, boundary)
        for method in ("mgpcg", "V", "W"):
            p, _ = fluids.multigrid_pressure_solve(b, dx, boundary, method, tol=1e-11)
            diff = (p - direct)[IN]
            assert np.allclose(diff, diff.mean(), atol=1e-8)


def test_mgpcg_needs_few_iterations():
    for n in (32, 64):
        b, dx = random_rhs(n + 2, n + 2, 35), 1.0 / n
        _, h_mg = fluids.multigrid_pressure_solve(b, dx, tol=1e-8)

        def apply_a(q):
            return fluids.poisson_apply(q, dx)

        _, h_cg = fluids.conjugate_gradient(apply_a, b, np.zeros(b.shape), 1e-8)
        assert len(h_mg) - 1 <= 12
        assert len(h_cg) > 5 * len(h_mg)


def test_iterated_orthogonal_projection_converges():
    n = 32
    dx = 1.0 / n
    X, Y = fluids.cell_centers(n + 2, n + 2, dx)
    solid = (X - 0.5) ** 2 + (Y - 0.5) ** 2 < 0.15**2
    solid[[0, -1], :] = solid[:, [0, -1]] = False
    u = 1.0 + 0.3 * np.sin(2 * np.pi * Y)
    v = 0.2 * np.cos(2 * np.pi * X)
    for target in ((0.0, 0.0), (0.5, -0.2)):
        _, _, history = fluids.iterated_orthogonal_projection(
            u, v, dx, solid, 12, target
        )
        assert np.all(np.diff(history) < 0)
        assert history[5] < 0.2 * history[0]
