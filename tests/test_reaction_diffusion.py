import numpy as np

from numsim import reaction_diffusion as rd


def test_reaction_moves_a_into_b():
    model = rd.GrayScott()
    rng = np.random.default_rng(0)
    a, b = rng.uniform(0.0, 1.0, (2, 50))
    r_a, r_b = model.reaction(a, b)
    total = model.f * (1 - a) - (model.f + model.k) * b
    assert np.allclose(r_a + r_b, total, rtol=0, atol=1e-15)
    r_a, r_b = model.reaction(1.0, 1.0)
    assert np.isclose(r_a, -1.0)
    assert np.isclose(r_b, 1.0 - 0.05 - 0.0675)


def test_trivial_state_does_not_change():
    model = rd.GrayScott()
    a, b = np.ones((4, 4)), np.zeros((4, 4))
    zero = np.zeros((4, 4))
    da_dt, db_dt = model.rates(a, b, zero, zero)
    assert np.all(da_dt == 0.0) and np.all(db_dt == 0.0)


def test_default_values_have_one_uniform_state():
    assert rd.GrayScott().steady_states() == [(1.0, 0.0)]


def test_steady_states_zero_the_reaction():
    model = rd.GrayScott(f=0.03, k=0.055)
    states = model.steady_states()
    assert len(states) == 3
    for a, b in states:
        r_a, r_b = model.reaction(a, b)
        assert abs(r_a) < 1e-14 and abs(r_b) < 1e-14


def test_roll_laplacian_of_periodic_wave():
    nx, ny, dx = 32, 24, 0.1
    tx, ty = 2 * np.pi * 3 / nx, 2 * np.pi * 2 / ny
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    u = np.sin(tx * i) * np.cos(ty * j)
    factor = (2 * np.cos(tx) + 2 * np.cos(ty) - 4) / dx**2
    assert np.allclose(rd.roll_laplacian(u, dx), factor * u)
    assert np.allclose(rd.roll_laplacian(np.ones((5, 5)), dx), 0)


def test_step_returns_new_arrays():
    a, b = rd.pearson_initial_state(16, 16)
    a0, b0 = a.copy(), b.copy()
    rd.explicit_gray_scott_step(rd.GrayScott(), a, b, rd.DEFAULT_DX, rd.DEFAULT_DT)
    assert np.array_equal(a, a0) and np.array_equal(b, b0)


def test_small_change_to_trivial_state_decays():
    model = rd.GrayScott()
    rng = np.random.default_rng(1)
    a = 1.0 + 1e-3 * rng.standard_normal((32, 32))
    b = 1e-3 * np.abs(rng.standard_normal((32, 32)))
    start = max(np.abs(a - 1).max(), b.max())
    for _ in range(200):
        a, b = rd.explicit_gray_scott_step(model, a, b, rd.DEFAULT_DX, rd.DEFAULT_DT)
    assert max(np.abs(a - 1).max(), b.max()) < 0.5 * start


def test_pearson_seed_grows_and_stays_finite():
    model = rd.GrayScott()
    a, b = rd.pearson_initial_state(64, 64)
    seed_mass = b.sum()
    for _ in range(3000):
        a, b = rd.explicit_gray_scott_step(model, a, b, rd.DEFAULT_DX, rd.DEFAULT_DT)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert b.sum() > 2 * seed_mass
    assert 0.0 <= b.min() and b.max() < 2.0


def test_grid_spacing_and_cell_centers():
    assert rd.grid_spacing(2.0, 200) == rd.DEFAULT_DX
    assert rd.grid_spacing(2.0, 7) == 2.0 / 7.0
    x = rd.cell_centers(2.0, 7)
    assert x.shape == (7,)
    assert np.isclose(x[0], 1.0 / 7.0)
    assert np.isclose(x[-1], 2.0 - 1.0 / 7.0)
    assert np.allclose(np.diff(x), 2.0 / 7.0)


def max_error(rule, exact, cells, trim=1):
    x = rd.cell_centers(1.0, cells)
    dx = rd.grid_spacing(1.0, cells)
    approx = rule(np.sin(2 * x), dx)
    return np.abs(approx - exact(x[trim:-trim])).max()


def observed_order(rule, exact, trim=1):
    coarse = max_error(rule, exact, 40, trim)
    fine = max_error(rule, exact, 80, trim)
    return np.log2(coarse / fine)


def test_one_sided_differences_are_first_order():
    du = lambda x: 2 * np.cos(2 * x)
    for rule in (rd.forward_difference, rd.backward_difference):
        assert abs(observed_order(rule, du) - 1.0) < 0.1


def test_central_difference_is_second_order():
    du = lambda x: 2 * np.cos(2 * x)
    order = observed_order(rd.central_difference, du)
    assert abs(order - 2.0) < 0.1
    x = rd.cell_centers(1.0, 9)
    exact = rd.central_difference(3 * x**2 - x + 1, x[1] - x[0])
    assert np.allclose(exact, 6 * x[1:-1] - 1)


def test_second_differences_are_second_order():
    d2u = lambda x: -4 * np.sin(2 * x)
    compact = observed_order(rd.second_difference, d2u)
    wide = observed_order(rd.wide_second_difference, d2u, 2)
    assert abs(compact - 2.0) < 0.1 and abs(wide - 2.0) < 0.1
    ratio = max_error(rd.wide_second_difference, d2u, 80, 2) / max_error(
        rd.second_difference, d2u, 80
    )
    assert 3.8 < ratio < 4.2


def test_wide_is_central_applied_twice():
    u = np.random.default_rng(2).standard_normal(20)
    once = rd.central_difference(u, 0.3)
    twice = rd.central_difference(once, 0.3)
    assert np.allclose(rd.wide_second_difference(u, 0.3), twice)


def test_second_difference_is_exact_for_cubics():
    x = rd.cell_centers(1.0, 9)
    approx = rd.second_difference(x**3 - 2 * x**2, x[1] - x[0])
    assert np.allclose(approx, 6 * x[1:-1] - 4)


def test_wide_stencil_misses_the_zigzag():
    u = (-1.0) ** np.arange(12)
    assert np.allclose(rd.wide_second_difference(u, 0.1), 0.0)
    compact = rd.second_difference(u, 0.1)
    assert np.allclose(compact, -4.0 * u[1:-1] / 0.01)


def test_interior_laplacian_matches_roll_laplacian():
    u = np.random.default_rng(3).standard_normal((9, 7))
    rolled = rd.roll_laplacian(u, 0.2)[1:-1, 1:-1]
    assert rd.interior_laplacian(u, 0.2).shape == (7, 5)
    assert np.allclose(rd.interior_laplacian(u, 0.2), rolled)


def test_stencils_are_exact_for_quadratics():
    dx, dy = 2.0 / 7, 1.0 / 5
    x = rd.cell_centers(2.0, 7)[:, None]
    y = rd.cell_centers(1.0, 5)[None, :]
    u = x**2 + 3 * y**2
    assert np.allclose(rd.interior_laplacian(u, dx, dy), 8.0)
    ux, uy = rd.interior_gradient(u, dx, dy)
    assert np.allclose(ux, 2 * x[1:-1] + 0 * y[:, 1:-1])
    assert np.allclose(uy, 6 * y[:, 1:-1] + 0 * x[1:-1])


def test_five_point_laplacian_is_second_order():
    errors = []
    for n in (20, 40):
        x = rd.cell_centers(1.0, n)
        u = np.outer(np.sin(np.pi * x), np.sin(np.pi * x))
        lap = rd.interior_laplacian(u, rd.grid_spacing(1.0, n))
        exact = -2 * np.pi**2 * u[1:-1, 1:-1]
        errors.append(np.abs(lap - exact).max())
    assert abs(np.log2(errors[0] / errors[1]) - 2.0) < 0.1


def test_exact_heat_solutions_solve_the_heat_equation():
    d, t, ht = 0.5, 0.2, 1e-5
    x = rd.cell_centers(8.0, 4000) - 4.0
    dx = rd.grid_spacing(8.0, 4000)
    for solution in (rd.heat_kernel_1d, rd.heat_step_1d):
        da_dt = (solution(x, t + ht, d) - solution(x, t - ht, d)) / (2 * ht)
        lap = rd.second_difference(solution(x, t, d), dx)
        assert np.allclose(d * lap, da_dt[1:-1], atol=1e-4)
    assert np.isclose(rd.heat_kernel_1d(x, t, d).sum() * dx, 1.0)
    slope = rd.central_difference(rd.heat_step_1d(x, t, d), dx)
    assert np.allclose(slope, rd.heat_kernel_1d(x[1:-1], t, d), atol=1e-4)


def test_step_rises_below_and_falls_above():
    x = rd.cell_centers(2.0, 200) - 1.0
    lap = rd.second_difference(rd.heat_step_1d(x, 0.01, 1.0), rd.grid_spacing(2.0, 200))
    inner = x[1:-1]
    near = np.abs(inner) < 0.5
    assert np.all(lap[near & (inner < 0)] > 0)
    assert np.all(lap[near & (inner > 0)] < 0)


def test_padding_matches_np_pad():
    u = np.random.default_rng(5).standard_normal((5, 4))
    for boundary, mode in (("periodic", "wrap"), ("neumann", "edge")):
        expected = np.pad(u, 1, mode=mode)
        assert np.array_equal(rd.pad(u, boundary), expected)
    expected = np.pad(u, 1, constant_values=0.3)
    assert np.array_equal(rd.pad(u, "dirichlet", 0.3), expected)
    try:
        rd.pad(u, "toroidal")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown boundary accepted")


def test_periodic_padding_matches_roll_laplacian():
    u = np.random.default_rng(6).standard_normal((9, 7))
    padded = rd.padded_laplacian(u, 0.2, "periodic")
    assert np.allclose(padded, rd.roll_laplacian(u, 0.2))


def test_zero_ring_is_dirichlet():
    ringed = np.zeros((8, 6))
    rng = np.random.default_rng(7)
    ringed[1:-1, 1:-1] = rng.standard_normal((6, 4))
    inner = ringed[1:-1, 1:-1]
    assert np.allclose(
        rd.interior_laplacian(ringed, 0.1), rd.padded_laplacian(inner, 0.1)
    )


def operator_matrix(boundary, nx=4, ny=3):
    columns = []
    for k in range(nx * ny):
        unit = np.zeros(nx * ny)
        unit[k] = 1.0
        lap = rd.padded_laplacian(unit.reshape(nx, ny), 1.0, boundary)
        columns.append(lap.ravel())
    return np.array(columns).T


def test_edge_stencils_of_each_boundary():
    centers = np.diag(operator_matrix("neumann")).reshape(4, 3)
    assert np.array_equal(
        centers, [[-2, -3, -2], [-3, -4, -3], [-3, -4, -3], [-2, -3, -2]]
    )
    for boundary in ("dirichlet", "periodic"):
        assert np.all(np.diag(operator_matrix(boundary)) == -4)
    for boundary in ("neumann", "periodic"):
        rows = operator_matrix(boundary).sum(axis=1)
        assert np.allclose(rows, 0.0)
    for boundary in rd.BOUNDARIES:
        matrix = operator_matrix(boundary)
        assert np.array_equal(matrix, matrix.T)


def heat_run(u, boundary, steps, dt=0.2):
    for _ in range(steps):
        u = u + dt * rd.padded_laplacian(u, 1.0, boundary)
    return u


def test_closed_boundaries_keep_the_total():
    u0 = np.random.default_rng(8).uniform(0.0, 1.0, (12, 12))
    for boundary in ("neumann", "periodic"):
        u = heat_run(u0, boundary, 200)
        assert np.isclose(u.sum(), u0.sum(), rtol=1e-12)
    assert heat_run(u0, "dirichlet", 200).sum() < 0.5 * u0.sum()


def test_neumann_heat_ends_flat_at_the_mean():
    u0 = np.random.default_rng(9).uniform(0.0, 1.0, (12, 12))
    u = heat_run(u0, "neumann", 1500)
    assert np.ptp(u) < 1e-6
    assert np.isclose(u.mean(), u0.mean(), rtol=1e-12)


def test_neumann_laplacian_is_second_order_at_the_edge():
    errors = []
    for n in (20, 40):
        x = rd.cell_centers(1.0, n)
        u = np.outer(np.cos(np.pi * x), np.cos(np.pi * x))
        dx = rd.grid_spacing(1.0, n)
        lap = rd.padded_laplacian(u, dx, "neumann")
        errors.append(np.abs(lap + 2 * np.pi**2 * u).max())
    assert abs(np.log2(errors[0] / errors[1]) - 2.0) < 0.1


def test_taylor_error_shrinks_with_its_order():
    for p in (1, 2, 3):
        errors = [
            abs(rd.taylor_polynomial([1.0] * (p + 1), h) - np.exp(h))
            for h in (0.1, 0.05)
        ]
        ratio = np.log2(errors[0] / errors[1])
        assert abs(ratio - (p + 1)) < 0.1


def test_taylor_terms_stop_counting_below_rounding():
    for dt, needed in ((1.0, 18), (0.1, 10)):
        full = rd.taylor_polynomial([1.0] * 40, dt)
        assert rd.taylor_polynomial([1.0] * needed, dt) == full
        fewer = rd.taylor_polynomial([1.0] * (needed - 1), dt)
        assert fewer != full
        eps = np.finfo(float).eps
        assert abs(full - np.exp(dt)) <= 4 * eps * np.exp(dt)


def euler_run(lam, dt, steps, y0=1.0):
    y = y0
    for _ in range(steps):
        y = rd.euler_step(lambda u: lam * u, y, dt)
    return y


def test_euler_matches_its_closed_form():
    lam, dt = -3.0, 0.1
    expected = (1 + lam * dt) ** 7
    assert np.isclose(euler_run(lam, dt, 7), expected, rtol=1e-14)


def test_euler_local_error_is_second_order():
    errors = [abs(euler_run(-1.0, h, 1) - np.exp(-h)) for h in (0.1, 0.05)]
    assert abs(np.log2(errors[0] / errors[1]) - 2.0) < 0.1


def test_euler_global_error_is_first_order():
    errors = [abs(euler_run(-1.0, 1.0 / n, n) - np.exp(-1.0)) for n in (100, 200)]
    assert abs(np.log2(errors[0] / errors[1]) - 1.0) < 0.05


def loop_heat_step(p, dx, d, dt, in_place=False):
    out = p if in_place else p.copy()
    for i in range(1, p.shape[0] - 1):
        for j in range(1, p.shape[1] - 1):
            lap = (
                p[i + 1, j] + p[i - 1, j] + p[i, j + 1] + p[i, j - 1] - 4.0 * p[i, j]
            ) / dx**2
            out[i, j] = p[i, j] + dt * d * lap
    return out


def test_copy_and_swap_matches_the_array_step():
    u = np.random.default_rng(10).uniform(0.0, 1.0, (6, 5))
    dx, d, dt = 0.5, 1.0, 0.05
    p = rd.pad(u, "dirichlet")
    looped = loop_heat_step(p, dx, d, dt)[1:-1, 1:-1]
    assert np.allclose(looped, rd.heat_euler_step(u, dx, d, dt))
    mixed = loop_heat_step(p.copy(), dx, d, dt, in_place=True)
    assert not np.allclose(mixed[1:-1, 1:-1], looped)


def test_heat_step_follows_the_exact_gaussian():
    d, length, n = 1.0, 4.0, 80
    x = rd.cell_centers(length, n) - length / 2
    dx = rd.grid_spacing(length, n)
    kernel = rd.heat_kernel_1d
    u = np.outer(kernel(x, 0.05, d), kernel(x, 0.05, d))
    dt = 0.2 * dx**2 / d
    for _ in range(int(round(0.05 / dt))):
        u = rd.heat_euler_step(u, dx, d, dt)
    exact = np.outer(kernel(x, 0.1, d), kernel(x, 0.1, d))
    assert np.abs(u - exact).max() < 2e-3 * exact.max()


def test_gray_scott_step_matches_section_one():
    model = rd.GrayScott()
    a, b = rd.pearson_initial_state(16, 16)
    args = (model, a, b, rd.DEFAULT_DX, rd.DEFAULT_DT)
    new_a, new_b = rd.gray_scott_euler_step(*args)
    old_a, old_b = rd.explicit_gray_scott_step(*args)
    assert np.allclose(new_a, old_a) and np.allclose(new_b, old_b)
    a, b = np.ones((6, 6)), np.zeros((6, 6))
    step = rd.gray_scott_euler_step(
        model, a, b, rd.DEFAULT_DX, rd.DEFAULT_DT, "dirichlet"
    )
    assert np.all(step[0] == 1.0) and np.all(step[1] == 0.0)


def test_default_time_step_bounds():
    model = rd.GrayScott()
    limit = rd.euler_diffusion_limit
    assert np.isclose(limit(rd.DEFAULT_DX, model.da), 0.125)
    assert np.isclose(limit(rd.DEFAULT_DX, model.db), 2.5)
    assert np.isclose(limit(0.1, 1.0, dims=1), 0.005)


def test_checkerboard_factor_is_one_minus_eight_r():
    i, j = np.meshgrid(np.arange(8), np.arange(6), indexing="ij")
    board = (-1.0) ** (i + j)
    d, dx = 2e-4, 0.01
    for dt in (0.1, 0.14):
        r = d * dt / dx**2
        new = rd.heat_euler_step(board, dx, d, dt, "periodic")
        assert np.allclose(new, (1 - 8 * r) * board)


def test_default_step_is_stable_and_larger_step_explodes():
    d, dx = rd.GrayScott().da, rd.DEFAULT_DX
    u0 = np.random.default_rng(11).uniform(-1.0, 1.0, (32, 32))
    spread = {}
    for dt in (0.1, 0.14):
        u = u0
        for _ in range(300):
            u = rd.heat_euler_step(u, dx, d, dt, "periodic")
        spread[dt] = np.abs(u - u.mean()).max()
    assert spread[0.1] < 0.01 and spread[0.14] > 1e10


def test_step_at_the_bound_makes_no_new_extremes():
    u = np.random.default_rng(12).uniform(0.0, 1.0, (10, 10))
    dt = rd.euler_diffusion_limit(0.5, 1.0)
    for _ in range(50):
        new = rd.heat_euler_step(u, 0.5, 1.0, dt, "neumann")
        assert new.max() <= u.max() + 1e-12
        assert new.min() >= u.min() - 1e-12
        u = new


def test_padded_laplacian_eigenvalues_lie_in_bound():
    for boundary in rd.BOUNDARIES:
        matrix = operator_matrix(boundary, 8, 8)
        values = np.linalg.eigvalsh(matrix)
        assert values.min() >= -8.0 - 1e-12
        assert values.max() <= 1e-12
    matrix = operator_matrix("periodic", 8, 8)
    periodic = np.linalg.eigvalsh(matrix)
    assert np.isclose(periodic.min(), -8.0)


def run_steps(step, lam, n, t_end=1.0):
    y = 1.0
    for _ in range(n):
        y = step(lambda u: lam * u, y, t_end / n)
    return y


def test_midpoint_matches_second_order_taylor():
    gaps = []
    for h in (0.1, 0.05):
        mid = rd.midpoint_step(lambda u: -u * u, 1.0, h)
        taylor = rd.taylor_polynomial([1.0, -1.0, 2.0], h)
        gaps.append(abs(mid - taylor))
    assert abs(np.log2(gaps[0] / gaps[1]) - 3.0) < 0.1


def test_global_orders_of_midpoint_and_rk4():
    for step, order in ((rd.midpoint_step, 2), (rd.rk4_step, 4)):
        errors = [abs(run_steps(step, -1.0, n) - np.exp(-1.0)) for n in (20, 40)]
        assert abs(np.log2(errors[0] / errors[1]) - order) < 0.1


def test_equal_cost_errors():
    runs = (
        (rd.euler_step, 400, 4.6e-4),
        (rd.midpoint_step, 200, 1.5e-6),
        (rd.rk4_step, 100, 3.1e-11),
    )
    for step, n, quoted in runs:
        error = abs(run_steps(step, -1.0, n) - np.exp(-1.0))
        assert np.isclose(error, quoted, rtol=0.05)


def leapfrog_run(rate, u0, dt, steps):
    u_old, u = u0, rd.rk4_step(rate, u0, dt)
    for _ in range(steps - 1):
        u_old, u = rd.leapfrog_step(rate, u_old, u, dt)
    return u


def test_leapfrog_follows_an_oscillator():
    rate = lambda u: np.array([u[1], -u[0]])
    errors = []
    for dt in (0.1, 0.05):
        steps = int(round(10.0 / dt))
        u = leapfrog_run(rate, np.array([1.0, 0.0]), dt, steps)
        errors.append(abs(u[0] - np.cos(10.0)))
    assert abs(np.log2(errors[0] / errors[1]) - 2.0) < 0.1


def test_leapfrog_explodes_on_decay():
    y = leapfrog_run(lambda u: -u, 1.0, 0.1, 200)
    assert abs(y) > 1e3


def test_factors_are_taylor_polynomials_of_exp():
    z = np.array([-2.5, -0.3 + 1.2j, 0.7j, 1.0])
    methods = ((rd.euler_step, 1), (rd.midpoint_step, 2), (rd.rk4_step, 4))
    for step, order in methods:
        series = rd.taylor_polynomial([1.0] * (order + 1), z)
        factor = rd.amplification_factor(step, z)
        assert np.allclose(factor, series)


def scalar_backward_euler(rate, y, dt):
    return y / (1.0 - dt * rate(1.0))


def test_real_stability_limits():
    limit = rd.real_stability_limit
    assert np.isclose(limit(rd.euler_step), 2.0)
    assert np.isclose(limit(rd.midpoint_step), 2.0)
    roots = np.roots([1.0, 4.0, 12.0, 24.0])
    edge = -roots[np.abs(roots.imag) < 1e-12].real[0]
    assert np.isclose(limit(rd.rk4_step), edge, rtol=1e-9)
    assert np.isclose(edge, 2.785, atol=1e-3)
    assert limit(scalar_backward_euler) == np.inf


def test_rk4_heat_limit_on_the_default_grid():
    d, dx = rd.GrayScott().da, rd.DEFAULT_DX
    edge = rd.real_stability_limit(rd.rk4_step)
    largest = edge * dx**2 / (8 * d)
    assert np.isclose(largest, 0.174, atol=1e-3)
    rate = rd.heat_rate(dx, d, "periodic")
    u0 = np.random.default_rng(11).uniform(-1.0, 1.0, (32, 32))
    spread = {}
    for dt in (0.17, 0.18):
        u = u0
        for _ in range(300):
            u = rd.rk4_step(rate, u, dt)
        spread[dt] = np.abs(u - u.mean()).max()
    assert spread[0.17] < 0.01 and spread[0.18] > 1e10


def test_backward_euler_factor_on_the_test_equation():
    one = np.array([1.0 + 0.0j])
    for z in (-0.5, -2.5, -100.0, -1.0 + 3.0j):
        matrix = np.array([[z]])
        g = rd.linear_backward_euler_step(matrix, one, 1.0)
        assert np.isclose(g[0], 1.0 / (1.0 - z))
        assert abs(g[0]) < 1.0


def test_backward_euler_is_first_order():
    errors = []
    for n in (100, 200):
        y = np.array([1.0])
        for _ in range(n):
            y = rd.linear_backward_euler_step(np.array([[-1.0]]), y, 1.0 / n)
        errors.append(abs(y[0] - np.exp(-1.0)))
    assert abs(np.log2(errors[0] / errors[1]) - 1.0) < 0.05


def test_backward_euler_shrinks_the_checkerboard():
    matrix = operator_matrix("periodic", 8, 8)
    i, j = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    board = ((-1.0) ** (i + j)).ravel()
    for r in (0.2, 2.0, 100.0):
        new = rd.linear_backward_euler_step(matrix, board, r)
        assert np.allclose(new, board / (1.0 + 8.0 * r))


def test_backward_euler_makes_no_new_extremes():
    rng = np.random.default_rng(13)
    for boundary in ("periodic", "neumann"):
        matrix = operator_matrix(boundary, 8, 6)
        u = rng.uniform(0.0, 1.0, 48)
        for _ in range(5):
            new = rd.linear_backward_euler_step(matrix, u, 10.0)
            assert new.max() <= u.max() + 1e-12
            assert new.min() >= u.min() - 1e-12
            assert np.isclose(new.sum(), u.sum())
            u = new


def test_backward_euler_damps_an_oscillator():
    matrix = np.array([[0.0, 1.0], [-1.0, 0.0]])
    u, dt = np.array([1.0, 0.0]), 0.1
    for _ in range(10):
        new = rd.linear_backward_euler_step(matrix, u, dt)
        assert np.isclose(new @ new, (u @ u) / (1.0 + dt**2))
        u = new


import dataclasses

import scipy.sparse.linalg as spla


def test_vec_stacks_the_columns_of_the_array():
    u = np.arange(12.0).reshape(4, 3)
    v = rd.vec(u)
    i, j = np.meshgrid(np.arange(4), np.arange(3), indexing="ij")
    assert np.array_equal(v[rd.flat_index(i, j, 4)], u)
    assert np.array_equal(v[4:8], u[:, 1])
    assert np.array_equal(rd.unvec(v, 4, 3), u)


def test_stencil_vector_of_cell_2_2():
    lap = rd.laplacian_matrix(4, 4, 1.0)
    row = lap[rd.flat_index(2, 2, 4)].toarray().ravel()
    expected = np.zeros(16)
    expected[[6, 9, 11, 14]] = 1.0
    expected[10] = -4.0
    assert np.array_equal(row, expected)


def test_matrix_matches_padded_laplacian():
    rng = np.random.default_rng(21)
    for boundary in rd.BOUNDARIES:
        for nx, ny in ((5, 3), (2, 4), (6, 6)):
            u = rng.standard_normal((nx, ny))
            lap = rd.laplacian_matrix(nx, ny, 0.3, boundary)
            got = rd.unvec(lap @ rd.vec(u), nx, ny)
            want = rd.padded_laplacian(u, 0.3, boundary)
            assert np.allclose(got, want)


def test_dirichlet_value_moves_to_a_vector():
    u = np.random.default_rng(22).standard_normal((5, 4))
    lap = rd.laplacian_matrix(5, 4, 0.5)
    c = rd.dirichlet_term(5, 4, 0.5, 0.7)
    got = rd.unvec(lap @ rd.vec(u) + c, 5, 4)
    want = rd.padded_laplacian(u, 0.5, "dirichlet", 0.7)
    assert np.allclose(got, want)


def test_matrix_structure():
    nx, ny = 7, 5
    for boundary in rd.BOUNDARIES:
        lap = rd.laplacian_matrix(nx, ny, 1.0, boundary)
        assert lap.shape == (nx * ny, nx * ny)
        assert abs(lap - lap.T).max() == 0.0
        assert np.diff(lap.indptr).max() <= 5
    dirichlet = rd.laplacian_matrix(nx, ny, 1.0)
    assert dirichlet.nnz == 5 * nx * ny - 2 * (nx + ny)
    for boundary in ("periodic", "neumann"):
        lap = rd.laplacian_matrix(nx, ny, 1.0, boundary)
        assert np.allclose(lap @ np.ones(nx * ny), 0.0)


def test_numpy_order_swaps_the_axes():
    for boundary in rd.BOUNDARIES:
        lap = rd.laplacian_matrix(3, 4, 1.0, boundary).toarray()
        numpy_order = operator_matrix(boundary, 4, 3)
        assert np.array_equal(lap, numpy_order)


def test_explicit_step_is_a_matrix_product():
    u = np.random.default_rng(23).uniform(size=(6, 5))
    lap = rd.laplacian_matrix(6, 5, 0.1, "neumann")
    new = rd.vec(u) + 0.002 * 0.2 * (lap @ rd.vec(u))
    step = rd.heat_euler_step(u, 0.1, 0.2, 0.002, "neumann")
    assert np.allclose(rd.unvec(new, 6, 5), step)


def test_backward_euler_matrix_is_spd():
    for boundary in rd.BOUNDARIES:
        lap = rd.laplacian_matrix(6, 5, 1.0, boundary)
        for r in (0.2, 5.0):
            system = rd.backward_euler_matrix(lap, 1.0, r)
            system = system.toarray()
            eig = np.linalg.eigvalsh(system)
            assert np.array_equal(system, system.T)
            assert eig.min() >= 1.0 - 1e-12
            assert eig.max() <= 1.0 + 8.0 * r + 1e-12


def test_sparse_step_matches_dense_step():
    u = np.random.default_rng(25).uniform(size=(7, 6))
    for boundary in rd.BOUNDARIES:
        lap = rd.laplacian_matrix(7, 6, 0.1, boundary).toarray()
        dense = rd.linear_backward_euler_step(0.5 * lap, rd.vec(u), 0.3)
        for method in ("lu", "cg"):
            solve = rd.implicit_diffusion(7, 6, 0.1, 0.5, 0.3, boundary, method=method)
            assert np.allclose(rd.vec(solve(u)), dense, atol=1e-8)


def test_uniform_dirichlet_state_stays():
    u = np.full((6, 4), 0.8)
    for method in ("lu", "cg"):
        solve = rd.implicit_diffusion(6, 4, 0.1, 1.0, 5.0, "dirichlet", 0.8, method)
        assert np.allclose(solve(u), 0.8)


def test_implicit_step_reaches_every_cell():
    n, mid = 21, 10
    source = np.zeros((n, n))
    source[mid, mid] = 1.0
    explicit = rd.heat_euler_step(source, 1.0, 1.0, 0.2)
    assert np.count_nonzero(explicit) == 5
    for r in (0.2, 2.0, 20.0):
        new = rd.heat_backward_euler_step(source, 1.0, 1.0, r)
        rho = r / (1.0 + 4.0 * r)
        bound = rho ** np.arange(n - mid) / (1.0 + 4.0 * r)
        assert np.all(new > 0.0)
        assert np.all(new[mid:, mid] >= bound)


def test_cg_iterations_follow_the_condition_number():
    r = 0.2
    lap = rd.laplacian_matrix(64, 64, 1.0)
    system = rd.backward_euler_matrix(lap, 1.0, r)
    root = np.sqrt(1.0 + 8.0 * r)
    factor = (root - 1.0) / (root + 1.0)
    bound = np.log(2e12) / np.log(1.0 / factor)
    assert 19 < bound <= 20
    b = np.random.default_rng(26).uniform(size=64 * 64)
    calls = []
    spla.cg(system, b, rtol=1e-12, callback=calls.append)
    assert len(calls) <= 20


def test_imex_step_is_reaction_then_diffusion():
    model, dx, dt = rd.GrayScott(), 0.01, 0.5
    a, b = rd.pearson_initial_state(12, 10, box=0.4)
    step = rd.gray_scott_imex_stepper(model, 12, 10, dx, dt, "dirichlet")
    r_a, r_b = model.reaction(a, b)
    heat = rd.heat_backward_euler_step
    a_new, b_new = step(a, b)
    assert np.allclose(a_new, heat(a + dt * r_a, dx, model.da, dt, "dirichlet", 1.0))
    assert np.allclose(b_new, heat(b + dt * r_b, dx, model.db, dt, "dirichlet", 0.0))
    one, zero = np.ones((12, 10)), np.zeros((12, 10))
    a_new, b_new = step(one, zero)
    assert np.allclose(a_new, 1.0) and np.allclose(b_new, 0.0)


def test_imex_step_is_first_order():
    model, n, dx, t_end = rd.GrayScott(), 16, 0.01, 5.0
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    bump = np.exp(-((i - 8.0) ** 2 + (j - 7.0) ** 2) / 8.0)
    a0, b0 = 1.0 - 0.5 * bump, 0.25 * bump
    rate = rd.gray_scott_rate(model, dx, "periodic")
    exact = np.stack((a0, b0))
    for _ in range(1000):
        exact = rd.rk4_step(rate, exact, 0.005)
    errors = []
    for dt in (0.1, 0.05):
        step = rd.gray_scott_imex_stepper(model, n, n, dx, dt)
        a, b = a0, b0
        for _ in range(int(round(t_end / dt))):
            a, b = step(a, b)
        errors.append(np.abs(np.stack((a, b)) - exact).max())
    assert abs(np.log2(errors[0] / errors[1]) - 1.0) < 0.1


def test_imex_takes_steps_that_explode_explicitly():
    model, dx, dt = rd.GrayScott(), rd.DEFAULT_DX, 1.0
    a, b = rd.pearson_initial_state(48, 48, box=0.2)
    step = rd.gray_scott_imex_stepper(model, 48, 48, dx, dt)
    for _ in range(300):
        a, b = step(a, b)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert b.max() > 0.1 and 0.0 <= a.min() and a.max() <= 1.01
    a, b = rd.pearson_initial_state(48, 48, box=0.2)
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(20):
            a, b = rd.explicit_gray_scott_step(model, a, b, dx, dt)
    assert not np.all(np.abs(b) < 1e6)


def test_equal_diffusion_makes_no_spots():
    model = rd.GrayScott()
    peaks = []
    for db in (model.db, model.da):
        same = dataclasses.replace(model, db=db)
        a, b = rd.pearson_initial_state(48, 48, box=0.2)
        step = rd.gray_scott_imex_stepper(same, 48, 48, rd.DEFAULT_DX, 1.0)
        for _ in range(1000):
            a, b = step(a, b)
        peaks.append(b.max())
    assert peaks[0] > 0.5 and peaks[1] < 1e-6
