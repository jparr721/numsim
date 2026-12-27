import numpy as np
import pytest

from numsim.newton import (
    HardeningSpring,
    SolverDidNotConverge,
    newton_1d,
    picard_1d,
    spring_equilibrium,
)


def test_newton_solves_a_line_in_one_step():
    rng = np.random.default_rng(7)
    for _ in range(20):
        a, b, x0 = rng.uniform(0.5, 3.0), *rng.normal(size=2)
        x, n = newton_1d(lambda x: a * x + b, lambda x: a, x0)
        assert n == 1
        assert x == pytest.approx(-b / a, rel=1e-12, abs=1e-12)


def test_newton_converges_quadratically():
    trace = []
    x, _ = newton_1d(
        lambda x: x * x - 2.0, lambda x: 2.0 * x, 2.0, tol=1e-14, trace=trace
    )
    assert x == pytest.approx(np.sqrt(2.0), rel=1e-15)
    e = np.abs(np.array(trace) - np.sqrt(2.0))
    constant = 1 / (2 * np.sqrt(2.0))
    assert e[3] / e[2] ** 2 == pytest.approx(constant, rel=1e-2)


def test_newton_reports_failures():
    cases = [
        (lambda x: x**3 - 2 * x + 2, lambda x: 3 * x**2 - 2, 0.0),
        (lambda x: x * x + 1.0, lambda x: 2.0 * x, 0.5),
        (lambda x: x * x - 2.0, lambda x: 2.0 * x, 0.0),
        (lambda x: np.nan, lambda x: 1.0, 0.0),
    ]
    for y, dydx, x0 in cases:
        with pytest.raises(SolverDidNotConverge):
            newton_1d(y, dydx, x0)


def test_hardening_spring_derivatives():
    spring = HardeningSpring(k=1.3, c=0.7)
    h, e, f = 1e-6, spring.energy, spring.force
    for x in np.random.default_rng(11).uniform(-2, 2, size=10):
        de = (e(x + h) - e(x - h)) / (2 * h)
        df = (f(x + h) - f(x - h)) / (2 * h)
        assert -spring.force(x) == pytest.approx(de, rel=1e-5)
        assert spring.stiffness(x) == pytest.approx(-df, rel=1e-5)
        assert spring.secant_stiffness(x) * x == pytest.approx(
            -spring.force(x), rel=1e-12
        )
    assert spring.energy(0.0) == 0.0 and spring.force(0.0) == 0.0


def test_spring_equilibrium_matches_cubic_root():
    spring = HardeningSpring(k=1.0, c=1.0)
    for load, most in [(0.5, 6), (3.0, 8), (-3.0, 8)]:
        x, n = spring_equilibrium(spring, load)
        roots = np.roots([spring.c, 0.0, spring.k, -load])
        exact = roots[np.isreal(roots)].real[0]
        assert x == pytest.approx(exact, rel=1e-10)
        assert abs(spring.force(x) + load) < 1e-10
        assert n <= most


def test_picard_rate_and_divergence():
    spring = HardeningSpring(k=1.0, c=1.0)
    trace = []
    xs, _ = picard_1d(spring.secant_stiffness, 0.5, 0.0, tol=1e-13, trace=trace)
    e = np.array(trace[5:12]) - xs
    rate = -2 * xs**2 / (1 + xs**2)
    assert e[1:] / e[:-1] == pytest.approx(rate, rel=1e-2)
    with pytest.raises(SolverDidNotConverge):
        picard_1d(spring.secant_stiffness, 3.0, 0.0)


from numsim.newton import (
    HardeningSpringNetwork,
    hanging_chain,
    newton,
    newton_backward_euler_step,
    static_equilibrium,
)


def test_newton_solves_a_linear_system_in_one_step():
    rng = np.random.default_rng(5)
    A = rng.normal(size=(6, 6)) + 6 * np.eye(6)
    b, x0 = rng.normal(size=6), rng.normal(size=6)
    x, n = newton(lambda x: A @ x - b, lambda x: A, x0)
    assert n == 1
    assert np.allclose(A @ x, b, atol=1e-12)


def test_newton_converges_quadratically_in_two_unknowns():
    def residual(x):
        return np.array([x[0] ** 2 + x[1] ** 2 - 4, x[0] - x[1]])

    def jacobian(x):
        return np.array([[2 * x[0], 2 * x[1]], [1.0, -1.0]])

    trace = []
    x, _ = newton(residual, jacobian, [2.0, 1.0], tol=1e-14, trace=trace)
    assert np.allclose(x, np.sqrt(2.0), rtol=1e-15)
    assert trace[1][0] == pytest.approx(trace[1][1], rel=1e-15)
    e = [np.linalg.norm(t - np.sqrt(2.0)) for t in trace]
    assert e[4] / e[3] ** 2 == pytest.approx(0.25, rel=1e-3)


def test_newton_reports_failures_in_vectors():
    def no_root(x):
        return np.array([x[0] ** 2 + 1.0, x[1]])

    def no_root_jacobian(x):
        return np.diag([2.0 * x[0], 1.0])

    cases = [
        (lambda x: x - 1.0, lambda x: np.zeros((2, 2))),
        (lambda x: np.full(2, np.nan), lambda x: np.eye(2)),
        (no_root, no_root_jacobian),
    ]
    for residual, jacobian in cases:
        with pytest.raises(SolverDidNotConverge):
            newton(residual, jacobian, [0.5, 0.5])


def central_differences(fun, x, h=1e-6):
    columns = []
    for k in range(len(x)):
        step = np.zeros(len(x))
        step[k] = h
        columns.append((fun(x + step) - fun(x - step)) / (2 * h))
    return np.array(columns).T


def test_spring_network_derivatives():
    rng = np.random.default_rng(13)
    edges = [(-1, 0), (0, 1), (1, 2), (2, 0), (2, -1)]
    net = HardeningSpringNetwork(
        rng.uniform(0.5, 2.0, 6), edges, k=1.5, c=0.8, anchor=(0.2, -0.1)
    )
    x, v = rng.normal(size=6), np.zeros(6)
    grad = central_differences(net.energy, x)
    jac = central_differences(lambda y: net.forces(y, v), x)
    assert np.allclose(-net.forces(x, v), grad, rtol=1e-5, atol=1e-7)
    H = -net.force_jacobian(x)
    assert np.allclose(H, -jac, rtol=1e-5, atol=1e-7)
    assert np.allclose(H, H.T)
    assert np.linalg.eigvalsh(H).min() > -1e-10


def test_hanging_chain_static_equilibrium():
    chain = hanging_chain(n=4, k=10.0, c=40.0, particle_mass=0.25)
    guess = np.array([[0.3 * (a + 1), -0.3 * (a + 1)] for a in range(4)]).ravel()
    x, n = static_equilibrium(chain, guess)
    assert n <= 6
    assert np.linalg.norm(chain.forces(x, 0 * x)) < 1e-10
    p = x.reshape(-1, 2)
    assert np.allclose(p[:, 0], 0.0, atol=1e-12)
    lengths = -np.diff(np.concatenate([[0.0], p[:, 1]]))
    tension = (10.0 + 40.0 * lengths**2) * lengths
    below = np.array([4, 3, 2, 1])
    assert np.allclose(tension, 0.25 * 9.8 * below, rtol=1e-10)
    linear = hanging_chain(c=0.0)
    _, n = static_equilibrium(linear, guess)
    assert n == 1


def kicked_chain(c=40.0):
    chain = hanging_chain(c=c)
    guess = np.array([[0.3 * (a + 1), -0.3 * (a + 1)] for a in range(4)]).ravel()
    x, _ = static_equilibrium(chain, guess)
    return chain, x, np.tile([3.0, 0.0], 4)


def test_one_newton_iteration_is_linearized_backward_euler():
    chain, x, v = kicked_chain()
    dt, M = 1 / 30, np.diag(chain.mass)
    dfdx = chain.force_jacobian(x)
    C = 0.1 * M - 0.01 * dfdx
    A = M + dt * C - dt**2 * dfdx
    b = dt**2 * chain.forces(x, v) + dt * M @ v
    linearized = np.linalg.solve(A, b)
    trace = []
    newton_backward_euler_step(chain, x, v, dt, damping=C, trace=trace)
    assert np.allclose(trace[1], linearized, rtol=1e-12, atol=1e-14)
    assert len(trace) > 2

    chain, x, v = kicked_chain(c=0.0)
    trace = []
    newton_backward_euler_step(chain, x, v, dt, trace=trace)
    assert len(trace) == 2


def test_backward_euler_step_solves_the_implicit_equations():
    rng = np.random.default_rng(17)
    edges = [(0, 1), (1, 2), (2, 0), (2, 3)]
    net = HardeningSpringNetwork(
        rng.uniform(0.5, 2.0, 8), edges, k=5.0, c=20.0, gravity=(0, 0)
    )
    x, v = rng.normal(size=8), rng.normal(size=8)
    dt = 0.05
    x1, v1 = newton_backward_euler_step(net, x, v, dt, tol=1e-12)
    assert np.allclose(x1, x + dt * v1, atol=1e-14)
    lhs = net.mass * (v1 - v)
    assert np.allclose(lhs, dt * net.forces(x1, v1), atol=1e-10)
    for axis in (0, 1):
        p0 = (net.mass * v)[axis::2].sum()
        assert (net.mass * v1)[axis::2].sum() == pytest.approx(p0)


def one_iteration_errors(chain, x, v, dt):
    trace = []
    newton_backward_euler_step(chain, x, v, dt, tol=1e-14, trace=trace)
    M = chain.mass
    dx = trace[1]
    f = chain.forces(x + dx, dx / dt)
    r = M * dx - dt * M * v - dt**2 * f
    return np.linalg.norm(r), np.linalg.norm(dx - trace[-1])


def test_one_iteration_error_is_fourth_order():
    chain, x, v = kicked_chain()
    small = one_iteration_errors(chain, x, v, 1e-3)
    large = one_iteration_errors(chain, x, v, 1e-2)
    slopes = np.log10(np.array(large) / np.array(small))
    assert np.all(np.abs(slopes - 4.0) < 0.15)
