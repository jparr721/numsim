import numpy as np

from numsim import particles as pt


def fd_jacobian(fun, x, h=1e-6):
    cols = []
    for k in range(len(x)):
        e = np.zeros_like(x)
        e[k] = h
        cols.append((np.asarray(fun(x + e)) - np.asarray(fun(x - e))) / (2 * h))
    return np.stack(cols, axis=-1)


def test_lumped_mass_and_gravity():
    mass = pt.lumped_mass([1.0, 2.0, 3.0])
    assert np.allclose(mass, [1, 1, 2, 2, 3, 3])
    grav = pt.Gravity(mass, g=(0.0, -1.0))
    x = np.zeros(6)
    f = grav.forces(x, x)
    assert np.allclose(f, [0, -1, 0, -2, 0, -3])
    assert np.allclose(grav.force_jacobian(x), 0.0)


def swirl(p):
    r2 = np.sum(p * p, axis=1, keepdims=True)
    return np.stack([-p[:, 1], p[:, 0]], axis=1) - r2 * p


def test_force_field_jacobian():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(8)
    mass = pt.lumped_mass(np.ones(4))
    b = np.array([[1.0, 2.0], [-3.0, 0.5]])
    linear = pt.ForceField(mass, lambda p: p @ b.T)
    want = np.kron(np.eye(4), b)
    assert np.allclose(linear.force_jacobian(x), want)
    field = pt.ForceField(mass, swirl)
    jac = field.force_jacobian(x)
    rot = np.array([[0.0, -1.0], [1.0, 0.0]])
    for i, p in enumerate(x.reshape(-1, 2)):
        block = rot - (p @ p) * np.eye(2) - 2 * np.outer(p, p)
        got = jac[2 * i : 2 * i + 2, 2 * i : 2 * i + 2]
        assert np.allclose(got, block, rtol=1e-5, atol=1e-8)
    fd = fd_jacobian(lambda y: field.forces(y, y), x)
    assert np.allclose(jac, fd, rtol=1e-5, atol=1e-8)


def test_explicit_step_matches_matrix_form():
    rng = np.random.default_rng(1)
    x, v = rng.standard_normal(6), rng.standard_normal(6)
    mass = pt.lumped_mass([1.0, 2.0, 0.5])
    field = pt.ForceField(mass, swirl)
    dt = 0.01
    m = np.diag(mass)
    f = field.forces(x, v)
    want = np.linalg.solve(m, dt**2 * f + dt * m @ v + m @ x)
    x1, v1 = pt.symplectic_euler_step(field, x, v, dt)
    assert np.allclose(x1, want)
    assert np.allclose(v1, (x1 - x) / dt)


def test_symplectic_euler_is_verlet():
    rng = np.random.default_rng(2)
    x0, v0 = rng.standard_normal(4), rng.standard_normal(4)
    mass = pt.lumped_mass([1.0, 3.0])
    field = pt.ForceField(mass, swirl)
    dt = 0.05
    x1, v1 = pt.symplectic_euler_step(field, x0, v0, dt)
    x2, _ = pt.symplectic_euler_step(field, x1, v1, dt)
    acc = field.forces(x1, v1) / mass
    assert np.allclose(x2, 2 * x1 - x0 + dt**2 * acc)


def test_free_fall_error():
    mass = pt.lumped_mass([2.0])
    grav = pt.Gravity(mass, g=(0.0, -9.8))
    dt, steps = 0.01, 50
    t = dt * steps
    exact = 0.5 * -9.8 * t**2
    for symplectic, sign in [(True, 1.0), (False, -1.0)]:
        x, v = np.zeros(2), np.zeros(2)
        for _ in range(steps):
            x, v = pt.forward_euler_step(grav, x, v, dt, symplectic=symplectic)
        assert np.isclose(v[1], -9.8 * t)
        err = x[1] - exact
        assert np.isclose(err, sign * -9.8 * dt * t / 2)


def anchor_energy(mass, k, x, v):
    return pt.kinetic_energy(mass, v) + 0.5 * k * np.dot(x, x)


def run_anchor(hw, symplectic, steps):
    mass = pt.lumped_mass([1.0])
    spring = pt.ForceField(mass, lambda p: -p)
    x, v = np.array([1.0, 0.0]), np.zeros(2)
    energies, qs = [], []
    for _ in range(steps):
        energies.append(anchor_energy(mass, 1.0, x, v))
        qs.append(v @ v + x @ x - hw * (x @ v))
        x, v = pt.forward_euler_step(spring, x, v, hw, symplectic=symplectic)
    return np.array(energies), np.array(qs)


def test_explicit_stability():
    e, _ = run_anchor(0.1, symplectic=False, steps=20)
    assert np.allclose(e[1:] / e[:-1], 1.01)
    e, q = run_anchor(1.9, symplectic=True, steps=2000)
    assert np.allclose(q, q[0])
    assert e.max() / e[0] <= 20.0 * (1 + 1e-9)
    e, _ = run_anchor(2.1, symplectic=True, steps=100)
    assert e[-1] / e[0] > 1e6


def test_damping_removes_energy():
    mass = pt.lumped_mass([1.0, 2.0])
    still = pt.Gravity(mass, g=(0.0, 0.0))
    x = np.zeros(4)
    v = np.array([1.0, -2.0, 0.5, 3.0])
    alpha, dt = 0.1, 0.01
    damping = alpha * np.diag(mass)
    _, v1 = pt.symplectic_euler_step(still, x, v, dt, damping=damping)
    assert np.allclose(v1, (1 - alpha * dt) * v)
    ke0 = pt.kinetic_energy(mass, v)
    assert pt.kinetic_energy(mass, v1) < ke0


def test_backward_euler_matches_position_form():
    rng = np.random.default_rng(3)
    x, v = rng.standard_normal(6), rng.standard_normal(6)
    mass = pt.lumped_mass([1.0, 2.0, 0.5])
    field = pt.ForceField(mass, swirl)
    dt = 0.1
    m = np.diag(mass)
    f, k = field.forces(x, v), field.force_jacobian(x)
    a = m - dt**2 * k
    b_short = dt**2 * (f - k @ x) + dt * m @ v
    want = np.linalg.solve(a, b_short + m @ x)
    x1, v1 = pt.backward_euler_step(field, x, v, dt)
    assert np.allclose(x1, want)
    assert np.allclose(v1, (x1 - x) / dt)
    wrong = np.linalg.solve(a, b_short)
    assert not np.allclose(wrong, want)


def test_backward_euler_velocity_form():
    rng = np.random.default_rng(4)
    x, v = rng.standard_normal(6), rng.standard_normal(6)
    mass = pt.lumped_mass([1.0, 2.0, 0.5])
    field = pt.ForceField(mass, swirl)
    dt = 0.05
    r = rng.standard_normal((6, 6))
    damping = r @ r.T
    m = np.diag(mass)
    f, k = field.forces(x, v), field.force_jacobian(x)
    a = m + dt * damping - dt**2 * k
    rhs = dt * (f + dt * k @ v - damping @ v)
    v_want = v + np.linalg.solve(a, rhs)
    x1, v1 = pt.backward_euler_step(field, x, v, dt, damping=damping)
    assert np.allclose(v1, v_want)
    assert np.allclose(x1, x + dt * v_want)


def test_backward_euler_constant_force_is_symplectic():
    mass = pt.lumped_mass([2.0, 0.5])
    grav = pt.Gravity(mass)
    x = np.array([0.0, 1.0, 2.0, 3.0])
    v = np.array([1.0, 0.0, -1.0, 2.0])
    want = pt.symplectic_euler_step(grav, x, v, 0.1)
    got = pt.backward_euler_step(grav, x, v, 0.1)
    assert np.allclose(got[0], want[0])
    assert np.allclose(got[1], want[1])


def test_backward_euler_damps_anchor():
    mass = pt.lumped_mass([1.0])
    spring = pt.ForceField(mass, lambda p: -p)
    for hw in [0.1, 1.0, 10.0]:
        x, v = np.array([1.0, 0.5]), np.array([0.0, 2.0])
        for _ in range(5):
            e0 = anchor_energy(mass, 1.0, x, v)
            x1, v1 = pt.backward_euler_step(spring, x, v, hw)
            e1 = anchor_energy(mass, 1.0, x1, v1)
            want = e0 / (1 + hw**2)
            assert np.isclose(e1, want, rtol=1e-6, atol=0)
            assert np.allclose(x1, x + hw * v1)
            assert np.allclose(v1 - v, hw * spring.forces(x1, v1))
            x, v = x1, v1


def test_backward_euler_damping_slows_rigid_motion():
    mass = pt.lumped_mass([1.0, 2.0])
    still = pt.Gravity(mass, g=(0.0, 0.0))
    x = np.zeros(4)
    v = np.array([1.0, -2.0, 0.5, 3.0])
    alpha, dt = 0.1, 0.1
    damping = alpha * np.diag(mass)
    _, v1 = pt.backward_euler_step(still, x, v, dt, damping=damping)
    assert np.allclose(v1, v / (1 + alpha * dt))


def be_residual(system, x, v, dt, dx):
    f_new = system.forces(x + dx, dx / dt)
    return system.mass * (dx - dt * v) - dt**2 * f_new


def test_one_newton_step_residual_order():
    rng = np.random.default_rng(5)
    x, v = rng.standard_normal(6), rng.standard_normal(6)
    field = pt.ForceField(pt.lumped_mass(np.ones(3)), swirl)
    sizes = []
    for dt in [0.02, 0.01]:
        x1, _ = pt.backward_euler_step(field, x, v, dt)
        g = be_residual(field, x, v, dt, x1 - x)
        sizes.append(np.linalg.norm(g))
    assert 12.0 < sizes[0] / sizes[1] < 20.0


def harden(p, k=1.0, c=100.0):
    return -(k + c * np.sum(p * p, axis=1, keepdims=True)) * p


def harden_energy(x, v, k=1.0, c=100.0):
    r2 = x @ x
    return 0.5 * v @ v + 0.5 * k * r2 + 0.25 * c * r2**2


def converged_backward_euler(system, x, v, dt, steps=60):
    dx = dt * v
    for _ in range(steps):
        g = be_residual(system, x, v, dt, dx)
        jac = np.diag(system.mass) - dt**2 * system.force_jacobian(x + dx)
        dx = dx - np.linalg.solve(jac, g)
    return x + dx, dx / dt


def test_one_newton_step_can_add_energy():
    spring = pt.ForceField(pt.lumped_mass([1.0]), harden)
    x, v = np.zeros(2), np.array([3.0, 0.0])
    e0 = harden_energy(x, v)
    x1, v1 = pt.backward_euler_step(spring, x, v, 0.5)
    assert harden_energy(x1, v1) > 10.0 * e0
    x2, v2 = converged_backward_euler(spring, x, v, 0.5)
    g = be_residual(spring, x, v, 0.5, x2 - x)
    assert np.linalg.norm(g) < 1e-9
    assert harden_energy(x2, v2) < e0


class PinFirstParticle:
    def filtered_solve(self, A, b):
        dx = np.zeros_like(b)
        dx[2:] = np.linalg.solve(A[2:, 2:], b[2:])
        return dx


def test_backward_euler_uses_constraints():
    rng = np.random.default_rng(6)
    x, v = rng.standard_normal(6), rng.standard_normal(6)
    field = pt.ForceField(pt.lumped_mass(np.ones(3)), swirl)
    x1, v1 = pt.backward_euler_step(field, x, v, 0.1, constraints=PinFirstParticle())
    assert np.allclose(x1[:2], x[:2])
    assert np.allclose(v1[:2], 0.0)
    assert not np.allclose(x1[2:], x[2:])


class QuarticLink:
    def __init__(self, rest_length, c=1.0):
        self.rest, self.c = rest_length, c

    def _stretch(self, xe):
        u = xe[2:] - xe[:2]
        return u, u @ u / self.rest**2 - 1

    def psi(self, xe):
        _, strain = self._stretch(xe)
        return 0.25 * self.c * strain**2

    def gradient(self, xe):
        u, strain = self._stretch(xe)
        g = self.c / self.rest**2 * strain * u
        return np.concatenate([-g, g])

    def hessian(self, xe):
        u, strain = self._stretch(xe)
        l2 = self.rest**2
        b = self.c / l2 * (strain * np.eye(2) + 2 * np.outer(u, u) / l2)
        return np.block([[b, -b], [-b, b]])


def test_quartic_link_derivatives():
    rng = np.random.default_rng(7)
    link = QuarticLink(rest_length=0.8, c=3.0)
    for _ in range(3):
        xe = rng.standard_normal(4)
        grad = fd_jacobian(link.psi, xe)
        assert np.allclose(link.gradient(xe), grad, rtol=1e-5, atol=1e-8)
        hess = fd_jacobian(link.gradient, xe)
        assert np.allclose(link.hessian(xe), hess, rtol=1e-5, atol=1e-8)


SQUARE = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
SQUARE_LINKS = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]


def square_system(project=False, c=2.0):
    p = SQUARE.reshape(-1, 2)
    elements = []
    for i, j in SQUARE_LINKS:
        rest = np.linalg.norm(p[j] - p[i])
        elements.append(((i, j), rest, QuarticLink(rest, c)))
    mass = pt.lumped_mass([1.0, 2.0, 1.5, 0.5])
    return pt.EnergySystem(mass, elements, project=project)


def test_element_dofs():
    assert np.array_equal(pt.element_dofs([3, 1]), [6, 7, 2, 3])
    want = [0, 1, 2, 6, 7, 8]
    assert np.array_equal(pt.element_dofs([0, 2], dim=3), want)


def test_energy_system_derivatives():
    rng = np.random.default_rng(8)
    system = square_system()
    x = SQUARE + 0.3 * rng.standard_normal(8)
    f = system.forces(x, np.zeros(8))
    grad = fd_jacobian(system.energy, x)
    assert np.allclose(f, -grad, rtol=1e-5, atol=1e-8)
    jac = system.force_jacobian(x)
    fd = fd_jacobian(lambda y: system.forces(y, y), x)
    assert np.allclose(jac, fd, rtol=1e-5, atol=1e-8)
    assert np.allclose(jac, jac.T)


def test_energy_system_rest_state():
    system = square_system()
    assert abs(system.energy(SQUARE)) < 1e-20
    assert np.allclose(system.forces(SQUARE, SQUARE), 0.0)
    assert np.linalg.norm(system.force_jacobian(SQUARE)) > 1.0


def test_energy_system_translation_and_momentum():
    rng = np.random.default_rng(9)
    system = square_system()
    x = SQUARE + 0.3 * rng.standard_normal(8)
    v = rng.standard_normal(8)
    f, jac = system.forces(x, v), system.force_jacobian(x)
    for tau in (np.tile([1.0, 0.0], 4), np.tile([0.0, 1.0], 4)):
        assert abs(tau @ f) < 1e-12
        assert np.allclose(jac @ tau, 0.0, atol=1e-12)
        e0 = system.energy(x)
        assert np.isclose(system.energy(x + 0.7 * tau), e0)
        p0 = tau @ (system.mass * v)
        steps = (pt.symplectic_euler_step, pt.backward_euler_step)
        for step in steps:
            _, v1 = step(system, x, v, 0.05)
            assert np.isclose(tau @ (system.mass * v1), p0)


def bar_energy(n, stretch, use_measure):
    rest = np.linspace(0.0, 1.0, n + 1)
    x = np.zeros(2 * (n + 1))
    x[0::2] = stretch * rest
    a = 1.0 / n if use_measure else 1.0
    elements = [((i, i + 1), a, QuarticLink(1.0 / n)) for i in range(n)]
    system = pt.EnergySystem(np.ones(len(x)), elements)
    return system.energy(x)


def test_rest_measure_makes_energy_mesh_free():
    one = bar_energy(1, 1.5, use_measure=True)
    for n in (2, 4, 8):
        assert np.isclose(bar_energy(n, 1.5, True), one)
        assert np.isclose(bar_energy(n, 1.5, False), n * one)


def test_projection_clamps_only_the_jacobian():
    x = np.array([0.0, 0.0, 0.8, 0.0])
    elements = [((0, 1), 1.0, QuarticLink(1.0))]
    mass = np.ones(4)
    raw = pt.EnergySystem(mass, elements)
    clamped = pt.EnergySystem(mass, elements, project=True)
    lam = np.linalg.eigvalsh(raw.force_jacobian(x))
    assert np.allclose(lam, [-2 * 0.92, 0.0, 0.0, 2 * 0.36])
    k = clamped.force_jacobian(x)
    lam = np.linalg.eigvalsh(k)
    assert np.allclose(lam, [-2 * 0.92, 0.0, 0.0, 0.0])
    f = clamped.forces(x, x)
    assert np.allclose(f, raw.forces(x, x))
    assert np.allclose(k @ np.tile([1.0, 0.0], 2), 0.0)


def test_zero_length_spring_derivatives():
    rng = np.random.default_rng(10)
    spring = pt.ZeroLengthSpring(k=2.5)
    rest = np.array([0.3, -0.2, 0.3, -0.2])
    for xe in (rng.standard_normal(4), rng.standard_normal(6), rest):
        grad = fd_jacobian(spring.psi, xe)
        assert np.allclose(spring.gradient(xe), grad, rtol=1e-5, atol=1e-8)
        hess = fd_jacobian(spring.gradient, xe)
        assert np.allclose(spring.hessian(xe), hess, rtol=1e-5, atol=1e-8)
    assert spring.psi(rest) == 0.0
    assert np.all(spring.gradient(rest) == 0.0)


def test_zero_length_spring_closed_forms():
    k, a = 3.0, 0.5
    p0, p1 = np.array([0.2, -0.4]), np.array([1.1, 0.3])
    xe = np.concatenate([p0, p1])
    spring = pt.ZeroLengthSpring(k)
    want = -k * np.concatenate([p1 - p0, p0 - p1])
    assert np.allclose(spring.gradient(xe), want)
    hess = k * np.array([[1, 0, -1, 0], [0, 1, 0, -1], [-1, 0, 1, 0], [0, -1, 0, 1]])
    assert np.array_equal(spring.hessian(xe), hess)
    system = pt.EnergySystem(np.ones(4), [((0, 1), a, spring)])
    f = system.forces(xe, np.zeros(4))
    want = a * k * np.concatenate([p1 - p0, p0 - p1])
    assert np.allclose(f, want)
    assert f[:2] @ (p1 - p0) > 0.0
    pinned = system.forces(np.concatenate([[0.0, 0.0], p1]), np.zeros(4))
    assert np.allclose(pinned[2:], -a * k * p1)


def test_zero_length_spring_spectrum():
    rng = np.random.default_rng(11)
    k, a = 2.0, 0.7
    spring = pt.ZeroLengthSpring(k)
    elements = [((0, 1), a, spring)]
    raw = pt.EnergySystem(np.ones(4), elements)
    clamped = pt.EnergySystem(np.ones(4), elements, project=True)
    for _ in range(3):
        x = 3.0 * rng.standard_normal(4)
        lam = np.linalg.eigvalsh(spring.hessian(x))
        assert np.allclose(lam, [0.0, 0.0, 2 * k, 2 * k])
        jac = raw.force_jacobian(x)
        assert np.allclose(jac, -a * spring.hessian(x))
        assert np.allclose(clamped.force_jacobian(x), jac)


def test_zero_length_spring_frequency():
    k, a, m0, m1 = 4.0, 0.5, 1.0, 3.0
    mass = pt.lumped_mass([m0, m1])
    spring = pt.ZeroLengthSpring(k)
    system = pt.EnergySystem(mass, [((0, 1), a, spring)])
    jac = system.force_jacobian(np.zeros(4))
    w2 = np.sort(np.linalg.eigvals(-jac / mass[:, None]).real)
    omega2 = a * k * (1 / m0 + 1 / m1)
    assert np.allclose(w2, [0.0, 0.0, omega2, omega2])
    stretch = []
    for factor in (0.95, 1.05):
        dt = factor * 2 / np.sqrt(omega2)
        x, v = np.array([0.0, 0.0, 1.0, 0.0]), np.zeros(4)
        for _ in range(100):
            x, v = pt.symplectic_euler_step(system, x, v, dt)
        stretch.append(abs(x[2] - x[0]))
    assert stretch[0] < 10.0 and stretch[1] > 1e10


def test_zero_length_spring_backward_euler_is_exact():
    k, a, m, dt = 4.0, 0.5, 2.0, 0.3
    mass = pt.lumped_mass([m, m])
    spring = pt.ZeroLengthSpring(k)
    system = pt.EnergySystem(mass, [((0, 1), a, spring)])
    x = np.array([0.0, 0.0, 1.0, 0.5])
    v = np.array([0.3, -0.2, -0.3, 0.2])
    x1, v1 = pt.backward_euler_step(system, x, v, dt)
    g = be_residual(system, x, v, dt, x1 - x)
    assert np.allclose(g, 0.0, atol=1e-12)
    x2, v2 = converged_backward_euler(system, x, v, dt)
    assert np.allclose(x1, x2) and np.allclose(v1, v2)

    def energy(y, w):
        return pt.kinetic_energy(mass, w) + system.energy(y)

    omega2 = 2 * a * k / m
    want = energy(x, v) / (1 + dt**2 * omega2)
    assert np.isclose(energy(x1, v1), want)


def test_rest_length_spring_derivatives():
    rng = np.random.default_rng(12)
    spring = pt.RestLengthSpring(k=2.5, rest_length=1.2)
    stretched = np.array([0.1, -0.3, 1.7, 0.4])
    compressed = np.array([0.1, -0.3, 0.5, 0.0])
    for xe in (rng.standard_normal(4), rng.standard_normal(6), stretched, compressed):
        grad = fd_jacobian(spring.psi, xe)
        assert np.allclose(spring.gradient(xe), grad, rtol=1e-5, atol=1e-8)
        hess = fd_jacobian(spring.gradient, xe)
        assert np.allclose(spring.hessian(xe), hess, rtol=1e-5, atol=1e-8)
    rest = np.array([0.0, 0.0, 0.72, 0.96])
    assert np.isclose(spring.psi(rest), 0.0)
    assert np.allclose(spring.gradient(rest), 0.0)


def test_rest_length_spring_entries():
    k, rest = 3.0, 1.5
    p0, p1 = np.array([0.2, -0.4]), np.array([1.1, 0.3])
    xe = np.concatenate([p0, p1])
    u = p1 - p0
    ell = np.linalg.norm(u)
    ux, uy = u / ell
    spring = pt.RestLengthSpring(k, rest)
    grad = spring.gradient(xe)
    assert np.isclose(grad[0], -k * (ell - rest) * u[0] / ell)
    hess = spring.hessian(xe)
    r = 1.0 - rest / ell
    assert np.isclose(hess[0, 0], k * (ux**2 + r * (1 - ux**2)))
    assert np.isclose(hess[1, 1], k * (uy**2 + r * (1 - uy**2)))
    assert np.isclose(hess[0, 1], k * rest / ell * ux * uy)
    assert not np.isclose(hess[0, 1], 0.0)
    assert np.allclose(hess[:2, 2:], -hess[:2, :2])
    assert np.allclose(hess[2:, :2], -hess[:2, :2])
    assert np.allclose(hess[2:, 2:], hess[:2, :2])


def test_rest_length_spring_forces_and_zero_limit():
    k, a, rest = 2.0, 0.5, 1.0
    spring = pt.RestLengthSpring(k, rest)
    system = pt.EnergySystem(np.ones(4), [((0, 1), a, spring)])
    for ell, sign in ((1.6, 1.0), (0.4, -1.0)):
        x = np.array([0.0, 0.0, 0.6 * ell, 0.8 * ell])
        f = system.forces(x, np.zeros(4))
        want = a * k * (ell - rest) * np.array([0.6, 0.8])
        assert np.allclose(f, np.concatenate([want, -want]))
        assert sign * (f[:2] @ x[2:]) > 0.0
    xe = np.array([0.2, -0.4, 1.1, 0.3])
    zero = pt.ZeroLengthSpring(k)
    flat = pt.RestLengthSpring(k, 0.0)
    assert np.isclose(flat.psi(xe), zero.psi(xe))
    assert np.allclose(flat.gradient(xe), zero.gradient(xe))
    assert np.allclose(flat.hessian(xe), zero.hessian(xe))


def test_rest_length_spring_spectrum():
    k, rest = 2.0, 1.0
    spring = pt.RestLengthSpring(k, rest)
    for direction in ([0.6, 0.8], [0.48, 0.6, 0.64]):
        d = len(direction)
        for ell in (0.5, 1.0, 2.0):
            p0 = np.full(d, 0.3)
            p1 = p0 + ell * np.array(direction)
            lam = np.linalg.eigvalsh(spring.hessian(np.concatenate([p0, p1])))
            across = 2 * k * (1 - rest / ell)
            want = [0.0] * d + [across] * (d - 1) + [2 * k]
            assert np.allclose(lam, np.sort(want))


def test_compressed_spring_needs_projection():
    k, a, m, rest = 10.0, 1.0, 1.0, 1.0
    mass = pt.lumped_mass([m, m])
    elements = [((0, 1), a, pt.RestLengthSpring(k, rest))]
    raw = pt.EnergySystem(mass, elements)
    clamped = pt.EnergySystem(mass, elements, project=True)
    x = np.array([0.0, 0.0, 0.5, 0.0])
    kappa = 2 * a * k / m * (rest / 0.5 - 1)
    jac = raw.force_jacobian(x)
    assert np.isclose(np.linalg.eigvalsh(jac).max(), kappa * m)
    for factor, sign in ((0.9, 1.0), (1.1, -1.0)):
        dt = factor / np.sqrt(kappa)
        a_raw = np.diag(mass) - dt**2 * jac
        assert sign * np.linalg.eigvalsh(a_raw).min() > 0.0
        a_proj = np.diag(mass) - dt**2 * clamped.force_jacobian(x)
        assert np.linalg.eigvalsh(a_proj).min() > 0.0
    b_plus = k * np.diag([1.0, 0.0])
    want = -a * np.block([[b_plus, -b_plus], [-b_plus, b_plus]])
    assert np.allclose(clamped.force_jacobian(x), want)
    y = np.array([0.0, 0.0, 1.3, 0.4])
    assert np.allclose(clamped.force_jacobian(y), raw.force_jacobian(y))


def vertex_edge_energy(x, abar, mu, eps):
    x0, x1, x2 = x[0:2], x[2:4], x[4:6]
    t = x0 - x1 + abar * (x1 - x2)
    return 0.5 * mu * (np.linalg.norm(t) - eps) ** 2


def test_vertex_edge_spring_chain_rule():
    rng = np.random.default_rng(13)
    mu, eps, abar = 7.0, 0.4, 0.3
    spring = pt.RestLengthSpring(k=mu, rest_length=eps)
    eye, zero = np.eye(2), np.zeros((2, 2))
    jac = np.block([[zero, (1 - abar) * eye, abar * eye], [eye, zero, zero]])
    for _ in range(3):
        x = rng.standard_normal(6)
        xe = jac @ x
        grad = jac.T @ spring.gradient(xe)
        energy = lambda y: vertex_edge_energy(y, abar, mu, eps)
        assert np.allclose(grad, fd_jacobian(energy, x), rtol=1e-5, atol=1e-7)
        g = grad[0:2]
        assert np.allclose(grad[2:4], (abar - 1) * g)
        assert np.allclose(grad[4:6], -abar * g)
        hess = jac.T @ spring.hessian(xe) @ jac
        fd = fd_jacobian(lambda y: jac.T @ spring.gradient(jac @ y), x)
        assert np.allclose(hess, fd, rtol=1e-5, atol=1e-7)


def test_linearized_step_stretches_spinning_spring():
    k, a, m, rest, dt, w = 10.0, 1.0, 1.0, 1.0, 0.1, 2.0
    mass = pt.lumped_mass([m, m])
    spring = pt.RestLengthSpring(k, rest)
    system = pt.EnergySystem(mass, [((0, 1), a, spring)])
    x = np.array([-rest / 2, 0.0, rest / 2, 0.0])
    v = np.array([0.0, -w, 0.0, w])

    def energy(y, z):
        return pt.kinetic_energy(mass, z) + system.energy(y)

    x1, v1 = pt.backward_euler_step(system, x, v, dt)
    assert np.allclose(x1, x + dt * v)
    ell = np.linalg.norm(x1[2:] - x1[:2])
    assert np.isclose(ell, np.hypot(rest, 2 * w * dt))
    assert energy(x1, v1) > energy(x, v)
    g = be_residual(system, x, v, dt, x1 - x)
    assert np.linalg.norm(g) > 1e-3
    x2, v2 = converged_backward_euler(system, x, v, dt)
    g = be_residual(system, x, v, dt, x2 - x)
    assert np.linalg.norm(g) < 1e-9
    assert energy(x2, v2) < energy(x, v)


import pytest


class MasslessPull:
    def forces(self, x, v):
        return -0.5 * x

    def force_jacobian(self, x):
        return -0.5 * np.eye(len(x))


def test_sum_system_adds_parts():
    rng = np.random.default_rng(14)
    mass = pt.lumped_mass([1.0, 2.0, 1.5])
    spring = pt.RestLengthSpring(3.0, 0.8)
    springs = pt.EnergySystem(mass, [((0, 1), 0.8, spring), ((1, 2), 0.8, spring)])
    parts = (springs, pt.Gravity(mass), MasslessPull())
    total = pt.SumSystem(*parts)
    x, v = rng.standard_normal(6), rng.standard_normal(6)
    want = sum(p.forces(x, v) for p in parts)
    assert np.allclose(total.forces(x, v), want)
    jac = sum(p.force_jacobian(x) for p in parts)
    assert np.allclose(total.force_jacobian(x), jac)
    fd = fd_jacobian(lambda y: total.forces(y, v), x)
    assert np.allclose(jac, fd, rtol=1e-5, atol=1e-7)
    assert np.allclose(total.mass, mass)
    with pytest.raises(ValueError):
        pt.SumSystem(springs, pt.Gravity(2.0 * mass))
    with pytest.raises(ValueError):
        pt.SumSystem(MasslessPull())


def test_anchor_springs():
    rng = np.random.default_rng(15)
    mass = pt.lumped_mass(np.ones(4))
    targets = np.array([[0.5, 1.0], [-1.0, 2.0]])
    anchors = pt.AnchorSprings(mass, [3, 1], targets, k=7.0)
    x, v = rng.standard_normal(8), np.zeros(8)
    grad = fd_jacobian(anchors.energy, x)
    assert np.allclose(-anchors.forces(x, v), grad, rtol=1e-5, atol=1e-8)
    fd = fd_jacobian(lambda y: anchors.forces(y, v), x)
    assert np.allclose(anchors.force_jacobian(x), fd, rtol=1e-5, atol=1e-8)
    assert np.allclose(anchors.forces(x, v)[[0, 1, 4, 5]], 0.0)
    p = x.reshape(-1, 2).copy()
    p[[3, 1]] = targets
    assert np.allclose(anchors.forces(p.ravel(), v), 0.0)


def test_zero_length_net_step_is_exact():
    mass = pt.lumped_mass([1.0, 2.0, 0.5])
    zero = pt.ZeroLengthSpring(4.0)
    springs = pt.EnergySystem(mass, [((0, 1), 1.0, zero), ((1, 2), 1.0, zero)])
    anchors = pt.AnchorSprings(mass, [0], [[0.0, 0.0]], k=50.0)
    system = pt.SumSystem(springs, anchors, pt.Gravity(mass))
    rng = np.random.default_rng(16)
    x, v = rng.standard_normal(6), rng.standard_normal(6)
    x1, v1 = pt.backward_euler_step(system, x, v, 0.5)
    g = be_residual(system, x, v, 0.5, x1 - x)
    assert np.linalg.norm(g) < 1e-10
    jac = system.force_jacobian(x)
    assert np.allclose(jac, system.force_jacobian(x1))
    df = system.forces(x1, v1) - system.forces(x, v)
    assert np.allclose(df, jac @ (x1 - x))


def test_spring_grid():
    points, edges = pt.spring_grid(4, 3, 0.5)
    assert points.shape == (12, 2)
    assert len(edges) == 3 * 3 + 4 * 2 + 2 * 3 * 2
    assert np.allclose(points[2 * 3 + 1], [1.0, 0.5])
    d = points[edges[:, 1]] - points[edges[:, 0]]
    lengths = np.round(np.linalg.norm(d, axis=1), 9)
    assert set(lengths) == {0.5, round(0.5 * np.sqrt(2), 9)}
    assert len({tuple(sorted(e)) for e in edges}) == len(edges)


def test_simulate_records_every_state():
    spring = pt.ForceField(pt.lumped_mass([1.0]), lambda p: -p)
    x, v = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    c = 0.3 * np.eye(2)
    xs, vs = pt.simulate(spring, x, v, 0.1, 5, damping=c)
    assert xs.shape == (6, 2) and vs.shape == (6, 2)
    assert np.allclose(xs[0], x) and np.allclose(vs[0], v)
    y, w = x, v
    for _ in range(5):
        y, w = pt.backward_euler_step(spring, y, w, 0.1, damping=c)
    assert np.allclose(xs[-1], y) and np.allclose(vs[-1], w)


def test_highest_frequency_of_one_spring():
    a, k, m0, m1 = 0.5, 6.0, 1.0, 3.0
    mass = pt.lumped_mass([m0, m1])
    system = pt.EnergySystem(mass, [((0, 1), a, pt.ZeroLengthSpring(k))])
    omega = pt.highest_frequency(system, np.zeros(4))
    assert np.isclose(omega**2, a * k * (1 / m0 + 1 / m1))


def test_hanging_sheet():
    system, x, edges = pt.hanging_sheet()
    v = np.zeros_like(x)
    springs, anchors, _ = system.systems
    assert np.allclose(springs.forces(x, v), 0.0)
    assert np.allclose(anchors.forces(x, v), 0.0)
    omega = pt.highest_frequency(system, x)
    dt = 1 / 30
    assert dt * omega > 2.0
    xs, _ = pt.simulate(system, x, v, dt, 60)
    assert np.all(np.isfinite(xs)) and np.abs(xs).max() < 3.0
    corners = anchors.dofs
    assert np.abs(xs[-1, corners] - x[corners]).max() < 0.05
    xe, _ = pt.simulate(system, x, v, dt, 20, step=pt.symplectic_euler_step)
    assert np.abs(xe[-1]).max() > 1e3
    xs, _ = pt.simulate(system, x, v, 1.9 / omega, 60, step=pt.symplectic_euler_step)
    assert np.abs(xs).max() < 3.0


def test_springs_cannot_see_inversion():
    rng = np.random.default_rng(17)
    x = rng.standard_normal(6)
    spring = pt.RestLengthSpring(3.0, 1.0)
    tri = [(0, 1), (1, 2), (2, 0)]
    system = pt.EnergySystem(np.ones(6), [(e, 1.0, spring) for e in tri])
    y = (x.reshape(-1, 2) * [1.0, -1.0]).ravel()
    assert np.isclose(system.energy(y), system.energy(x))
    area = pt.signed_triangle_areas(x, [[0, 1, 2]])
    flipped = pt.signed_triangle_areas(y, [[0, 1, 2]])
    assert np.allclose(flipped, -area)
    p = x.reshape(-1, 2)
    edges = np.column_stack([p[1] - p[0], p[2] - p[0]])
    assert np.isclose(area[0], 0.5 * np.linalg.det(edges))


def test_squished_triangle_stays_inverted():
    a, k, side = 2.0, 2.5, 2.0
    system, x = pt.spring_triangle(side, k)
    widths = np.linspace(0.5, 2.0, 301)
    flat = [system.energy(np.array([-w, 0, w, 0, 0, 0.0])) for w in widths]
    assert np.isclose(min(flat), a * k * side**2 / 6, rtol=1e-4)
    center = x.reshape(-1, 2).mean(axis=0)
    areas = []
    for speed in (2.0, 3.0):
        v = speed * np.array([0.0, 0.5, 0.0, 0.5, 0.0, -1.0])
        xs, _ = pt.simulate(system, x, v, 1 / 30, 240)
        end = pt.signed_triangle_areas(xs[-1], [[0, 1, 2]])
        areas.append(end[0])
        assert np.allclose(xs[-1].reshape(-1, 2).mean(axis=0), center)
    assert areas[0] > 1.5 and areas[1] < -1.5


def test_filter_blocks():
    c = pt.Constraints(6)
    c.constrain(0, [1.0, 0.0])
    p = np.array([1.0, 1.0]) / np.sqrt(2)
    c.constrain(1, p)
    c.pin(2)
    assert np.allclose(c.S[:2, :2], [[0, 0], [0, 1]])
    assert np.allclose(c.S[2:4, 2:4], [[0.5, -0.5], [-0.5, 0.5]])
    assert np.allclose(c.S[4:, 4:], 0.0)
    assert np.allclose(np.linalg.eigvalsh(c.S[2:4, 2:4]), [0, 1])
    assert np.allclose(c.S @ c.S, c.S) and np.allclose(c.S, c.S.T)
    assert np.allclose(c.z, 0.0)
    c.constrain(1, p, [0.3, -0.1])
    assert np.allclose(c.z[2:4], 0.1 * p * np.sqrt(2))


def random_spd(n, seed):
    b = np.random.default_rng(seed).standard_normal((n, n))
    return b @ b.T + n * np.eye(n)


def test_filtered_solve_meets_constraints():
    A, b = random_spd(8, 20), np.arange(8.0) - 3.0
    c = pt.Constraints(8)
    n = np.array([0.6, 0.8])
    c.constrain(1, n, 0.3 * n)
    c.pin(3, [0.1, -0.2])
    dx = c.filtered_solve(A, b)
    eye = np.eye(8)
    assert np.allclose((eye - c.S) @ dx, c.z)
    assert np.allclose(c.S @ (A @ dx - b), 0.0)
    w, basis = np.linalg.eigh(c.S)
    free, fixed = basis[:, w > 0.5], basis[:, w < 0.5].T
    y = np.linalg.solve(free.T @ A @ free, free.T @ (b - A @ c.z))
    assert np.allclose(dx, c.z + free @ y)
    k = len(fixed)
    kkt = np.block([[A, fixed.T], [fixed, np.zeros((k, k))]])
    rhs = np.concatenate([b, fixed @ c.z])
    sol = np.linalg.solve(kkt, rhs)
    assert np.allclose(sol[:8], dx)
    assert np.allclose(-fixed.T @ sol[8:], c.reaction)


def test_prefiltered_matrix_of_a_pin():
    A, b = random_spd(6, 21), np.ones(6)
    c = pt.Constraints(6)
    c.pin(0)
    S = c.S
    a_hat = S @ A @ S.T + np.eye(6) - S
    want = A.copy()
    want[:2, :] = 0.0
    want[:, :2] = 0.0
    want[:2, :2] = np.eye(2)
    assert np.allclose(a_hat, want)
    assert np.linalg.matrix_rank(S @ A @ S.T) == 4
    assert np.linalg.eigvalsh(a_hat).min() > 0.0
    dx = c.filtered_solve(A, b)
    stub = PinFirstParticle()
    assert np.allclose(dx, stub.filtered_solve(A, b))


def test_offset_in_b_alone_misses_neighbors():
    A, b = random_spd(6, 22), np.zeros(6)
    c = pt.Constraints(6)
    c.pin(0, [0.01, 0.0])
    dx = c.filtered_solve(A, b)
    edited = A.copy()
    edited[:2, :] = 0.0
    edited[:, :2] = 0.0
    edited[:2, :2] = np.eye(2)
    wrong = np.linalg.solve(edited, np.r_[0.01, 0.0, b[2:]])
    assert np.allclose(wrong[:2], dx[:2])
    miss = np.linalg.solve(A[2:, 2:], A[2:, :2] @ c.z[:2])
    assert np.allclose(wrong[2:] - dx[2:], miss)
    assert np.abs(miss).max() > 1e-4


def test_pins_hold_the_sheet():
    system, x, edges, corners = pt.free_sheet()
    anchored, _, _ = pt.hanging_sheet()
    pins = pt.Constraints(len(x))
    for i in corners:
        pins.pin(i)
    xs, vs = pt.simulate(system, x, 0 * x, 1 / 30, 90, constraints=pins)
    dofs = pt.element_dofs(corners)
    assert np.allclose(xs[:, dofs], x[dofs], atol=1e-12)
    assert np.allclose(vs[:, dofs], 0.0, atol=1e-10)
    assert xs[-1, 2 * 17 + 1] < x[2 * 17 + 1] - 0.05
    xa, _ = pt.simulate(anchored, x, 0 * x, 1 / 30, 90)
    assert np.abs(xa[:, dofs] - x[dofs]).max() > 5e-3
    assert pt.highest_frequency(anchored, x) > 180.0
    assert pt.highest_frequency(system, x) < 50.0


def test_contact_pushes_out_and_filters_velocity():
    gravity = pt.Gravity(pt.lumped_mass([1.0]))
    stepper = pt.KinematicStepper([pt.HalfPlane([0, 0], [0, 1])])
    x, v, dt = np.array([0.0, 0.5]), np.array([1.0, 0.0]), 1 / 30
    for _ in range(10):
        x, v = stepper(gravity, x, v, dt)
    assert stepper.contacts == {} and x[1] < -0.09
    depth = x[1]
    x1, v1 = stepper(gravity, x, v, dt)
    assert stepper.contacts == {0: 0}
    assert abs(x1[1]) < 1e-12 and abs(v1[1]) < 1e-12
    raw = (x1 - x) / dt
    assert np.isclose(raw[1], -depth / dt)
    assert np.isclose(v1[0], 1.0)


class Lift:
    mass = np.ones(2)

    def __init__(self, force=(0.0, 5.0)):
        self.force = np.asarray(force, float)

    def forces(self, x, v):
        return self.force.copy()

    def force_jacobian(self, x):
        return np.zeros((2, 2))


def test_contact_release_by_force():
    gravity = pt.Gravity(np.ones(2))
    stepper = pt.KinematicStepper([pt.HalfPlane([0, 0], [0, 1])])
    x, v, dt = np.array([0.0, -0.01]), np.array([0.0, -0.1]), 0.1
    for _ in range(3):
        x, v = stepper(gravity, x, v, dt)
        assert stepper.contacts == {0: 0}
        assert stepper.constraints.reaction[1] > 0.0
    assert np.allclose(x, 0.0) and v @ [0.0, 1.0] == 0.0
    x, v = stepper(Lift(), x, v, dt)
    assert stepper.contacts == {}
    assert np.allclose(x, 0.0) and np.allclose(v, 0.0)
    x, v = stepper(Lift(), x, v, dt)
    assert x[1] > 0.0 and v[1] > 0.0


def test_released_contact_lifts_off_a_slope():
    a = np.radians(61.0)
    n = np.array([np.sin(a), np.cos(a)])
    plane = pt.HalfPlane([0.3, 0.1], n)
    stepper = pt.KinematicStepper([plane])
    gravity = pt.Gravity(np.ones(2))
    x, v, dt = plane.point - 0.01 * n, -0.1 * n, 0.1
    for _ in range(3):
        x, v = stepper(gravity, x, v, dt)
    assert stepper.contacts == {0: 0}
    for _ in range(2):
        x, v = stepper(Lift(5.0 * n), x, v, dt)
    assert stepper.contacts == {}
    assert plane.signed_distance(x[None])[0] > 0.0


def test_block_slides_without_friction():
    system, x, edges, _ = pt.free_sheet(nx=4, ny=3, c=50.0)
    angle = np.radians(25.0)
    n = np.array([np.sin(angle), np.cos(angle)])
    t = np.array([np.cos(angle), -np.sin(angle)])
    slope = pt.HalfPlane([0.0, 0.0], n)
    x = (x.reshape(-1, 2) + [-1.5, 1.2]).ravel()
    stepper = pt.KinematicStepper([slope])
    dt, steps = 1 / 30, 45
    xs, vs = pt.simulate(system, x, 0 * x, dt, steps, step=stepper)
    mass = system.mass.reshape(-1, 2)
    p_t = [np.sum(mass * v.reshape(-1, 2) @ t) for v in vs]
    gain = dt * mass[:, 0].sum() * 9.8 * np.sin(angle)
    assert np.allclose(np.diff(p_t), gain, rtol=1e-8)
    depth = [slope.signed_distance(q.reshape(-1, 2)).min() for q in xs]
    first = np.flatnonzero(np.array(depth) < 0)[0]
    assert min(depth[first + 1 :]) > -0.05
    assert sorted(stepper.contacts) == [0, 3, 6, 9]


def test_sheet_drapes_over_disk():
    disk = pt.Disk([1.0, 2.0], 0.5)
    p = np.array([[1.0, 3.0], [1.3, 2.4]])
    assert np.allclose(disk.signed_distance(p), [0.5, 0.0])
    assert np.allclose(disk.normal(p)[0], [0.0, 1.0])
    system, x, edges, corners = pt.free_sheet(nx=9, ny=5, spacing=0.2)
    disk = pt.Disk([0.8, -0.45], 0.3)
    stepper = pt.KinematicStepper([disk], pins=corners)
    xs, _ = pt.simulate(system, x, 0 * x, 1 / 30, 90, step=stepper)
    end = xs[-1].reshape(-1, 2)
    assert len(stepper.contacts) >= 2
    touching = list(stepper.contacts)
    assert disk.signed_distance(end[touching]).min() > -1e-3
    assert np.allclose(end[corners], x.reshape(-1, 2)[corners])
