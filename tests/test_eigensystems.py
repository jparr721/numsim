import numpy as np
import pytest

from numsim import eigensystems as eig


def random_rotation(rng, d):
    Q, R = np.linalg.qr(rng.standard_normal((d, d)))
    Q = Q * np.sign(np.diag(R))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def random_deformation(rng, d):
    sigma = rng.uniform(0.5, 1.5, d)
    U, V = random_rotation(rng, d), random_rotation(rng, d)
    return U @ np.diag(sigma) @ V.T, sigma


def stvk_unit(F):
    return eig.stvk_psi(F, 1.0, 1.0)


def neo_hookean_unit(F):
    return eig.neo_hookean_psi(F, 1.0, 1.0)


@pytest.mark.parametrize("d", [2, 3])
def test_vec_is_column_major(d):
    A = np.arange(d * d, dtype=float).reshape(d, d)
    assert np.array_equal(eig.vec(A)[:d], A[:, 0])
    assert np.array_equal(eig.unvec(eig.vec(A)), A)


@pytest.mark.parametrize("d", [2, 3])
def test_invariants_match_singular_values(d):
    F, sigma = random_deformation(np.random.default_rng(6), d)
    i_c, ii_c, iii_c = eig.cauchy_green_invariants(F)
    length, area, volume = eig.geometric_invariants(sigma)
    assert np.isclose(i_c, length)
    assert np.isclose(ii_c, np.sum(sigma**4))
    assert np.isclose(eig.star_invariant(F), area)
    assert np.isclose(iii_c, volume)
    assert np.isclose(np.linalg.det(F), np.prod(sigma))


@pytest.mark.parametrize("d", [2, 3])
def test_invariants_ignore_rotations(d):
    rng = np.random.default_rng(7)
    F, _ = random_deformation(rng, d)
    R = random_rotation(rng, d)
    base = eig.cauchy_green_invariants(F)
    for G in (R @ F, F @ R):
        assert np.allclose(eig.cauchy_green_invariants(G), base)


def test_invariants_are_polynomial_coefficients():
    F, _ = random_deformation(np.random.default_rng(8), 3)
    i_c, _, iii_c = eig.cauchy_green_invariants(F)
    expected = [1.0, -i_c, eig.star_invariant(F), -iii_c]
    assert np.allclose(np.poly(F.T @ F), expected)


def test_star_invariant_is_third_invariant_in_2d():
    F, _ = random_deformation(np.random.default_rng(9), 2)
    iii_c = eig.cauchy_green_invariants(F)[2]
    assert np.isclose(eig.star_invariant(F), iii_c)


ENERGIES = [
    neo_hookean_unit,
    stvk_unit,
    lambda F: eig.arruda_boyce_psi(F, eig.arruda_boyce_alphas(1.0, 2.0)),
    lambda F: eig.mooney_rivlin_psi(F, {(1, 0): 0.5, (0, 1): 0.3, (1, 1): 0.1}),
]


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("psi", ENERGIES)
def test_energy_is_zero_at_any_rotation(psi, d):
    R = random_rotation(np.random.default_rng(10), d)
    assert abs(psi(np.eye(d))) < 1e-12
    assert abs(psi(R)) < 1e-10


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("psi", [neo_hookean_unit, stvk_unit])
def test_energy_has_no_stress_at_rest(psi, d):
    g = eig.fd_energy_gradient(psi, np.eye(d))
    assert np.allclose(g, 0.0, atol=1e-8)


@pytest.mark.parametrize("d", [2, 3])
def test_invariant_forms_match_direct_forms(d):
    F, _ = random_deformation(np.random.default_rng(11), d)
    mu, lam = 1.3, 0.7
    E = 0.5 * (F.T @ F - np.eye(d))
    stvk = mu * np.sum(E * E) + 0.5 * lam * np.trace(E) ** 2
    assert np.isclose(eig.stvk_psi(F, mu, lam), stvk)
    log_j = np.log(np.linalg.det(F))
    nh = 0.5 * mu * (np.sum(F * F) - d) - mu * log_j + 0.5 * lam * log_j**2
    assert np.isclose(eig.neo_hookean_psi(F, mu, lam), nh)


def test_series_reduce_to_incompressible_neo_hookean():
    F, _ = random_deformation(np.random.default_rng(12), 3)
    mu = 1.7
    target = 0.5 * mu * (np.sum(F * F) - 3.0)
    mr = eig.mooney_rivlin_psi(F, {(1, 0): 0.5 * mu})
    alphas = eig.arruda_boyce_alphas(mu, 1e4)
    assert np.isclose(mr, target)
    assert np.isclose(eig.arruda_boyce_psi(F, alphas), target)


@pytest.mark.parametrize("d", [2, 3])
def test_fd_derivatives_of_first_invariant(d):
    F, _ = random_deformation(np.random.default_rng(13), d)

    def i_c(G):
        return eig.cauchy_green_invariants(G)[0]

    g = eig.fd_energy_gradient(i_c, F)
    assert np.allclose(g, 2.0 * eig.vec(F), rtol=1e-5)
    H = eig.fd_energy_hessian(i_c, F)
    assert np.allclose(H, 2.0 * np.eye(d * d), atol=1e-6)


def test_fd_hessian_of_quadratic():
    rng = np.random.default_rng(14)
    A = rng.standard_normal((9, 9))
    A = A + A.T

    def psi(G):
        return 0.5 * eig.vec(G) @ A @ eig.vec(G)

    F, _ = random_deformation(rng, 3)
    H = eig.fd_energy_hessian(psi, F)
    assert np.allclose(H, A, atol=1e-6)


def test_compressed_stvk_is_indefinite_until_projected():
    H = eig.fd_energy_hessian(stvk_unit, 0.5 * np.eye(2))
    eigenvalues, _ = eig.numeric_eigensystem(H)
    assert eigenvalues[0] < -0.1
    projected = eig.numeric_eigensystem(eig.clamp_hessian(H))[0]
    assert projected[0] > -1e-10


def test_numeric_eigensystem_rebuilds_the_hessian():
    rng = np.random.default_rng(15)
    A = rng.standard_normal((9, 9))
    H = A + A.T
    values, Q = eig.numeric_eigensystem(H)
    assert np.allclose(Q.T @ Q, np.eye(9))
    assert np.allclose((Q * values) @ Q.T, H)
    for k in range(9):
        assert np.isclose(np.sum(eig.unvec(Q[:, k]) ** 2), 1.0)


def test_projection_keeps_psd_and_is_idempotent():
    rng = np.random.default_rng(16)
    A = rng.standard_normal((4, 4))
    psd = A @ A.T
    assert np.allclose(eig.clamp_hessian(psd), psd)
    H = A + A.T
    once = eig.clamp_hessian(H)
    assert np.allclose(eig.clamp_hessian(once), once)


@pytest.mark.parametrize("d", [2, 3])
def test_rest_hessian_has_a_rotation_null_mode(d):
    H = eig.fd_energy_hessian(neo_hookean_unit, np.eye(d))
    W = np.zeros((d, d))
    W[0, 1], W[1, 0] = -1.0, 1.0
    assert np.allclose(H @ eig.vec(W), 0.0, atol=1e-5)


def inverted_deformation(rng, d):
    F, _ = random_deformation(rng, d)
    F[:, 0] = -F[:, 0]
    return F


def assert_is_eigensystem(H, values, Q):
    n = H.shape[0]
    assert np.allclose(Q.T @ Q, np.eye(n), atol=1e-10)
    assert np.allclose(H @ Q, Q * values, atol=1e-9)
    assert np.allclose(np.sort(values), eig.numeric_eigensystem(H)[0], atol=1e-9)


def snh_unit(F):
    return eig.stable_neo_hookean_psi(F, 1.0, 2.0)


CASES = [(d, inverted) for d in (2, 3) for inverted in (False, True)]


def case_matrix(seed, d, inverted):
    rng = np.random.default_rng(seed)
    if inverted:
        return inverted_deformation(rng, d)
    return random_deformation(rng, d)[0]


@pytest.mark.parametrize("d, inverted", CASES)
def test_rotation_variant_svd(d, inverted):
    F = case_matrix(20, d, inverted)
    U, sigma, V = eig.rotation_variant_svd(F)
    assert np.allclose(U @ np.diag(sigma) @ V.T, F)
    assert np.isclose(np.linalg.det(U), 1.0)
    assert np.isclose(np.linalg.det(V), 1.0)
    assert (sigma[-1] < 0) == inverted


@pytest.mark.parametrize("d, inverted", CASES)
def test_volume_derivatives_match_differences(d, inverted):
    F = case_matrix(21, d, inverted)
    g = eig.fd_energy_gradient(np.linalg.det, F)
    assert np.allclose(eig.volume_gradient(F), g, rtol=1e-5)
    H = eig.fd_energy_hessian(np.linalg.det, F)
    assert np.allclose(eig.volume_hessian(F), H, atol=1e-6)


@pytest.mark.parametrize("d, inverted", CASES)
def test_snh_derivatives_match_differences(d, inverted):
    F = case_matrix(22, d, inverted)
    g = eig.fd_energy_gradient(snh_unit, F)
    P = eig.stable_neo_hookean_pk1(F, 1.0, 2.0)
    assert np.allclose(eig.vec(P), g, rtol=1e-5, atol=1e-8)
    H = eig.fd_energy_hessian(snh_unit, F)
    H_snh = eig.stable_neo_hookean_hessian(F, 1.0, 2.0)
    assert np.allclose(H_snh, H, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("d", [2, 3])
def test_snh_is_stress_free_at_rest(d):
    P = eig.stable_neo_hookean_pk1(np.eye(d), 1.3, 0.7)
    assert np.allclose(P, 0.0)
    psi = eig.stable_neo_hookean_psi(np.eye(d), 1.3, 0.7)
    assert np.isclose(psi, 1.3**2 / (2 * 0.7))


@pytest.mark.parametrize("d, inverted", CASES)
def test_volume_eigensystem_is_exact(d, inverted):
    F = case_matrix(23, d, inverted)
    values, Q = eig.volume_eigensystem(F)
    assert_is_eigensystem(eig.volume_hessian(F), values, Q)
    sigma = eig.rotation_variant_svd(F)[1]
    k = len(eig.MODE_PLANES[d])
    assert np.allclose(values[d + k :], -values[d : d + k])
    if d == 3:
        assert np.allclose(values[3:6], sigma[[2, 0, 1]])


def test_volume_modes_in_2d_are_plus_and_minus_one():
    F = case_matrix(24, 2, False)
    values, _ = eig.volume_eigensystem(F)
    assert np.allclose(values, [-1.0, 1.0, 1.0, -1.0])


@pytest.mark.parametrize("d, inverted", CASES)
def test_cubic_matches_scaling_block(d, inverted):
    F = case_matrix(25, d, inverted)
    sigma = eig.rotation_variant_svd(F)[1]
    A = eig.volume_scaling_block(sigma)
    assert np.allclose(eig.volume_scaling_eigenvalues(sigma), np.linalg.eigvalsh(A))
    assert np.allclose(eig.volume_scaling_eigenvalues(np.ones(3)), [-1.0, -1.0, 2.0])


def test_closed_form_scaling_vectors_and_their_failure():
    def z(s, lam):
        return np.array(
            [s[0] * s[2] + s[1] * lam, s[1] * s[2] + s[0] * lam, lam**2 - s[2] ** 2]
        )

    s = np.array([1.4, 0.9, 0.6])
    A = eig.volume_scaling_block(s)
    for lam in eig.volume_scaling_eigenvalues(s):
        assert np.allclose(A @ z(s, lam), lam * z(s, lam))
    assert np.allclose(z(np.ones(3), -1.0), 0.0)


@pytest.mark.parametrize("d, inverted", CASES)
def test_scaled_sum_eigensystem(d, inverted):
    F = case_matrix(26, d, inverted)
    b, a = 0.8, -1.7
    H = b * eig.first_invariant_hessian(d) + a * eig.volume_hessian(F)
    assert_is_eigensystem(H, *eig.scaled_sum_eigensystem(F, b, a))
    values, Q = eig.first_invariant_eigensystem(F)
    assert_is_eigensystem(2.0 * np.eye(d * d), values, Q)


@pytest.mark.parametrize("d, inverted", CASES)
def test_snh_twist_and_flip_come_from_the_sum(d, inverted):
    F = case_matrix(27, d, inverted)
    mu, lam = 1.0, 2.0
    H = eig.stable_neo_hookean_hessian(F, mu, lam)
    j_minus = np.linalg.det(F) - eig.snh_alpha(mu, lam)
    values, Q = eig.scaled_sum_eigensystem(F, mu / 2, lam * j_minus)
    assert np.allclose(H @ Q[:, d:], Q[:, d:] * values[d:])
    scale_error = H @ Q[:, :d] - Q[:, :d] * values[:d]
    assert np.abs(scale_error).max() > 1e-3


@pytest.mark.parametrize("d", [2, 3])
def test_snh_twist_is_a_null_mode_at_rest(d):
    mu, lam = 1.3, 0.7
    j_minus = 1.0 - eig.snh_alpha(mu, lam)
    values, _ = eig.scaled_sum_eigensystem(np.eye(d), mu / 2, lam * j_minus)
    k = len(eig.MODE_PLANES[d])
    assert np.allclose(values[d : d + k], 0.0)
    assert np.allclose(values[d + k :], 2.0 * mu)


@pytest.mark.parametrize("d", [2, 3])
def test_third_invariant_twist_and_flip_values(d):
    F = case_matrix(28, d, False)

    def iii_c(G):
        return np.linalg.det(G) ** 2

    H = eig.fd_energy_hessian(iii_c, F)
    values, Q = eig.volume_eigensystem(F)
    J = np.linalg.det(F)
    expected = Q[:, d:] * (2.0 * J * values[d:])
    assert np.allclose(H @ Q[:, d:], expected, atol=1e-6)


@pytest.mark.parametrize("d, inverted", CASES)
def test_snh_eigensystem_is_exact(d, inverted):
    F = case_matrix(30, d, inverted)
    H = eig.stable_neo_hookean_hessian(F, 1.0, 2.0)
    values, Q = eig.stable_neo_hookean_eigensystem(F, 1.0, 2.0)
    assert_is_eigensystem(H, values, Q)


def test_snh_scaling_block_matches_kim_eberle():
    mu, lam = 1.3, 2.1
    s = np.array([1.4, 0.9, 0.6])
    J = np.prod(s)
    dpsi = (mu / 2, lam * (J - eig.snh_alpha(mu, lam)))
    d2psi = np.array([[0.0, 0.0], [0.0, lam]])
    A = eig.invariant_scaling_block(s, dpsi, d2psi)
    assert np.allclose(np.diag(A), mu + lam * J**2 / s**2)
    k = [2, 0, 1]
    for (i, j), m in zip([(0, 1), (1, 2), (0, 2)], k):
        expected = s[m] * (lam * (2 * J - 1) - mu)
        assert np.isclose(A[i, j], expected)


def test_snh_twist_goes_negative_without_compression():

    mu, lam = 1.0, 4.0
    F = np.diag([0.5, 1.0, 2.0])
    values, _ = eig.stable_neo_hookean_eigensystem(F, mu, lam)
    assert np.isclose(np.linalg.det(F), 1.0)
    twists = values[3:6]
    assert np.isclose(twists.min(), -mu)
    H = eig.stable_neo_hookean_hessian(F, mu, lam)
    assert eig.numeric_eigensystem(H)[0][0] < 0.0


@pytest.mark.parametrize("d, inverted", CASES)
def test_snh_projection_matches_numeric_clamp(d, inverted):
    F = 0.7 * case_matrix(31, d, inverted)
    H = eig.stable_neo_hookean_hessian(F, 1.0, 4.0)
    assert eig.numeric_eigensystem(H)[0][0] < 0.0
    projected = eig.stable_neo_hookean_projected_hessian(F, 1.0, 4.0)
    assert np.allclose(projected, eig.clamp_hessian(H), atol=1e-9)


def log_snh_parts(F, mu=1.0, lam=2.0):
    d = F.shape[0]
    alpha = 1.0 + mu / lam * d / (d + 1.0)
    i_c, J = np.sum(F * F), np.linalg.det(F)
    psi = (
        0.5 * mu * (i_c - d)
        + 0.5 * lam * (J - alpha) ** 2
        - 0.5 * mu * np.log(i_c + 1.0)
    )
    dpsi = (0.5 * mu - 0.5 * mu / (i_c + 1.0), lam * (J - alpha))
    d2psi = np.array([[0.5 * mu / (i_c + 1.0) ** 2, 0.0], [0.0, lam]])
    return psi, dpsi, d2psi


@pytest.mark.parametrize("d, inverted", CASES)
def test_first_invariant_outer_product(d, inverted):
    F = case_matrix(32, d, inverted)
    H = eig.fd_energy_hessian(lambda G: log_snh_parts(G)[0], F)
    _, dpsi, d2psi = log_snh_parts(F)
    values, Q = eig.invariant_energy_eigensystem(F, dpsi, d2psi)
    assert np.allclose(H @ Q, Q * values, atol=1e-6)
    d2psi[0, 0] = 0.0
    values, Q = eig.invariant_energy_eigensystem(F, dpsi, d2psi)
    assert np.abs(H @ Q - Q * values).max() > 1e-3


@pytest.mark.parametrize("d", [2, 3])
def test_log_snh_is_stress_free_at_rest(d):
    g = eig.fd_energy_gradient(lambda G: log_snh_parts(G)[0], np.eye(d))
    assert np.allclose(g, 0.0, atol=1e-8)


def fd_rotation_gradient(F, h=1e-6):
    f = eig.vec(F)
    D = np.empty((f.size, f.size))
    for k in range(f.size):
        step = np.zeros(f.size)
        step[k] = h
        plus = eig.polar_rotation(eig.unvec(f + step))
        minus = eig.polar_rotation(eig.unvec(f - step))
        D[:, k] = eig.vec(plus - minus) / (2.0 * h)
    return D


@pytest.mark.parametrize("d, inverted", CASES)
def test_polar_rotation(d, inverted):
    F = case_matrix(33, d, inverted)
    R = eig.polar_rotation(F)
    assert np.allclose(R.T @ R, np.eye(d))
    assert np.isclose(np.linalg.det(R), 1.0)
    S = R.T @ F
    assert np.allclose(S, S.T)


@pytest.mark.parametrize("d, inverted", CASES)
def test_rotation_gradient_matches_differences(d, inverted):
    F = case_matrix(34, d, inverted)
    D = eig.rotation_gradient(F)
    assert np.allclose(D, fd_rotation_gradient(F), atol=1e-6)
    k = len(eig.MODE_PLANES[d])
    assert np.linalg.matrix_rank(D, tol=1e-8) == k
    values, Q = eig.rotation_gradient_eigensystem(F)
    assert_is_eigensystem(D, values, Q)


@pytest.mark.parametrize("d", [2, 3])
def test_rotation_gradient_at_rest(d):
    R0 = random_rotation(np.random.default_rng(35), d)
    D = fd_rotation_gradient(R0)
    assert np.allclose(eig.rotation_gradient(R0), D, atol=1e-6)
    values = eig.rotation_gradient_eigensystem(R0)[0]
    k = len(eig.MODE_PLANES[d])
    assert np.allclose(values[d : d + k], 1.0)


@pytest.mark.parametrize("d, inverted", CASES)
def test_arap_derivatives_match_differences(d, inverted):
    F = case_matrix(36, d, inverted)
    psi = lambda G: eig.arap_psi(G, 1.0)
    g = eig.fd_energy_gradient(psi, F)
    assert np.allclose(eig.vec(eig.arap_pk1(F, 1.0)), g, rtol=1e-5, atol=1e-8)
    H = eig.fd_energy_hessian(psi, F)
    assert np.allclose(eig.arap_hessian(F, 1.0), H, atol=1e-6)


@pytest.mark.parametrize("d, inverted", CASES)
def test_arap_eigensystem(d, inverted):
    F = case_matrix(37, d, inverted)
    mu = 1.7
    values, Q = eig.arap_eigensystem(F, mu)
    assert_is_eigensystem(eig.arap_hessian(F, mu), values, Q)
    k = len(eig.MODE_PLANES[d])
    assert np.allclose(values[:d], mu)
    assert np.allclose(values[d + k :], mu)
    sigma = eig.rotation_variant_svd(F)[1]
    rho = eig.rotation_twist_values(sigma)
    assert np.allclose(values[d : d + k], mu * (1.0 - rho))


def test_arap_is_indefinite_iff_a_pair_is_compressed():
    U, V = (random_rotation(np.random.default_rng(38 + i), 3) for i in range(2))
    for s, n in [
        ([1.5, 0.6, 1.2], 1),
        ([0.9, 0.8, 1.6], 1),
        ([0.9, 0.8, 0.7], 3),
        ([1.1, 1.0, 1.3], 0),
    ]:
        F = U @ np.diag(s) @ V.T
        H = eig.arap_hessian(F, 1.0)
        values = eig.numeric_eigensystem(H)[0]
        assert np.sum(values < -1e-12) == n


@pytest.mark.parametrize("d", [2, 3])
def test_arap_twists_are_null_modes_at_rest(d):
    R0 = random_rotation(np.random.default_rng(40), d)
    values = eig.arap_eigensystem(R0, 1.3)[0]
    k = len(eig.MODE_PLANES[d])
    assert np.allclose(values[d : d + k], 0.0)
    assert np.allclose(np.delete(values, range(d, d + k)), 1.3)


@pytest.mark.parametrize("d, inverted", CASES)
def test_corotational_derivatives_match_differences(d, inverted):
    F = case_matrix(41, d, inverted)
    psi = lambda G: eig.corotational_psi(G, 1.0, 2.0)
    g = eig.fd_energy_gradient(psi, F)
    P = eig.corotational_pk1(F, 1.0, 2.0)
    assert np.allclose(eig.vec(P), g, rtol=1e-5, atol=1e-8)
    H = eig.fd_energy_hessian(psi, F)
    H_cr = eig.corotational_hessian(F, 1.0, 2.0)
    assert np.allclose(H_cr, H, atol=1e-6)


@pytest.mark.parametrize("d, inverted", CASES)
def test_corotational_eigensystem(d, inverted):
    F = case_matrix(42, d, inverted)
    mu, lam = 1.1, 2.3
    values, Q = eig.corotational_eigensystem(F, mu, lam)
    H = eig.corotational_hessian(F, mu, lam)
    assert_is_eigensystem(H, values, Q)
    expected = [mu] * (d - 1) + [mu + d * lam]
    assert np.allclose(values[:d], expected)


@pytest.mark.parametrize("d, inverted", CASES)
def test_stretch_invariants(d, inverted):
    F = case_matrix(50, d, inverted)
    i1, i2, i3 = eig.stretch_invariants(F)
    R = eig.polar_rotation(F)
    assert np.isclose(i1, np.trace(R.T @ F))
    assert np.isclose(i2, eig.cauchy_green_invariants(F)[0])
    assert np.isclose(i3, np.linalg.det(F))
    plain_sum = np.sum(np.linalg.svd(F)[1])
    assert np.isclose(i1, plain_sum) == (not inverted)


@pytest.mark.parametrize("d, inverted", CASES)
def test_cauchy_green_from_stretch_invariants(d, inverted):
    F = case_matrix(51, d, inverted)
    inv = eig.stretch_invariants(F)
    assert np.allclose(
        eig.cauchy_green_from_stretch(inv, d), eig.cauchy_green_invariants(F)
    )


def fd_gradient_jacobian(grad, F, h=1e-6):
    f = eig.vec(F)
    D = np.empty((f.size, f.size))
    for k in range(f.size):
        step = np.zeros(f.size)
        step[k] = h
        plus = grad(eig.unvec(f + step))
        minus = grad(eig.unvec(f - step))
        D[:, k] = (plus - minus) / (2.0 * h)
    return D


@pytest.mark.parametrize("d, inverted", CASES)
def test_stretch_invariant_derivatives(d, inverted):
    F = case_matrix(52, d, inverted)
    grads = eig.stretch_invariant_gradients(F)
    hessians = eig.stretch_invariant_hessians(F)
    for k in range(3):

        def inv_k(G):
            return eig.stretch_invariants(G)[k]

        def grad_k(G):
            return eig.stretch_invariant_gradients(G)[:, k]

        g = eig.fd_energy_gradient(inv_k, F)
        assert np.allclose(grads[:, k], g, rtol=1e-5, atol=1e-8)
        H = fd_gradient_jacobian(grad_k, F)
        assert np.allclose(hessians[k], H, rtol=1e-5, atol=1e-6)


def quadratic_parts(F, seed=53):
    rng = np.random.default_rng(seed)
    b = 0.5 * rng.standard_normal(3)
    M = 0.25 * rng.standard_normal((3, 3))
    M = M + M.T
    inv = np.array(eig.stretch_invariants(F))
    return b @ inv + 0.5 * inv @ M @ inv, b + M @ inv, M


def ratio_parts(F):
    _, i2, i3 = eig.stretch_invariants(F)
    dpsi = np.array([0.0, 1.0 / i3, -i2 / i3**2])
    d2psi = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0 / i3**2],
            [0.0, -1.0 / i3**2, 2.0 * i2 / i3**3],
        ]
    )
    return i2 / i3, dpsi, d2psi


@pytest.mark.parametrize("d, inverted", CASES)
def test_isotropic_derivatives_match_differences(d, inverted):
    F = case_matrix(54, d, inverted)
    psi = lambda G: quadratic_parts(G)[0]
    _, dpsi, d2psi = quadratic_parts(F)
    g = eig.fd_energy_gradient(psi, F)
    P = eig.isotropic_pk1(F, dpsi)
    assert np.allclose(eig.vec(P), g, rtol=1e-5, atol=1e-8)
    H = eig.fd_energy_hessian(psi, F)
    H_iso = eig.isotropic_hessian(F, dpsi, d2psi)
    assert np.allclose(H_iso, H, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("d", [2, 3])
def test_cross_terms_count_once(d):
    F = case_matrix(55, d, False)
    H = eig.fd_energy_hessian(lambda G: ratio_parts(G)[0], F)
    _, dpsi, d2psi = ratio_parts(F)
    assert np.allclose(eig.isotropic_hessian(F, dpsi, d2psi), H, rtol=1e-5, atol=1e-5)
    cross = d2psi - np.diag(np.diag(d2psi))
    for wrong in (d2psi + cross, d2psi - cross):
        H_wrong = eig.isotropic_hessian(F, dpsi, wrong)
        assert np.abs(H_wrong - H).max() > 1e-2


@pytest.mark.parametrize("d, inverted", CASES)
def test_isotropic_eigensystem_is_exact(d, inverted):
    F = case_matrix(56, d, inverted)
    _, dpsi, d2psi = quadratic_parts(F)
    H = eig.isotropic_hessian(F, dpsi, d2psi)
    values, Q = eig.isotropic_eigensystem(F, dpsi, d2psi)
    assert_is_eigensystem(H, values, Q)


@pytest.mark.parametrize("d, inverted", CASES)
def test_twist_flip_from_singular_values(d, inverted):
    F = case_matrix(57, d, inverted)
    _, dpsi, _ = quadratic_parts(F)
    sigma = eig.rotation_variant_svd(F)[1]
    c = eig.singular_cofactors(sigma)
    dpsi_ds = dpsi[0] + 2.0 * sigma * dpsi[1] + c * dpsi[2]
    twist, flip = eig.isotropic_twist_flip_values(sigma, dpsi)
    for n, (i, j) in enumerate(eig.MODE_PLANES[d]):
        plus = (dpsi_ds[i] + dpsi_ds[j]) / (sigma[i] + sigma[j])
        minus = (dpsi_ds[i] - dpsi_ds[j]) / (sigma[i] - sigma[j])
        assert np.isclose(twist[n], plus)
        assert np.isclose(flip[n], minus)


@pytest.mark.parametrize("d, inverted", CASES)
def test_generic_matches_rotation_energies(d, inverted):
    F = case_matrix(58, d, inverted)
    mu, lam = 1.3, 2.1
    special = [
        (
            eig.arap_invariant_parts(F, mu),
            eig.arap_psi(F, mu),
            eig.arap_hessian(F, mu),
            eig.arap_eigensystem(F, mu),
        ),
        (
            eig.corotational_invariant_parts(F, mu, lam),
            eig.corotational_psi(F, mu, lam),
            eig.corotational_hessian(F, mu, lam),
            eig.corotational_eigensystem(F, mu, lam),
        ),
    ]
    for (psi, dpsi, d2psi), psi_0, H_0, (values_0, _) in special:
        assert np.isclose(psi, psi_0)
        H = eig.isotropic_hessian(F, dpsi, d2psi)
        assert np.allclose(H, H_0)
        values = eig.isotropic_eigensystem(F, dpsi, d2psi)[0]
        assert np.allclose(values, values_0)


@pytest.mark.parametrize("d, inverted", CASES)
def test_generic_matches_snh(d, inverted):
    F = case_matrix(59, d, inverted)
    mu, lam = 1.0, 2.0
    j_minus = np.linalg.det(F) - eig.snh_alpha(mu, lam)
    dpsi = np.array([0.0, 0.5 * mu, lam * j_minus])
    d2psi = np.zeros((3, 3))
    d2psi[2, 2] = lam
    H = eig.isotropic_hessian(F, dpsi, d2psi)
    H_0 = eig.stable_neo_hookean_hessian(F, mu, lam)
    assert np.allclose(H, H_0)
    values = eig.isotropic_eigensystem(F, dpsi, d2psi)[0]
    values_0 = eig.stable_neo_hookean_eigensystem(F, mu, lam)[0]
    assert np.allclose(values, values_0)


@pytest.mark.parametrize("d", [2, 3])
def test_neo_hookean_in_stretch_invariants(d):
    F = case_matrix(60, d, False)
    mu, lam = 1.2, 0.8
    psi, dpsi, d2psi = eig.neo_hookean_invariant_parts(F, mu, lam)
    assert np.isclose(psi, eig.neo_hookean_psi(F, mu, lam))
    energy = lambda G: eig.neo_hookean_psi(G, mu, lam)
    g = eig.fd_energy_gradient(energy, F)
    P = eig.isotropic_pk1(F, dpsi)
    assert np.allclose(eig.vec(P), g, rtol=1e-5, atol=1e-8)
    H = eig.isotropic_hessian(F, dpsi, d2psi)
    H_fd = eig.fd_energy_hessian(energy, F)
    assert np.allclose(H, H_fd, rtol=1e-5, atol=1e-5)
    assert_is_eigensystem(H, *eig.isotropic_eigensystem(F, dpsi, d2psi))


@pytest.mark.parametrize("d", [2, 3])
def test_neo_hookean_scaling_block(d):
    F = case_matrix(61, d, False)
    mu, lam = 1.2, 0.8
    _, dpsi, d2psi = eig.neo_hookean_invariant_parts(F, mu, lam)
    sigma = eig.rotation_variant_svd(F)[1]
    w = 1.0 / sigma
    log_j = np.log(np.prod(sigma))
    expected = (
        mu * np.eye(d) + lam * np.outer(w, w) + (mu - lam * log_j) * np.diag(w**2)
    )
    A = eig.isotropic_scaling_block(sigma, dpsi, d2psi)
    assert np.allclose(A, expected)


@pytest.mark.parametrize("d", [2, 3])
def test_neo_hookean_rest_modes(d):
    R0 = random_rotation(np.random.default_rng(62), d)
    mu, lam = 1.2, 0.8
    _, dpsi, d2psi = eig.neo_hookean_invariant_parts(R0, mu, lam)
    values = eig.isotropic_eigensystem(R0, dpsi, d2psi)[0]
    k = len(eig.MODE_PLANES[d])
    assert np.allclose(values[d : d + k], 0.0)
    assert np.allclose(values[d + k :], 2.0 * mu)
    scaling = [2.0 * mu] * (d - 1) + [2.0 * mu + d * lam]
    assert np.allclose(values[:d], scaling)


@pytest.mark.parametrize("d", [2, 3])
def test_which_scaling_blocks_are_diagonal(d):
    sigma = np.linspace(0.7, 1.4, d)
    F = np.diag(sigma)
    off = ~np.eye(d, dtype=bool)
    arap = eig.arap_invariant_parts(F, 1.0)[1:]
    A = eig.isotropic_scaling_block(sigma, *arap)
    assert np.allclose(A[off], 0.0)
    corot = eig.corotational_invariant_parts(F, 1.0, 2.0)[1:]
    A = eig.isotropic_scaling_block(sigma, *corot)
    assert np.allclose(A[off], 2.0)
    i3 = np.prod(sigma)
    log_term = (np.array([0.0, 0.0, -1.0 / i3]), np.diag([0.0, 0.0, 1.0 / i3**2]))
    A = eig.isotropic_scaling_block(sigma, *log_term)
    assert np.allclose(A[off], 0.0)


@pytest.mark.parametrize("d", [2, 3])
def test_neo_hookean_projection_matches_numeric_clamp(d):
    F = 0.6 * case_matrix(64, d, False)
    _, dpsi, d2psi = eig.neo_hookean_invariant_parts(F, 1.0, 4.0)
    H = eig.isotropic_hessian(F, dpsi, d2psi)
    assert eig.numeric_eigensystem(H)[0][0] < 0.0
    projected = eig.isotropic_projected_hessian(F, dpsi, d2psi)
    assert np.allclose(projected, eig.clamp_hessian(H), atol=1e-9)
