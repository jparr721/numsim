import numpy as np

from numsim import fem


def central_difference_gradient(f, x, h=1e-6):
    grad = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = h
        grad[i] = (f(x + e) - f(x - e)) / (2.0 * h)
    return grad


def central_difference_jacobian(g, x, h=1e-6):
    columns = []
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = h
        columns.append((g(x + e) - g(x - e)) / (2.0 * h))
    return np.stack(columns, axis=1)


def assert_relative_close(actual, expected, rtol=1e-5):
    error = np.linalg.norm(actual - expected)
    assert error <= rtol * np.linalg.norm(expected), error


def perturbed_grid(nx=3, ny=3, scale=0.1, seed=0):
    points, triangles = fem.grid_mesh(nx, ny)
    rng = np.random.default_rng(seed)
    x = points.ravel() + scale * rng.standard_normal(points.size)
    return points, triangles, x


def test_signed_area_orientation():
    p = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    ccw = fem.signed_areas(p, np.array([[0, 1, 2]]))
    cw = fem.signed_areas(p, np.array([[0, 2, 1]]))
    assert np.allclose(ccw, 0.5) and np.allclose(cw, -0.5)


def test_signed_area_of_the_three_boxes():
    points, triangles = fem.grid_mesh(2, 2)
    top = points[:, 1] > 0.5
    for height in (1.0, 0.1, -1.0):
        moved = points.copy()
        moved[top, 1] = height
        total = fem.signed_areas(moved, triangles).sum()
        assert np.isclose(total, height)


def test_signed_area_gradient_matches_differences():
    _, triangles, x = perturbed_grid()
    p = x.reshape(-1, 2)
    analytic = fem.signed_area_gradients(p, triangles)
    for t in range(len(triangles)):

        def area(y):
            areas = fem.signed_areas(y.reshape(-1, 2), triangles)
            return areas[t]

        fd = central_difference_gradient(area, x).reshape(-1, 2)
        assert_relative_close(analytic[t], fd[triangles[t]])


def test_grid_mesh_is_ccw_and_tiles_the_block():
    points, triangles = fem.grid_mesh(4, 3, width=2.0, height=1.5)
    areas = fem.signed_areas(points, triangles)
    assert np.all(areas > 0.0)
    assert np.isclose(areas.sum(), 3.0)


def test_unique_edges_counts_each_edge_once():
    nx, ny = 4, 3
    _, triangles = fem.grid_mesh(nx, ny)
    edges = fem.unique_edges(triangles)
    expected = ny * (nx - 1) + nx * (ny - 1) + (nx - 1) * (ny - 1)
    assert edges.shape == (expected, 2)
    assert np.all(edges[:, 0] < edges[:, 1])


def spring_setup():
    points, triangles, x = perturbed_grid(seed=1)
    edges = fem.unique_edges(triangles)
    rest_lengths = fem.edge_lengths(points, edges)
    rest_areas = fem.signed_areas(points, triangles)
    return x, triangles, edges, rest_lengths, rest_areas


def test_edge_spring_gradient_matches_differences():
    x, _, edges, lengths, _ = spring_setup()
    k = 3.0
    fd = central_difference_gradient(
        lambda y: fem.edge_spring_energy(y, edges, lengths, k), x
    )
    g = fem.edge_spring_gradient(x, edges, lengths, k)
    assert_relative_close(g, fd)


def test_area_penalty_gradient_matches_differences():
    x, triangles, _, _, areas = spring_setup()
    kappa = 7.0
    fd = central_difference_gradient(
        lambda y: fem.area_penalty_energy(y, triangles, areas, kappa), x
    )
    g = fem.area_penalty_gradient(x, triangles, areas, kappa)
    assert_relative_close(g, fd)


def triangle_state(apex_y):
    p = np.array([[0.0, 0.0], [2.0, 0.0], [0.7, apex_y]])
    tri = np.array([[0, 1, 2]])
    return p, tri, fem.unique_edges(tri)


def test_reflection_fools_springs_but_not_the_area_term():
    rest, tri, edges = triangle_state(1.1)
    flipped, _, _ = triangle_state(-1.1)
    lengths = fem.edge_lengths(rest, edges)
    a0 = fem.signed_areas(rest, tri)
    x = flipped.ravel()
    springs = fem.edge_spring_energy(x, edges, lengths, 1.0)
    assert np.isclose(springs, 0.0)
    kappa = 5.0
    psi = fem.area_penalty_energy(x, tri, a0, kappa)
    assert np.isclose(psi, 2.0 * kappa * a0[0])


def test_flat_triangle_gets_no_sideways_spring_force():
    rest, tri, edges = triangle_state(1.1)
    flat, _, _ = triangle_state(0.0)
    lengths = fem.edge_lengths(rest, edges)
    a0 = fem.signed_areas(rest, tri)
    spring = -fem.edge_spring_gradient(flat.ravel(), edges, lengths, 1.0)
    area = -fem.area_penalty_gradient(flat.ravel(), tri, a0, 1.0)
    assert np.isclose(spring.reshape(-1, 2)[2, 1], 0.0)
    assert area.reshape(-1, 2)[2, 1] > 0.0


def mid_width_and_area(height, kappa):
    rest, p, triangles = fem.squash_block(height, kappa)
    mid = np.isclose(rest[:, 1], 0.5)
    width = p[mid, 0].max() - p[mid, 0].min()
    areas = fem.signed_areas(p, triangles)
    return width, areas.sum(), areas.min()


def test_squashed_springs_lose_area_and_invert():
    width, area, smallest = mid_width_and_area(0.7, kappa=0.0)
    assert width < 1.2
    assert area < 0.8
    assert smallest < 0.0


def test_area_term_makes_the_block_bulge():
    width, area, smallest = mid_width_and_area(0.7, kappa=20.0)
    assert width > 1.4
    assert area > 0.9
    assert smallest > 0.0


def test_area_term_makes_the_block_neck():
    springs, _, _ = mid_width_and_area(1.3, kappa=0.0)
    width, area, _ = mid_width_and_area(1.3, kappa=20.0)
    assert width < springs - 0.1
    assert abs(area - 1.0) < 0.03


def random_affine(seed=2):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((2, 2)), rng.standard_normal(2)


def test_affine_map_gives_its_matrix_as_f():
    rest, triangles = fem.grid_mesh(4, 3)
    mesh = fem.TriangleMesh(rest, triangles)
    A, b = random_affine()
    F = mesh.deformation_gradients(rest @ A.T + b)
    assert np.allclose(F, A)
    assert np.allclose(mesh.deformation_gradients(rest), np.eye(2))


def test_det_f_is_the_area_ratio():
    rest, triangles, x = perturbed_grid(scale=0.3, seed=3)
    mesh = fem.TriangleMesh(rest, triangles)
    J = fem.signed_areas(x.reshape(-1, 2), triangles) / mesh.rest_areas
    F = mesh.deformation_gradients(x)
    assert np.allclose(np.linalg.det(F), J)
    assert np.any(J < 0.0)


def test_mesh_rejects_clockwise_rest_triangles():
    rest, triangles = fem.grid_mesh(2, 2)
    try:
        fem.TriangleMesh(rest, triangles[:, ::-1])
    except ValueError:
        return
    raise AssertionError("clockwise rest triangles were accepted")


def test_surface_edges_run_ccw_around_the_block():
    nx, ny = 4, 3
    rest, triangles = fem.grid_mesh(nx, ny, width=2.0, height=1.5)
    edges = fem.TriangleMesh(rest, triangles).surface_edges()
    assert len(edges) == 2 * (nx - 1) + 2 * (ny - 1)
    a, b = rest[edges[:, 0]], rest[edges[:, 1]]
    shoelace = 0.5 * np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    assert np.isclose(shoelace, 3.0)


def rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def test_rigid_motion_is_not_deformation():
    rest, triangles = fem.grid_mesh(3, 3)
    mesh = fem.TriangleMesh(rest, triangles)
    x = rest @ rotation(0.7).T + np.array([0.3, -1.2])
    F = mesh.deformation_gradients(x)
    assert fem.displacement_score(rest, x) > 1.0
    assert np.allclose(fem.green_score(F), 0.0)
    assert np.allclose(fem.arap_energy(F), 0.0)


def test_green_strain_misses_the_reflection():
    F = np.diag([-1.0, 1.0])
    assert np.isclose(fem.green_score(F), 0.0)
    assert np.isclose(fem.arap_energy(F), 4.0)


def test_green_score_is_four_times_e_squared():
    F = np.array([[1.3, 0.4], [-0.2, 0.8]])
    E = fem.green_strain(F)
    assert np.allclose(E, 0.5 * (F.T @ F - np.eye(2)))
    assert np.isclose(fem.green_score(F), np.sum((F.T @ F - np.eye(2)) ** 2))


def random_matrices(d, count=500, seed=4):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((count, d, d))


def test_svd_rv_factors_are_rotations():
    for d in (2, 3):
        F = random_matrices(d)
        U, sigma, V = fem.svd_rv(F)
        rebuilt = (U * sigma[:, None, :]) @ np.swapaxes(V, 1, 2)
        assert np.allclose(rebuilt, F)
        assert np.allclose(np.linalg.det(U), 1.0)
        assert np.allclose(np.linalg.det(V), 1.0)
        assert np.all(sigma[:, :-1] >= 0.0)
        signs = np.sign(sigma[:, -1])
        assert np.all(signs == np.sign(np.linalg.det(F)))
        plain = np.linalg.svd(F, compute_uv=False)
        assert np.allclose(np.abs(sigma), plain)


def test_svd_rv_fixes_two_reflected_factors(monkeypatch):
    plain_svd = np.linalg.svd

    both_reflected = []

    def flipped_svd(F):
        U, sigma, Vt = plain_svd(F)
        U, Vt = U.copy(), Vt.copy()
        flip = np.linalg.det(U) > 0.0
        U[flip, :, -1] *= -1.0
        Vt[flip, -1, :] *= -1.0
        both_reflected.append(
            np.any((np.linalg.det(U) < 0.0) & (np.linalg.det(Vt) < 0.0))
        )
        return U, sigma, Vt

    monkeypatch.setattr(np.linalg, "svd", flipped_svd)
    for d in (2, 3):
        F = random_matrices(d, seed=7)
        both_reflected.clear()
        U, sigma, V = fem.svd_rv(F)
        assert any(both_reflected)
        rebuilt = (U * sigma[:, None, :]) @ np.swapaxes(V, 1, 2)
        assert np.allclose(rebuilt, F)
        assert np.allclose(np.linalg.det(U), 1.0)
        assert np.allclose(np.linalg.det(V), 1.0)
        assert np.all(sigma[:, :-1] >= 0.0)
        signs = np.sign(sigma[:, -1])
        assert np.all(signs == np.sign(np.linalg.det(F)))


def test_svd_rv_of_a_single_reflection():
    F = np.diag([-1.0, 1.0])
    U, sigma, V = fem.svd_rv(F)
    assert np.allclose(U @ np.diag(sigma) @ V.T, F)
    assert np.allclose(sigma, [1.0, -1.0])
    assert np.isclose(np.linalg.det(U), 1.0)
    assert np.isclose(np.linalg.det(V), 1.0)


def test_polar_rv_gives_rotation_times_symmetric():
    for d in (2, 3):
        F = random_matrices(d, seed=5)
        R, S = fem.polar_rv(F)
        assert np.allclose(R @ S, F)
        eye = np.broadcast_to(np.eye(d), R.shape)
        assert np.allclose(np.swapaxes(R, 1, 2) @ R, eye)
        assert np.allclose(np.linalg.det(R), 1.0)
        assert np.allclose(S, np.swapaxes(S, 1, 2))


def test_arap_equals_sigma_score():
    F = random_matrices(3, seed=6)
    _, sigma, _ = fem.svd_rv(F)
    expected = np.sum((sigma - 1.0) ** 2, axis=1)
    assert np.allclose(fem.arap_energy(F), expected)


def test_closest_rotation_2d_matches_polar():
    F = random_matrices(2, seed=7)
    R, _ = fem.polar_rv(F)
    assert np.allclose(fem.closest_rotation_2d(F), R)
    a = F[:, 0, 0] + F[:, 1, 1]
    b = F[:, 1, 0] - F[:, 0, 1]
    closed = np.sum(F * F, axis=(1, 2)) + 2.0 - 2.0 * np.hypot(a, b)
    assert np.allclose(fem.arap_energy(F), closed)


def test_no_rotation_is_closer_than_r():
    F = random_matrices(2, count=50, seed=8)
    best = fem.arap_energy(F)
    for theta in np.linspace(0.0, 2.0 * np.pi, 73):
        other = np.sum((F - rotation(theta)) ** 2, axis=(1, 2))
        assert np.all(other >= best - 1e-12)


def test_vec_is_column_major():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert np.allclose(fem.vec(A), A.flatten(order="F"))
    stack = random_matrices(3, count=5)
    assert np.allclose(fem.unvec(fem.vec(stack)), stack)


def test_b_maps_corners_to_vec_f():
    rest, triangles, x = perturbed_grid(scale=0.3, seed=9)
    mesh = fem.TriangleMesh(rest, triangles)
    B = fem.dfdx_matrices(mesh.dm_inv)
    q = x[fem.element_dofs(triangles)]
    F = mesh.deformation_gradients(x)
    Bq = np.einsum("mkj,mj->mk", B, q)
    assert np.allclose(Bq, fem.vec(F))


def test_det_derivatives_match_differences():
    v = fem.vec(random_matrices(2, count=1, seed=10)[0])

    def det(w):
        return np.linalg.det(fem.unvec(w))

    def grad(w):
        return fem.vec(fem.det_gradient_2d(fem.unvec(w)))

    fd = central_difference_gradient(det, v)
    assert_relative_close(grad(v), fd)
    fd = central_difference_jacobian(grad, v)
    assert_relative_close(fem.det_hessian_2d(), fd)


def assert_material_derivatives(material, F):
    v = fem.vec(F)

    def psi(w):
        return material.psi(fem.unvec(w))

    def pk1(w):
        return fem.vec(material.pk1(fem.unvec(w)))

    fd = central_difference_gradient(psi, v)
    assert_relative_close(pk1(v), fd)
    fd = central_difference_jacobian(pk1, v)
    assert_relative_close(material.dpdf(F), fd)


def test_area_penalty_material_derivatives():
    material = fem.AreaPenalty(kappa=3.0)
    for F in random_matrices(2, count=6, seed=11):
        assert_material_derivatives(material, F)


def test_chain_rule_matches_differences():
    rest, triangles, x = perturbed_grid(scale=0.2, seed=12)
    mesh = fem.TriangleMesh(rest, triangles)
    material = fem.AreaPenalty(kappa=3.0)

    def energy(y):
        return fem.elastic_energy(mesh, material, y)

    def forces(y):
        return fem.elastic_forces(mesh, material, y)

    fd = central_difference_gradient(energy, x)
    assert_relative_close(forces(x), -fd)
    K = fem.elastic_force_jacobian(mesh, material, x)
    fd = central_difference_jacobian(forces, x)
    assert_relative_close(K, fd)
    assert np.allclose(K, K.T)


def test_chain_rule_reproduces_the_area_term():
    rest, triangles, x = perturbed_grid(scale=0.3, seed=13)
    mesh = fem.TriangleMesh(rest, triangles)
    kappa = 2.5
    material = fem.AreaPenalty(kappa)
    a = mesh.rest_areas
    old_energy = fem.area_penalty_energy(x, triangles, a, kappa)
    old_grad = fem.area_penalty_gradient(x, triangles, a, kappa)
    new_energy = fem.elastic_energy(mesh, material, x)
    assert np.isclose(new_energy, old_energy)
    assert np.allclose(fem.elastic_forces(mesh, material, x), -old_grad)


def test_forces_conserve_momentum():
    rest, triangles, x = perturbed_grid(scale=0.3, seed=14)
    mesh = fem.TriangleMesh(rest, triangles)
    material = fem.AreaPenalty(kappa=4.0)
    f = fem.elastic_forces(mesh, material, x).reshape(-1, 2)
    assert np.allclose(f.sum(axis=0), 0.0)
    K = fem.elastic_force_jacobian(mesh, material, x)
    n = len(rest)
    for shift in ([1.0, 0.0], [0.0, 1.0]):
        assert np.allclose(K @ np.tile(shift, n), 0.0)


def test_area_hessian_is_indefinite_unless_j_is_one():
    material = fem.AreaPenalty(kappa=2.0)
    for F in (
        np.diag([0.8, 1.0]),
        np.diag([1.3, 1.0]),
        np.diag([-1.0, 1.0]),
        rotation(0.3) * 0.7,
    ):
        lowest = np.linalg.eigvalsh(material.dpdf(F))[0]
        J = np.linalg.det(F)
        assert np.isclose(lowest, -2.0 * abs(J - 1.0))
    H = material.dpdf(rotation(0.3))
    assert np.linalg.eigvalsh(H)[0] > -1e-12


def test_project_psd():
    material = fem.AreaPenalty(kappa=2.0)
    H = fem.project_psd(material.dpdf(np.diag([0.8, 1.0])))
    assert np.allclose(H, H.T)
    assert np.linalg.eigvalsh(H)[0] > -1e-12
    A = random_matrices(4, count=1, seed=15)[0]
    assert np.allclose(fem.project_psd(A @ A.T), A @ A.T)
    rest, triangles, x = perturbed_grid(scale=0.3, seed=16)
    mesh = fem.TriangleMesh(rest, triangles)
    K = fem.elastic_force_jacobian(mesh, material, x, project=True)
    assert np.linalg.eigvalsh(K)[-1] < 1e-10


def test_stvk_psi_matches_both_forms():
    F = random_matrices(2, count=20, seed=17)
    mu, lam = 2.0, 5.0
    shear = fem.stvk_psi(F, mu, 0.0)
    assert np.allclose(shear, 0.25 * mu * fem.green_score(F))
    E = fem.green_strain(F)
    trace = E[:, 0, 0] + E[:, 1, 1]
    full = fem.stvk_psi(F, mu, lam)
    assert np.allclose(full - shear, 0.5 * lam * trace**2)
    for blind in (rotation(0.4), np.diag([-1.0, 1.0])):
        assert np.isclose(fem.stvk_psi(blind, mu, lam), 0.0)


def test_lame_parameters():
    mu, lam = fem.lame_parameters(1.0, 0.3)
    assert np.isclose(mu, 1.0 / 2.6)
    assert np.isclose(lam, 0.3 / (1.3 * 0.4))
    assert fem.lame_parameters(2.0, 0.0) == (1.0, 0.0)
    for E, nu in ((1.0, 0.3), (5.0, 0.49), (2.0, -0.5)):
        mu, lam = fem.lame_parameters(E, nu)
        assert np.isclose(mu * (3 * lam + 2 * mu) / (lam + mu), E)
        assert np.isclose(lam / (2 * (lam + mu)), nu)
    for bad in (0.5, -1.0):
        try:
            fem.lame_parameters(1.0, bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_corotational_psi():
    mu, lam = 1.5, 4.0
    for theta in (0.0, 0.7, 2.5):
        assert np.isclose(fem.corotational_psi(rotation(theta), mu, lam), 0.0)
    for d in (2, 3):
        F = random_matrices(d, count=50, seed=40)
        arap = fem.corotational_psi(F, mu, 0.0)
        assert np.allclose(arap, mu * fem.arap_energy(F))
        _, sigma, _ = fem.svd_rv(F)
        volume = fem.corotational_psi(F, mu, lam) - arap
        expected = 0.5 * lam * (sigma.sum(axis=-1) - d) ** 2
        assert np.allclose(volume, expected)
    F = random_matrices(2, count=50, seed=41)
    a = F[:, 0, 0] + F[:, 1, 1]
    b = F[:, 1, 0] - F[:, 0, 1]
    r = np.hypot(a, b)
    closed = mu * (fem.frobenius_sq(F) + 2 - 2 * r) + 0.5 * lam * (r - 2) ** 2
    assert np.allclose(fem.corotational_psi(F, mu, lam), closed)


def test_rotation_gradient_2d_matches_differences():
    for F in random_matrices(2, count=6, seed=42):

        def rot(w):
            return fem.vec(fem.closest_rotation_2d(fem.unvec(w)))

        fd = central_difference_jacobian(rot, fem.vec(F))
        assert_relative_close(fem.rotation_gradient_2d(F), fd)


def test_corotational_material_derivatives():
    material = fem.CoRotational(mu=1.3, lam=2.7)
    for F in random_matrices(2, count=8, seed=43):
        assert_material_derivatives(material, F)
    assert np.allclose(material.pk1(rotation(0.9)), 0.0)


def test_corotational_mesh_derivatives():
    rest, triangles, x = perturbed_grid(scale=0.2, seed=44)
    mesh = fem.TriangleMesh(rest, triangles)
    material = fem.CoRotational(*fem.lame_parameters(2.0, 0.4))

    def energy(y):
        return fem.elastic_energy(mesh, material, y)

    def forces(y):
        return fem.elastic_forces(mesh, material, y)

    fd = central_difference_gradient(energy, x)
    assert_relative_close(forces(x), -fd)
    fd = central_difference_jacobian(forces, x)
    assert_relative_close(fem.elastic_force_jacobian(mesh, material, x), fd)


def test_corotational_hessian_eigenvalues():
    mu, lam = 1.3, 2.7
    material = fem.CoRotational(mu, lam)
    Z = np.eye(4)[[0, 2, 1, 3]]
    i = fem.vec(np.eye(2))
    linear = mu * (np.eye(4) + Z) + lam * np.outer(i, i)
    assert np.allclose(material.dpdf(np.eye(2)), linear)
    stretched = rotation(0.4) @ np.diag([1.5, 1.1])
    for F in (np.diag([0.6, 0.9]), stretched):
        r = np.linalg.svd(F, compute_uv=False).sum()
        twist = 2 * (mu + lam) * (r - 2) / r
        expected = [2 * mu, 2 * mu, 2 * mu + 2 * lam, twist]
        expected = np.sort(expected)
        values = np.linalg.eigvalsh(material.dpdf(F))
        assert np.allclose(values, expected)


def test_corotational_dpdf_near_zero_r():
    mu, lam = 1.3, 2.7
    material = fem.CoRotational(mu, lam)
    r = 1e-9
    H = material.dpdf(np.diag([-1.0, 1.0 + r]))
    assert np.all(np.isfinite(H))
    lowest = np.linalg.eigvalsh(0.5 * (H + H.T))[0]
    assert np.isclose(lowest, 2 * (mu + lam) * (r - 2) / r, rtol=1e-3)


def test_plane_strain_constants():
    E, nu, e = 3.0, 0.3, 1e-5
    material = fem.CoRotational(*fem.lame_parameters(E, nu))
    y = 0.0
    for _ in range(10):
        F = np.diag([1.0 + e, 1.0 + y])
        y -= material.pk1(F)[1, 1] / material.dpdf(F)[3, 3]
    F = np.diag([1.0 + e, 1.0 + y])
    assert np.isclose(-y / e, nu / (1.0 - nu), rtol=1e-4)
    stress = material.pk1(F)[0, 0]
    assert np.isclose(stress / e, E / (1.0 - nu**2), rtol=1e-4)


def test_corotational_block_loses_area_when_stretched():
    def area_ratio(nu):
        material = fem.CoRotational(*fem.lame_parameters(1.0, nu))
        mesh, p = fem.clamped_block(material, 1.5, n=5)
        area = fem.signed_areas(p, mesh.triangles).sum()
        return area / mesh.rest_areas.sum(), p

    ratio, p = area_ratio(0.0)
    assert np.isclose(ratio, 1.5)
    assert np.allclose(p[:, 0], np.tile(np.linspace(0, 1, 5), 5))
    ratio, _ = area_ratio(0.49)
    assert ratio < 0.8


def rest_stress(psi, d):
    def flat(w):
        return float(psi(fem.unvec(w)))

    return fem.unvec(central_difference_gradient(flat, fem.vec(np.eye(d))))


def test_neo_hookean_family_at_rest():
    mu, lam = 1.3, 2.9
    stress_free = (
        fem.neo_hookean_psi,
        fem.ogden_psi,
        fem.bower_psi,
        fem.stable_neo_hookean_psi,
    )
    for d in (2, 3):
        I = np.eye(d)
        for psi in stress_free + (fem.wang_psi, fem.smoosh_psi):
            assert np.isclose(psi(I, mu, lam), 0.0)
        expected = [(psi, 0.0 * I) for psi in stress_free]
        expected += [(fem.smoosh_psi, mu * I), (fem.wang_psi, 0.5 * lam * I)]
        for psi, stress in expected:
            fd = rest_stress(lambda F: psi(F, mu, lam), d)
            assert np.allclose(fd, stress, atol=1e-6)
        fd = rest_stress(lambda F: fem.dirichlet_psi(F, mu), d)
        assert np.allclose(fd, mu * I, atol=1e-6)


def test_isochoric_exponent_must_follow_the_dimension():
    mu = 1.5

    def three_d_exponent(F):
        J = np.linalg.det(F)
        scaled = J ** (-2.0 / 3.0) * np.sum(F * F)
        return 0.5 * mu * (scaled - 2.0)

    stress = rest_stress(three_d_exponent, 2)
    assert np.allclose(stress, mu / 3.0 * np.eye(2), atol=1e-6)


def test_which_energies_survive_zero_volume():
    mu, lam = 1.0, 4.0
    singular = (fem.neo_hookean_psi, fem.ogden_psi, fem.bower_psi, fem.wang_psi)
    for F in (np.diag([1.0, 0.0]), np.diag([1.2, -0.5])):
        for psi in singular:
            assert psi(F, mu, lam) == np.inf
        for psi in (fem.smoosh_psi, fem.stable_neo_hookean_psi):
            assert np.isfinite(psi(F, mu, lam))
    near = [fem.neo_hookean_psi(np.diag([1.0, j]), mu, lam) for j in (1e-2, 1e-4, 1e-8)]
    assert near[0] < near[1] < near[2]


def test_dirichlet_term_is_cotangent_springs():
    rng = np.random.default_rng(51)
    rest = np.array([[0.0, 0.0], [1.2, 0.1], [0.3, 0.9]])
    x = rest + 0.4 * rng.standard_normal((3, 2))
    mesh = fem.TriangleMesh(rest, np.array([[0, 1, 2]]))
    F = mesh.deformation_gradients(x)[0]
    springs = 0.0
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        a, b = rest[i] - rest[k], rest[j] - rest[k]
        cot = a @ b / abs(a[0] * b[1] - a[1] * b[0])
        springs += 0.5 * cot * np.sum((x[i] - x[j]) ** 2)
    assert np.isclose(mesh.rest_areas[0] * fem.frobenius_sq(F), springs)


def test_neo_hookean_material_derivatives():
    material = fem.NeoHookean(mu=1.3, lam=2.7)
    F = random_matrices(2, count=40, seed=52)
    for G in F[np.linalg.det(F) > 0.1][:8]:
        assert_material_derivatives(material, G)
    assert np.allclose(material.pk1(rotation(0.8)), 0.0)
    try:
        material.pk1(np.diag([1.0, -0.5]))
    except ValueError:
        return
    raise AssertionError("an inverted F must raise")


def test_stable_neo_hookean_material_derivatives():
    mu, lam = 1.3, 2.7
    for rest_stable in (True, False):
        material = fem.StableNeoHookean(mu, lam, rest_stable)
        for F in random_matrices(2, count=8, seed=53):
            assert_material_derivatives(material, F)
    snh = fem.StableNeoHookean(mu, lam)
    smoosh = fem.StableNeoHookean(mu, lam, rest_stable=False)
    assert np.allclose(snh.pk1(np.eye(2)), 0.0)
    assert np.allclose(smoosh.pk1(np.eye(2)), mu * np.eye(2))
    alpha = 1.0 + mu / lam
    for F in random_matrices(2, count=5, seed=54):
        J = np.linalg.det(F)
        alpha_form = 0.5 * mu * (np.sum(F * F) - 2.0) + 0.5 * lam * (J - alpha) ** 2
        expected = alpha_form - mu**2 / (2.0 * lam)
        assert np.isclose(snh.psi(F), expected)


def test_rest_hessians_and_the_lame_shift():
    mu, lam = 1.3, 2.7
    K = np.eye(4)[[0, 2, 1, 3]]
    i = fem.vec(np.eye(2))
    linear = mu * (np.eye(4) + K) + lam * np.outer(i, i)
    assert np.allclose(fem.det_hessian_2d(), np.outer(i, i) - K)
    I = np.eye(2)
    assert np.allclose(fem.NeoHookean(mu, lam).dpdf(I), linear)
    snh = fem.StableNeoHookean(mu, lam).dpdf(I)
    assert np.allclose(snh, linear - mu * np.outer(i, i))
    shifted = fem.StableNeoHookean.from_lame(mu, lam).dpdf(I)
    assert np.allclose(shifted, linear)


def test_shifted_snh_matches_neo_hookean_to_second_order():
    mu, lam = 1.3, 2.7
    G = np.random.default_rng(55).standard_normal((2, 2))
    nh = fem.NeoHookean(mu, lam)
    snh = fem.StableNeoHookean.from_lame(mu, lam)

    def gap(eps):
        F = np.eye(2) + eps * G
        return abs(nh.psi(F) - snh.psi(F))

    assert 6.0 < gap(1e-2) / gap(5e-3) < 10.0


def test_stable_neo_hookean_mesh_derivatives():
    rest, triangles, x = perturbed_grid(scale=0.3, seed=56)
    areas = fem.signed_areas(x.reshape(-1, 2), triangles)
    assert (areas < 0.0).any()
    mesh = fem.TriangleMesh(rest, triangles)
    lame = fem.lame_parameters(2.0, 0.4)
    material = fem.StableNeoHookean.from_lame(*lame)

    def energy(y):
        return fem.elastic_energy(mesh, material, y)

    def forces(y):
        return fem.elastic_forces(mesh, material, y)

    fd = central_difference_gradient(energy, x)
    assert_relative_close(forces(x), -fd)
    fd = central_difference_jacobian(forces, x)
    assert_relative_close(fem.elastic_force_jacobian(mesh, material, x), fd)


def test_free_smoosh_triangle_shrinks():
    mu, lam = 1.0, 3.0
    smoosh = fem.StableNeoHookean(mu, lam, rest_stable=False)
    s = np.sqrt(1.0 - mu / lam)
    assert np.allclose(smoosh.pk1(s * np.eye(2)), 0.0)
    weak = fem.StableNeoHookean(1.0, 0.8, rest_stable=False)
    for s in np.linspace(0.05, 1.0, 20):
        assert weak.pk1(s * np.eye(2))[0, 0] > 0.0


def block_area_ratio(material, height):
    mesh, p = fem.clamped_block(material, height, n=5)
    area = fem.signed_areas(p, mesh.triangles).sum()
    return area / mesh.rest_areas.sum(), mesh, p


def test_stable_neo_hookean_block_keeps_area():
    mu, lam = fem.lame_parameters(1.0, 0.3)
    smoosh = fem.StableNeoHookean(mu, lam, rest_stable=False)
    ratio, _, _ = block_area_ratio(smoosh, 1.0)
    assert ratio < 0.9
    snh = fem.StableNeoHookean.from_lame(mu, lam)
    _, mesh, p = block_area_ratio(snh, 1.0)
    assert np.allclose(p, mesh.rest, atol=1e-8)
    lame = fem.lame_parameters(1.0, 0.49)
    snh = fem.StableNeoHookean.from_lame(*lame)
    ratio, _, _ = block_area_ratio(snh, 1.5)
    assert abs(ratio - 1.0) < 0.03


def test_stable_neo_hookean_recovers_from_a_pancake():
    lame = fem.lame_parameters(1.0, 0.45)
    rest, triangles = fem.grid_mesh(5, 5)
    mesh = fem.TriangleMesh(rest, triangles)
    inner = (rest[:, 1] > 1e-9) & (rest[:, 1] < 1.0 - 1e-9)
    start = rest.copy()
    start[inner, 1] = 0.5
    flat = fem.signed_areas(start, triangles) == 0.0
    assert flat.sum() > 0
    nh = fem.NeoHookean(*lame)
    assert fem.elastic_energy(mesh, nh, start) == np.inf
    snh = fem.StableNeoHookean.from_lame(*lame)
    x = fem.minimize_energy(
        start.ravel(),
        np.repeat(inner, 2),
        lambda y: fem.elastic_energy(mesh, snh, y),
        lambda y: -fem.elastic_forces(mesh, snh, y),
    )
    assert np.allclose(x.reshape(-1, 2), rest, atol=1e-4)


def test_b_by_hand_matches_the_probe():
    _, triangles, x = perturbed_grid(scale=0.1, seed=29)
    rest = x.reshape(-1, 2)
    mesh = fem.TriangleMesh(rest, triangles)
    B = fem.dfdx_matrices_by_hand(mesh.dm_inv)
    assert np.allclose(B, fem.dfdx_matrices(mesh.dm_inv))
    g = B[:, [0, 2], :][:, :, ::2]
    assert np.allclose(g.sum(axis=2), 0.0)
    edges = fem.edge_matrices(rest, triangles)
    hat = np.swapaxes(g, 1, 2) @ edges
    expected = [[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]]
    assert np.allclose(hat, expected)


def test_det_blocks_flatten_to_h_j():
    blocks = np.zeros((2, 2, 2, 2))
    blocks[0, 0] = [[0.0, 0.0], [0.0, 1.0]]
    blocks[0, 1] = [[0.0, 0.0], [-1.0, 0.0]]
    blocks[1, 0] = [[0.0, -1.0], [0.0, 0.0]]
    blocks[1, 1] = [[1.0, 0.0], [0.0, 0.0]]
    H = fem.flatten_blocks(blocks)
    assert np.allclose(H, fem.det_hessian_2d())


def test_green_score_derivatives():
    F = random_matrices(2, count=1, seed=30)[0]
    v = fem.vec(F)
    I = np.eye(2)

    def quartic(w):
        A = fem.unvec(w)
        return np.sum((A.T @ A) ** 2)

    def score(w):
        return float(fem.green_score(fem.unvec(w)))

    fd = central_difference_gradient(quartic, v)
    assert_relative_close(fem.vec(4.0 * F @ F.T @ F), fd)
    fd = central_difference_gradient(score, v)
    assert_relative_close(fem.vec(4.0 * F @ (F.T @ F - I)), fd)


def test_stvk_material_derivatives():
    material = fem.StVK(mu=2.0, lam=5.0)
    for d in (2, 3):
        for F in random_matrices(d, count=6, seed=31):
            assert_material_derivatives(material, F)
    for F in (np.eye(2), rotation(0.7), np.diag([-1.0, 1.0])):
        assert np.allclose(material.pk1(F), 0.0)
    F = random_matrices(2, count=1, seed=32)[0]
    expected = 2.0 * F @ (F.T @ F - np.eye(2))
    shear = fem.StVK(mu=2.0, lam=0.0)
    assert np.allclose(shear.pk1(F), expected)


def test_stvk_hessian_under_uniform_compression():
    mu, lam = 2.0, 5.0
    material = fem.StVK(mu, lam)
    for s in (0.5, 0.8, 1.0, 1.2):
        beta = (mu + lam) * (s * s - 1.0)
        expected = sorted(
            [
                beta,
                beta + 2 * mu * s * s,
                beta + 2 * mu * s * s,
                (mu + lam) * (3 * s * s - 1.0),
            ]
        )
        H = material.dpdf(s * np.eye(2))
        assert np.allclose(np.linalg.eigvalsh(H), expected)
    H = material.dpdf(np.eye(2))
    assert np.allclose(np.linalg.eigvalsh(H), [0.0, 2 * mu, 2 * mu, 2 * mu + 2 * lam])


def test_elastic_system_derivatives_and_mass():
    rest, triangles, x = perturbed_grid(scale=0.2, seed=33)
    mesh = fem.TriangleMesh(rest, triangles)
    material = fem.StVK(mu=2.0, lam=5.0)
    system = fem.ElasticSystem(mesh, material, density=3.0, project=False)
    v = np.zeros_like(x)
    fd = central_difference_gradient(system.energy, x)
    assert_relative_close(system.forces(x, v), -fd)
    fd = central_difference_jacobian(lambda y: system.forces(y, v), x)
    assert_relative_close(system.force_jacobian(x), fd)
    assert system.mass.shape == x.shape
    assert np.isclose(system.mass.sum(), 2 * 3.0 * 1.0)
    weight = system.forces(rest.ravel(), v).reshape(-1, 2)
    assert np.allclose(weight.sum(axis=0), [0.0, -9.8 * 3.0])


def test_elastic_system_projection_and_momentum():
    rest, triangles, x = perturbed_grid(scale=0.2, seed=34)
    mesh = fem.TriangleMesh(rest, triangles)
    material = fem.StVK(mu=2.0, lam=5.0)
    exact = fem.ElasticSystem(mesh, material, project=False)
    clamped = fem.ElasticSystem(mesh, material, gravity=(0, 0))
    squashed = 0.6 * rest.ravel()
    K = exact.force_jacobian(squashed)
    assert np.linalg.eigvalsh(K)[-1] > 1.0
    K = clamped.force_jacobian(squashed)
    assert np.linalg.eigvalsh(K)[-1] < 1e-10
    rng = np.random.default_rng(35)
    v = rng.standard_normal(x.size)
    dt, m = 0.05, clamped.mass
    A = np.diag(m) - dt**2 * clamped.force_jacobian(x)
    b = dt**2 * clamped.forces(x, v) + dt * m * v
    v_new = np.linalg.solve(A, b) / dt
    for axis in (0, 1):
        before = (m * v)[axis::2].sum()
        assert np.isclose((m * v_new)[axis::2].sum(), before)


def test_cantilever_settles_at_the_static_sag():
    lame = fem.lame_parameters(1000.0, 0.3)
    material = fem.StVK(*lame)
    system, xs, vs = fem.drop_cantilever(material, 0.25, 40)
    rest, triangles = system.mesh.rest, system.mesh.triangles
    for x in xs:
        p = x.reshape(-1, 2)
        assert fem.signed_areas(p, triangles).min() > 0
    left = rest[:, 0] < 1e-9
    assert np.all(xs[-1].reshape(-1, 2)[left] == rest[left])
    assert np.abs(vs[-1]).max() < 1e-6
    static = fem.minimize_energy(
        rest.ravel(),
        np.repeat(~left, 2),
        system.energy,
        lambda y: -system.forces(y, 0.0 * y),
    )
    assert np.abs(xs[-1] - static).max() < 1e-4
    tip_y = 2 * 8 + 1
    assert -0.6 < xs[-1][tip_y] < -0.5


def test_projection_fixes_the_solve_not_the_step():
    rest, triangles = fem.grid_mesh(5, 5)
    mesh = fem.TriangleMesh(rest, triangles)
    material = fem.StVK(*fem.lame_parameters(1000.0, 0.3))
    system = fem.ElasticSystem(mesh, material, gravity=(0, 0))
    x = 0.5 * rest.ravel()
    dt = 0.03
    K = system.force_jacobian(x)
    assert np.allclose(K, 0.0)
    A = np.diag(system.mass) - dt**2 * K
    b = dt**2 * system.forces(x, 0.0 * x)
    x_new = x + np.linalg.solve(A, b)
    before = fem.elastic_energy(mesh, material, x)
    after = fem.elastic_energy(mesh, material, x_new)
    assert after > 1e3 * before
