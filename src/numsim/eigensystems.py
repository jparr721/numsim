import numpy as np


def vec(A):
    return A.flatten(order="F")


def unvec(v):
    d = int(round(np.sqrt(v.size)))
    return v.reshape(d, d, order="F")


def cauchy_green_invariants(F):
    C = F.T @ F
    return np.trace(C), np.sum(C * C), np.linalg.det(C)


def star_invariant(F):
    i_c, ii_c, _ = cauchy_green_invariants(F)
    return 0.5 * (i_c**2 - ii_c)


def geometric_invariants(sigma):
    s2 = np.asarray(sigma, dtype=float) ** 2
    d = s2.size
    area = sum(s2[i] * s2[j] for i in range(d) for j in range(i + 1, d))
    return s2.sum(), area, s2.prod()


def neo_hookean_psi(F, mu, lam):
    d = F.shape[0]
    i_c = cauchy_green_invariants(F)[0]
    log_j = np.log(np.linalg.det(F))
    return 0.5 * mu * (i_c - d) - mu * log_j + 0.5 * lam * log_j**2


def stvk_psi(F, mu, lam):
    d = F.shape[0]
    i_c, ii_c, _ = cauchy_green_invariants(F)
    e_norm2 = 0.25 * ii_c - 0.5 * i_c + 0.25 * d
    return mu * e_norm2 + 0.125 * lam * (i_c - d) ** 2


ARRUDA_BOYCE_C = (1 / 2, 1 / 20, 11 / 1050, 19 / 7000, 519 / 673750)


def arruda_boyce_alphas(mu, locking_stretch):
    return [mu * c / locking_stretch ** (2 * i) for i, c in enumerate(ARRUDA_BOYCE_C)]


def arruda_boyce_psi(F, alphas):
    d = F.shape[0]
    i_c = cauchy_green_invariants(F)[0]
    return sum(a * (i_c**i - d**i) for i, a in enumerate(alphas, start=1))


def mooney_rivlin_psi(F, coeffs):
    d = F.shape[0]
    a = cauchy_green_invariants(F)[0] - d
    b = star_invariant(F) - d * (d - 1) / 2
    return sum(m * a**r * b**s for (r, s), m in coeffs.items())


def fd_energy_gradient(psi, F, h=1e-6):
    f = vec(F)
    g = np.empty(f.size)
    for i in range(f.size):
        step = np.zeros(f.size)
        step[i] = h
        g[i] = psi(unvec(f + step)) - psi(unvec(f - step))
        g[i] /= 2.0 * h
    return g


def fd_energy_hessian(psi, F, h=1e-4):
    f = vec(F)
    n = f.size
    steps = h * np.eye(n)
    H = np.empty((n, n))
    for i in range(n):
        for j in range(i, n):
            pp, pm = steps[i] + steps[j], steps[i] - steps[j]
            H[i, j] = (
                psi(unvec(f + pp))
                - psi(unvec(f + pm))
                - psi(unvec(f - pm))
                + psi(unvec(f - pp))
            )
            H[i, j] /= 4.0 * h * h
            H[j, i] = H[i, j]
    return H


def numeric_eigensystem(H):
    eigenvalues, eigenmatrices = np.linalg.eigh(0.5 * (H + H.T))
    return eigenvalues, eigenmatrices


def project_eigensystem(eigenvalues, eigenmatrices):
    clamped = np.maximum(eigenvalues, 0.0)
    return (eigenmatrices * clamped) @ eigenmatrices.T


def clamp_hessian(H):
    return project_eigensystem(*numeric_eigensystem(H))


def first_invariant_gradient(F):
    return 2.0 * vec(F)


def first_invariant_hessian(d):
    return 2.0 * np.eye(d * d)


def volume_gradient(F):
    if F.shape[0] == 2:
        return np.array([F[1, 1], -F[0, 1], -F[1, 0], F[0, 0]])
    f0, f1, f2 = F.T
    return np.concatenate([np.cross(f1, f2), np.cross(f2, f0), np.cross(f0, f1)])


def cross_matrix(f):
    return np.array([[0.0, -f[2], f[1]], [f[2], 0.0, -f[0]], [-f[1], f[0], 0.0]])


def volume_hessian(F):
    if F.shape[0] == 2:
        H = np.zeros((4, 4))
        H[0, 3] = H[3, 0] = 1.0
        H[1, 2] = H[2, 1] = -1.0
        return H
    f0, f1, f2 = (cross_matrix(f) for f in F.T)
    Z = np.zeros((3, 3))
    return np.block([[Z, -f2, f1], [f2, Z, -f0], [-f1, f0, Z]])


def snh_alpha(mu, lam):
    return 1.0 + mu / lam


def stable_neo_hookean_psi(F, mu, lam):
    d = F.shape[0]
    j_minus = np.linalg.det(F) - snh_alpha(mu, lam)
    return 0.5 * mu * (np.sum(F * F) - d) + 0.5 * lam * j_minus**2


def stable_neo_hookean_pk1(F, mu, lam):
    j_minus = np.linalg.det(F) - snh_alpha(mu, lam)
    return mu * F + lam * j_minus * unvec(volume_gradient(F))


def stable_neo_hookean_hessian(F, mu, lam):
    d = F.shape[0]
    g = volume_gradient(F)
    j_minus = np.linalg.det(F) - snh_alpha(mu, lam)
    return mu * np.eye(d * d) + lam * np.outer(g, g) + lam * j_minus * volume_hessian(F)


def rotation_variant_svd(F):
    U, sigma, Vt = np.linalg.svd(F)
    V = Vt.T.copy()
    if np.linalg.det(U) < 0:
        U[:, -1] = -U[:, -1]
        sigma[-1] = -sigma[-1]
    if np.linalg.det(V) < 0:
        V[:, -1] = -V[:, -1]
        sigma[-1] = -sigma[-1]
    return U, sigma, V


MODE_PLANES = {2: [(0, 1)], 3: [(0, 1), (1, 2), (0, 2)]}


def twist_flip_basis(U, V):
    d = U.shape[0]
    twists, flips = [], []
    for i, j in MODE_PLANES[d]:
        T, L = np.zeros((d, d)), np.zeros((d, d))
        T[j, i], T[i, j] = 1.0, -1.0
        L[j, i], L[i, j] = 1.0, 1.0
        twists.append(vec(U @ T @ V.T) / np.sqrt(2.0))
        flips.append(vec(U @ L @ V.T) / np.sqrt(2.0))
    return np.array(twists).T, np.array(flips).T


def scaling_basis(U, V):
    d = U.shape[0]
    return np.array([vec(np.outer(U[:, k], V[:, k])) for k in range(d)]).T


def scaling_eigensystem(block, U, V):
    values, z = np.linalg.eigh(block)
    return values, scaling_basis(U, V) @ z


def volume_scaling_block(sigma):
    d = sigma.size
    A = np.zeros((d, d))
    for i, j in MODE_PLANES[d]:
        A[i, j] = A[j, i] = np.prod(np.delete(sigma, [i, j]))
    return A


def volume_eigensystem(F):
    U, sigma, V = rotation_variant_svd(F)
    A = volume_scaling_block(sigma)
    scale_values, scale_modes = scaling_eigensystem(A, U, V)
    planes = MODE_PLANES[F.shape[0]]
    twist_values = np.array([A[i, j] for i, j in planes])
    twists, flips = twist_flip_basis(U, V)
    values = np.concatenate([scale_values, twist_values, -twist_values])
    return values, np.hstack([scale_modes, twists, flips])


def volume_scaling_eigenvalues(sigma):
    if sigma.size == 2:
        return np.array([-1.0, 1.0])
    i_c, j = np.sum(sigma**2), np.prod(sigma)
    if i_c == 0.0:
        return np.zeros(3)
    c = 3.0 * j / i_c * np.sqrt(3.0 / i_c)
    phi = np.arccos(np.clip(c, -1.0, 1.0)) / 3.0
    k = np.arange(3)
    r = 2.0 * np.sqrt(i_c / 3.0)
    roots = r * np.cos(phi + 2.0 * np.pi * k / 3.0)
    return np.sort(roots)


def first_invariant_eigensystem(F):
    d = F.shape[0]
    return 2.0 * np.ones(d * d), volume_eigensystem(F)[1]


def scale_and_shift(eigensystem, scale, shift):
    values, vectors = eigensystem
    return scale * values + shift, vectors


def scaled_sum_eigensystem(F, b, a):
    return scale_and_shift(volume_eigensystem(F), a, 2.0 * b)


def singular_cofactors(sigma):
    return np.array([np.prod(np.delete(sigma, k)) for k in range(sigma.size)])


def invariant_scaling_block(sigma, dpsi, d2psi):
    d = sigma.size
    G = np.vstack([2.0 * sigma, singular_cofactors(sigma)])
    return (
        2.0 * dpsi[0] * np.eye(d)
        + dpsi[1] * volume_scaling_block(sigma)
        + G.T @ d2psi @ G
    )


def invariant_energy_eigensystem(F, dpsi, d2psi):
    U, sigma, V = rotation_variant_svd(F)
    d = sigma.size
    block = invariant_scaling_block(sigma, dpsi, d2psi)
    values, modes = scaling_eigensystem(block, U, V)
    rest, Q = scaled_sum_eigensystem(F, dpsi[0], dpsi[1])
    return (np.concatenate([values, rest[d:]]), np.hstack([modes, Q[:, d:]]))


def stable_neo_hookean_eigensystem(F, mu, lam):
    j_minus = np.linalg.det(F) - snh_alpha(mu, lam)
    d2psi = np.array([[0.0, 0.0], [0.0, lam]])
    return invariant_energy_eigensystem(F, (0.5 * mu, lam * j_minus), d2psi)


def stable_neo_hookean_projected_hessian(F, mu, lam):
    return project_eigensystem(*stable_neo_hookean_eigensystem(F, mu, lam))


def polar_rotation(F):
    U, _, V = rotation_variant_svd(F)
    return U @ V.T


def rotation_twist_values(sigma):
    return np.array([2.0 / (sigma[i] + sigma[j]) for i, j in MODE_PLANES[sigma.size]])


def rotation_gradient(F):
    U, sigma, V = rotation_variant_svd(F)
    twists = twist_flip_basis(U, V)[0]
    return (twists * rotation_twist_values(sigma)) @ twists.T


def rotation_gradient_eigensystem(F):
    U, sigma, V = rotation_variant_svd(F)
    d = sigma.size
    rho = rotation_twist_values(sigma)
    twists, flips = twist_flip_basis(U, V)
    zeros = np.zeros(rho.size)
    values = np.concatenate([np.zeros(d), rho, zeros])
    return values, np.hstack([scaling_basis(U, V), twists, flips])


def arap_psi(F, mu):
    return 0.5 * mu * np.sum((F - polar_rotation(F)) ** 2)


def arap_pk1(F, mu):
    return mu * (F - polar_rotation(F))


def arap_hessian(F, mu):
    d = F.shape[0]
    return mu * (np.eye(d * d) - rotation_gradient(F))


def arap_eigensystem(F, mu):
    return scale_and_shift(rotation_gradient_eigensystem(F), -mu, mu)


def corotational_psi(F, mu, lam):
    R = polar_rotation(F)
    stretch = np.trace(R.T @ F) - F.shape[0]
    return 0.5 * mu * np.sum((F - R) ** 2) + 0.5 * lam * stretch**2


def corotational_pk1(F, mu, lam):
    R = polar_rotation(F)
    stretch = np.trace(R.T @ F) - F.shape[0]
    return mu * (F - R) + lam * stretch * R


def corotational_hessian(F, mu, lam):
    d = F.shape[0]
    R = polar_rotation(F)
    stretch = np.trace(R.T @ F) - d
    r = vec(R)
    return (
        mu * np.eye(d * d)
        + lam * np.outer(r, r)
        + (lam * stretch - mu) * rotation_gradient(F)
    )


def corotational_eigensystem(F, mu, lam):
    U, sigma, V = rotation_variant_svd(F)
    d = sigma.size
    weight = lam * (np.sum(sigma) - d) - mu
    rest, Q = scale_and_shift(rotation_gradient_eigensystem(F), weight, mu)
    block = mu * np.eye(d) + lam * np.ones((d, d))
    values, modes = scaling_eigensystem(block, U, V)
    return (np.concatenate([values, rest[d:]]), np.hstack([modes, Q[:, d:]]))


def stretch_invariants(F):
    sigma = rotation_variant_svd(F)[1]
    return np.sum(sigma), np.sum(sigma**2), np.prod(sigma)


def cauchy_green_from_stretch(invariants, d):
    i1, i2, i3 = invariants
    if d == 2:
        ii_c = i2**2 - 2.0 * i3**2
    else:
        ii_c = 0.5 * (i2**2 - i1**4) + i1**2 * i2 + 4.0 * i1 * i3
    return i2, ii_c, i3**2


def stretch_invariant_gradients(F):
    return np.column_stack(
        [vec(polar_rotation(F)), first_invariant_gradient(F), volume_gradient(F)]
    )


def stretch_invariant_hessians(F):
    d = F.shape[0]
    return (rotation_gradient(F), first_invariant_hessian(d), volume_hessian(F))


def isotropic_pk1(F, dpsi):
    return unvec(stretch_invariant_gradients(F) @ dpsi)


def isotropic_hessian(F, dpsi, d2psi):
    grads = stretch_invariant_gradients(F)
    H = grads @ d2psi @ grads.T
    for weight, H_k in zip(dpsi, stretch_invariant_hessians(F)):
        H = H + weight * H_k
    return H


def isotropic_scaling_block(sigma, dpsi, d2psi):
    d = sigma.size
    G = np.vstack([np.ones(d), 2.0 * sigma, singular_cofactors(sigma)])
    return (
        2.0 * dpsi[1] * np.eye(d)
        + dpsi[2] * volume_scaling_block(sigma)
        + G.T @ d2psi @ G
    )


def isotropic_twist_flip_values(sigma, dpsi):
    A_J = volume_scaling_block(sigma)
    planes = MODE_PLANES[sigma.size]
    other = np.array([A_J[i, j] for i, j in planes])
    twist = dpsi[0] * rotation_twist_values(sigma) + 2.0 * dpsi[1] + dpsi[2] * other
    flip = 2.0 * dpsi[1] - dpsi[2] * other
    return twist, flip


def isotropic_eigensystem(F, dpsi, d2psi):
    U, sigma, V = rotation_variant_svd(F)
    block = isotropic_scaling_block(sigma, dpsi, d2psi)
    values, modes = scaling_eigensystem(block, U, V)
    twist, flip = isotropic_twist_flip_values(sigma, dpsi)
    twists, flips = twist_flip_basis(U, V)
    return (np.concatenate([values, twist, flip]), np.hstack([modes, twists, flips]))


def isotropic_projected_hessian(F, dpsi, d2psi):
    return project_eigensystem(*isotropic_eigensystem(F, dpsi, d2psi))


def arap_invariant_parts(F, mu):
    d = F.shape[0]
    i1, i2, _ = stretch_invariants(F)
    psi = 0.5 * mu * (i2 - 2.0 * i1 + d)
    return psi, np.array([-mu, 0.5 * mu, 0.0]), np.zeros((3, 3))


def corotational_invariant_parts(F, mu, lam):
    psi, dpsi, d2psi = arap_invariant_parts(F, mu)
    stretch = stretch_invariants(F)[0] - F.shape[0]
    dpsi[0] += lam * stretch
    d2psi[0, 0] = lam
    return psi + 0.5 * lam * stretch**2, dpsi, d2psi


def neo_hookean_invariant_parts(F, mu, lam):
    d = F.shape[0]
    _, i2, i3 = stretch_invariants(F)
    log_j = np.log(i3)
    psi = 0.5 * mu * (i2 - d) - mu * log_j + 0.5 * lam * log_j**2
    dpsi = np.array([0.0, 0.5 * mu, (lam * log_j - mu) / i3])
    d2psi = np.zeros((3, 3))
    d2psi[2, 2] = (lam * (1.0 - log_j) + mu) / i3**2
    return psi, dpsi, d2psi
