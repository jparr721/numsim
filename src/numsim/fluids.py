import numpy as np

INTERIOR = np.s_[1:-1, 1:-1]


def cell_centers(nx, ny, dx):
    x = (np.arange(nx) - 0.5) * dx
    y = (np.arange(ny) - 0.5) * dx
    return np.meshgrid(x, y, indexing="ij")


def ddx(q, dx):
    out = np.zeros(q.shape)
    out[INTERIOR] = (q[2:, 1:-1] - q[:-2, 1:-1]) / (2.0 * dx)
    return out


def ddy(q, dx):
    out = np.zeros(q.shape)
    out[INTERIOR] = (q[1:-1, 2:] - q[1:-1, :-2]) / (2.0 * dx)
    return out


def gradient(p, dx):
    return ddx(p, dx), ddy(p, dx)


def divergence(u, v, dx):
    return ddx(u, dx) + ddy(v, dx)


def velocity_gradient(u, v, dx):
    row_u = np.stack([ddx(u, dx), ddy(u, dx)], axis=-1)
    row_v = np.stack([ddx(v, dx), ddy(v, dx)], axis=-1)
    return np.stack([row_u, row_v], axis=-2)


def laplacian(q, dx):
    out = np.zeros(q.shape)
    out[INTERIOR] = (
        q[2:, 1:-1] + q[:-2, 1:-1] + q[1:-1, 2:] + q[1:-1, :-2] - 4.0 * q[INTERIOR]
    ) / dx**2
    return out


def vector_laplacian(u, v, dx):
    return laplacian(u, dx), laplacian(v, dx)


def advection_term(u, v, q, dx):
    return u * ddx(q, dx) + v * ddy(q, dx)


def self_advection(u, v, dx):
    adv_u = advection_term(u, v, u, dx)
    adv_v = advection_term(u, v, v, dx)
    return adv_u, adv_v


def navier_stokes_rhs(u, v, p, dx, rho=1.0, nu=0.0, force=None):
    adv_u, adv_v = self_advection(u, v, dx)
    px, py = gradient(p, dx)
    lap_u, lap_v = vector_laplacian(u, v, dx)
    du = -adv_u - px / rho + nu * lap_u
    dv = -adv_v - py / rho + nu * lap_v
    if force is not None:
        du[INTERIOR] += force[0][INTERIOR]
        dv[INTERIOR] += force[1][INTERIOR]
    return du, dv


import warnings

from scipy import sparse
from scipy.sparse import linalg as spla

PAD_MODES = {"dirichlet": "constant", "neumann": "edge", "periodic": "wrap"}


def fill_ghost_ring(q, boundary):
    return np.pad(q[INTERIOR], 1, mode=PAD_MODES[boundary])


def second_difference_1d(m, boundary):
    D = sparse.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(m, m), format="lil")
    if boundary == "neumann":
        D[0, 0] += 1.0
        D[m - 1, m - 1] += 1.0
    elif boundary == "periodic":
        D[0, m - 1] += 1.0
        D[m - 1, 0] += 1.0
    return D.tocsr()


def poisson_matrix(nx, ny, dx, boundary="dirichlet"):
    mx, my = nx - 2, ny - 2
    Dx = second_difference_1d(mx, boundary)
    Dy = second_difference_1d(my, boundary)
    lap = sparse.kron(Dx, sparse.identity(my)) + sparse.kron(sparse.identity(mx), Dy)
    return (-lap / dx**2).tocsr()


def poisson_apply(p, dx, boundary="dirichlet"):
    return -laplacian(fill_ghost_ring(p, boundary), dx)


def conjugate_gradient(apply_a, b, x0, tol=1e-10, max_iter=None):
    if max_iter is None:
        max_iter = b.size
    x = x0.copy()
    r = b - apply_a(x)
    d = r.copy()
    delta = np.vdot(r, r)
    stop = tol**2 * np.vdot(b, b)
    history = [np.sqrt(delta)]
    for _ in range(max_iter):
        if delta <= stop:
            break
        q = apply_a(d)
        alpha = delta / np.vdot(d, q)
        x += alpha * d
        r -= alpha * q
        delta_old, delta = delta, np.vdot(r, r)
        d = r + (delta / delta_old) * d
        history.append(np.sqrt(delta))
    if delta > stop:
        rel = np.sqrt(delta / np.vdot(b, b))
        warnings.warn(f"CG hit max_iter, |r|/|b| = {rel:.1e}")
    return x, history


def gauss_seidel(b, p0, dx, sweeps, boundary="dirichlet"):
    p = p0.copy()
    nx, ny = p.shape
    h2 = dx * dx

    def residual():
        r = b - poisson_apply(p, dx, boundary)
        return np.linalg.norm(r[INTERIOR])

    history = [residual()]
    for _ in range(sweeps):
        p[:] = fill_ghost_ring(p, boundary)
        for j in range(1, ny - 1):
            for i in range(1, nx - 1):
                p[i, j] = (
                    h2 * b[i, j] + p[i - 1, j] + p[i + 1, j] + p[i, j - 1] + p[i, j + 1]
                ) / 4.0
        history.append(residual())
    return fill_ghost_ring(p, boundary), history


def solve_pressure(
    b, dx, boundary="dirichlet", method="direct", tol=1e-10, max_iter=None
):
    rhs = np.zeros(b.shape)
    rhs[INTERIOR] = b[INTERIOR]
    singular = boundary != "dirichlet"
    if singular:
        rhs[INTERIOR] -= rhs[INTERIOR].mean()
    p = np.zeros(b.shape)
    if method == "direct":
        A = poisson_matrix(*b.shape, dx, boundary).tocsc()
        flat = rhs[INTERIOR].ravel()
        x = np.zeros(flat.shape)
        k = 1 if singular else 0
        x[k:] = spla.spsolve(A[k:, k:], flat[k:])
        p[INTERIOR] = x.reshape(p[INTERIOR].shape)
    else:

        def apply_a(q):
            return poisson_apply(q, dx, boundary)

        p, _ = conjugate_gradient(apply_a, rhs, p, tol, max_iter)
    return fill_ghost_ring(p, boundary)


def intermediate_velocity(u, v, dx, dt, nu=0.0, force=None):
    zero = np.zeros(u.shape)
    du, dv = navier_stokes_rhs(u, v, zero, dx, nu=nu, force=force)
    return u + dt * du, v + dt * dv


def project(
    u,
    v,
    dx,
    dt,
    rho=1.0,
    boundary="dirichlet",
    method="direct",
    tol=1e-10,
    max_iter=None,
):
    b = -(rho / dt) * divergence(u, v, dx)
    p = solve_pressure(b, dx, boundary, method, tol, max_iter)
    px, py = gradient(p, dx)
    return u - (dt / rho) * px, v - (dt / rho) * py, p


def chorin_step(
    u, v, dx, dt, rho=1.0, nu=0.0, force=None, boundary="dirichlet", method="direct"
):
    us, vs = intermediate_velocity(u, v, dx, dt, nu, force)
    return project(us, vs, dx, dt, rho, boundary, method)


def upwind_advection_term(u, v, q, dx):
    c = q[INTERIOR]
    ui, vi = u[INTERIOR], v[INTERIOR]
    back_x = (c - q[:-2, 1:-1]) / dx
    fwd_x = (q[2:, 1:-1] - c) / dx
    back_y = (c - q[1:-1, :-2]) / dx
    fwd_y = (q[1:-1, 2:] - c) / dx
    out = np.zeros(q.shape)
    out[INTERIOR] = (
        np.maximum(ui, 0) * back_x
        + np.minimum(ui, 0) * fwd_x
        + np.maximum(vi, 0) * back_y
        + np.minimum(vi, 0) * fwd_y
    )
    return out


def advect_central(q, u, v, dx, dt):
    return q - dt * advection_term(u, v, q, dx)


def advect_upwind(q, u, v, dx, dt):
    return q - dt * upwind_advection_term(u, v, q, dx)


def cfl_time_step(u, v, dx, nu=0.0, courant=1.0):
    speed = np.max(np.abs(u[INTERIOR]) + np.abs(v[INTERIOR]))
    rate = speed / dx + 4.0 * nu / dx**2
    return courant / rate if rate > 0.0 else np.inf


def step_density(
    d, u, v, dx, dt, source=None, kappa=0.0, boundary="neumann", advect=advect_upwind
):
    if source is not None:
        d = d + dt * source
    d = fill_ghost_ring(d, boundary)
    if kappa > 0.0:
        d = d + dt * kappa * laplacian(d, dx)
        d = fill_ghost_ring(d, boundary)
    d = advect(d, u, v, dx, dt)
    return fill_ghost_ring(d, boundary)


def periodic_index(a, m):
    return 1 + np.mod(a - 1, m)


def sample_grid(q, a, b, wrap=False, sample="linear"):
    nx, ny = q.shape
    if wrap:
        a = periodic_index(a, nx - 2)
        b = periodic_index(b, ny - 2)
    else:
        a = np.clip(a, 0.5, nx - 1.5)
        b = np.clip(b, 0.5, ny - 1.5)
    if sample == "nearest":
        a, b = np.floor(a + 0.5), np.floor(b + 0.5)
        if not wrap:
            a, b = np.clip(a, 1, nx - 2), np.clip(b, 1, ny - 2)
    i0, j0 = np.floor(a).astype(int), np.floor(b).astype(int)
    s, t = a - i0, b - j0
    i1 = np.minimum(i0 + 1, nx - 1)
    j1 = np.minimum(j0 + 1, ny - 1)
    if wrap:
        i0, i1 = periodic_index(np.stack([i0, i1]), nx - 2)
        j0, j1 = periodic_index(np.stack([j0, j1]), ny - 2)
    return (1 - s) * ((1 - t) * q[i0, j0] + t * q[i0, j1]) + s * (
        (1 - t) * q[i1, j0] + t * q[i1, j1]
    )


def foot_points(u, v, dx, dt, wrap=False, trace="euler"):
    i, j = np.indices(u.shape)
    i, j = i[INTERIOR], j[INTERIOR]
    k = dt / dx
    ui, vi = u[INTERIOR], v[INTERIOR]
    if trace == "rk2":
        am, bm = i - 0.5 * k * ui, j - 0.5 * k * vi
        ui = sample_grid(u, am, bm, wrap)
        vi = sample_grid(v, am, bm, wrap)
    return i - k * ui, j - k * vi


def advect_semi_lagrangian(q, u, v, dx, dt, wrap=False, trace="euler", sample="linear"):
    a, b = foot_points(u, v, dx, dt, wrap, trace)
    out = np.array(q, dtype=float)
    out[INTERIOR] = sample_grid(q, a, b, wrap, sample)
    return out


def self_advect_semi_lagrangian(u, v, dx, dt, wrap=False, trace="euler"):
    a, b = foot_points(u, v, dx, dt, wrap, trace)
    u_new = np.array(u, dtype=float)
    v_new = np.array(v, dtype=float)
    u_new[INTERIOR] = sample_grid(u, a, b, wrap)
    v_new[INTERIOR] = sample_grid(v, a, b, wrap)
    return u_new, v_new


def stable_fluids_step(
    u,
    v,
    dx,
    dt,
    rho=1.0,
    force=None,
    boundary="periodic",
    method="direct",
    trace="euler",
):
    wrap = boundary == "periodic"
    if force is not None:
        u, v = u + dt * force[0], v + dt * force[1]
    u = fill_ghost_ring(u, boundary)
    v = fill_ghost_ring(v, boundary)
    u, v, _ = project(u, v, dx, dt, rho, boundary, method)
    u = fill_ghost_ring(u, boundary)
    v = fill_ghost_ring(v, boundary)
    u, v = self_advect_semi_lagrangian(u, v, dx, dt, wrap, trace)
    u = fill_ghost_ring(u, boundary)
    v = fill_ghost_ring(v, boundary)
    return project(u, v, dx, dt, rho, boundary, method)


def fill_ghost_ring_two_cell(q):
    return np.pad(q[INTERIOR], 1, mode="reflect")


def mirror_ghost_ring(q, sign_x=1.0, sign_y=1.0):
    out = np.array(q, dtype=float)
    out[0, 1:-1] = sign_x * q[1, 1:-1]
    out[-1, 1:-1] = sign_x * q[-2, 1:-1]
    out[1:-1, 0] = sign_y * q[1:-1, 1]
    out[1:-1, -1] = sign_y * q[1:-1, -2]
    for i, j, di, dj in (
        (0, 0, 1, 1),
        (0, -1, 1, -2),
        (-1, 0, -2, 1),
        (-1, -1, -2, -2),
    ):
        out[i, j] = 0.5 * (out[di, j] + out[i, dj])
    return out


WALL_SIGNS = {"slip": (-1.0, 1.0), "no-slip": (-1.0, -1.0), "outflow": (1.0, 1.0)}
WALL_PRESSURE = {"slip": "neumann", "no-slip": "neumann", "outflow": "dirichlet"}


def fill_velocity_ghosts(u, v, wall="slip"):
    normal, tangent = WALL_SIGNS[wall]
    return (
        mirror_ghost_ring(u, normal, tangent),
        mirror_ghost_ring(v, tangent, normal),
    )


def wall_velocity(u, v):
    return np.concatenate(
        [
            0.5 * (u[-1, 1:-1] + u[-2, 1:-1]),
            -0.5 * (u[0, 1:-1] + u[1, 1:-1]),
            0.5 * (v[1:-1, -1] + v[1:-1, -2]),
            -0.5 * (v[1:-1, 0] + v[1:-1, 1]),
        ]
    )


def clip_foot_points(a, b, shape):
    i, j = np.indices(shape)
    i, j = i[INTERIOR], j[INTERIOR]
    s = np.ones(np.shape(a))
    for c, f, hi in ((i, a, shape[0] - 1.5), (j, b, shape[1] - 1.5)):
        with np.errstate(divide="ignore", invalid="ignore"):
            low = (c - 0.5) / (c - f)
            high = (hi - c) / (f - c)
        s = np.where(f < 0.5, np.minimum(s, low), s)
        s = np.where(f > hi, np.minimum(s, high), s)
    return i + s * (a - i), j + s * (b - j)


def advect_clipped(q, u, v, dx, dt, trace="euler"):
    a, b = foot_points(u, v, dx, dt, False, trace)
    a, b = clip_foot_points(a, b, q.shape)
    out = np.array(q, dtype=float)
    out[INTERIOR] = sample_grid(q, a, b)
    return out


def box_fluids_step(
    u, v, dx, dt, rho=1.0, force=None, wall="slip", method="direct", trace="euler"
):
    boundary = WALL_PRESSURE[wall]
    if force is not None:
        u, v = u + dt * force[0], v + dt * force[1]
    u, v = fill_velocity_ghosts(u, v, wall)
    u, v, _ = project(u, v, dx, dt, rho, boundary, method)
    u, v = fill_velocity_ghosts(u, v, wall)
    u, v = self_advect_semi_lagrangian(u, v, dx, dt, False, trace)
    u, v = fill_velocity_ghosts(u, v, wall)
    u, v, p = project(u, v, dx, dt, rho, boundary, method)
    u, v = fill_velocity_ghosts(u, v, wall)
    return u, v, p


def vorticity(u, v, dx):
    return ddx(v, dx) - ddy(u, dx)


def confinement_normals(omega, dx, floor=1e-6):
    mag = fill_ghost_ring(np.abs(omega), "neumann")
    eta_x, eta_y = gradient(mag, dx)
    size = np.hypot(eta_x, eta_y) + floor * mag.max() / dx
    n_x = np.divide(eta_x, size, out=np.zeros(mag.shape), where=size > 0)
    n_y = np.divide(eta_y, size, out=np.zeros(mag.shape), where=size > 0)
    return n_x, n_y


def vorticity_confinement(u, v, dx, eps, floor=1e-6):
    omega = vorticity(u, v, dx)
    n_x, n_y = confinement_normals(omega, dx, floor)
    scale = eps * dx * omega
    return scale * n_y, -scale * n_x


def buoyancy_force(d, alpha=0.0, beta=0.0, temperature=None, ambient=0.0):
    heat = d if temperature is None else temperature - ambient
    return np.zeros(np.shape(d)), -alpha * d + beta * heat


def smoke_step(
    u,
    v,
    d,
    dx,
    dt,
    eps=0.0,
    alpha=0.0,
    beta=0.0,
    source=None,
    wall="slip",
    method="direct",
):
    u, v = fill_velocity_ghosts(u, v, wall)
    conf_x, conf_y = vorticity_confinement(u, v, dx, eps)
    buoy_x, buoy_y = buoyancy_force(d, alpha, beta)
    force = (conf_x + buoy_x, conf_y + buoy_y)
    u, v, _ = box_fluids_step(u, v, dx, dt, force=force, wall=wall, method=method)
    d = step_density(d, u, v, dx, dt, source, advect=advect_semi_lagrangian)
    return u, v, d


WAVELET_DOWN = np.array(
    [
        0.000334,
        -0.001528,
        0.000410,
        0.003545,
        -0.000938,
        -0.008233,
        0.002172,
        0.019120,
        -0.005040,
        -0.044412,
        0.011655,
        0.103311,
        -0.025936,
        -0.243780,
        0.033979,
        0.655340,
        0.655340,
        0.033979,
        -0.243780,
        -0.025936,
        0.103311,
        0.011655,
        -0.044412,
        -0.005040,
        0.019120,
        0.002172,
        -0.008233,
        -0.000938,
        0.003546,
        0.000410,
        -0.001528,
        0.000334,
    ]
)


def wavelet_downsample(f, axis, periodic=False):
    f = np.moveaxis(np.asarray(f, dtype=float), axis, 0)
    n = f.shape[0]
    k = 2 * np.arange((n + 1) // 2)[:, None] + np.arange(32) - 16
    k = np.mod(k, n) if periodic else np.clip(k, 0, n - 1)
    out = np.tensordot(f[k], WAVELET_DOWN, axes=([1], [0]))
    return np.moveaxis(out, 0, axis)


def wavelet_upsample(g, axis, n, periodic=False):
    g = np.moveaxis(np.asarray(g, dtype=float), axis, 0)
    m = g.shape[0]
    k = np.arange(n)
    left, right = k // 2, k // 2 + 1
    if periodic:
        right = np.mod(right, m)
    else:
        right = np.minimum(right, m - 1)
    w = np.where(k % 2 == 0, 0.75, 0.25)
    w = w.reshape((n,) + (1,) * (g.ndim - 1))
    out = w * g[left] + (1.0 - w) * g[right]
    return np.moveaxis(out, 0, axis)


def wavelet_noise_tile(n=64, seed=0):
    r = np.random.default_rng(seed).standard_normal((n, n))
    smooth = r
    for axis in (0, 1):
        down = wavelet_downsample(smooth, axis, periodic=True)
        smooth = wavelet_upsample(down, axis, n, periodic=True)
    tile = r - smooth
    shift = n // 2 + 1 if (n // 2) % 2 == 0 else n // 2
    return tile + np.roll(tile, (shift, shift), axis=(0, 1))


def bspline_weights(p):
    m = np.ceil(p - 0.5).astype(int)
    t = m - (p - 0.5)
    w = np.stack([t**2 / 2, 0.5 + t * (1 - t), (1 - t) ** 2 / 2])
    dw = np.stack([-t, 2 * t - 1, 1 - t])
    return m, w, dw


def noise_derivatives(tile, px, py):
    n = tile.shape[0]
    mx, wx, dwx = bspline_weights(np.asarray(px, dtype=float))
    my, wy, dwy = bspline_weights(np.asarray(py, dtype=float))
    value, d_x, d_y = np.zeros((3,) + mx.shape)
    for i in range(3):
        for j in range(3):
            tap = tile[(mx + i - 1) % n, (my + j - 1) % n]
            value += wx[i] * wy[j] * tap
            d_x += dwx[i] * wy[j] * tap
            d_y += wx[i] * dwy[j] * tap
    return value, d_x, d_y


def curl_noise(tile, px, py, jac=None):
    _, g_x, g_y = noise_derivatives(tile, px, py)
    if jac is not None:
        g_x, g_y = (
            jac[..., 0, 0] * g_x + jac[..., 1, 0] * g_y,
            jac[..., 0, 1] * g_x + jac[..., 1, 1] * g_y,
        )
    return g_y, -g_x


def kinetic_energy(u, v):
    return 0.5 * (u**2 + v**2)


def energy_high_band(e):
    inner = e[INTERIOR]
    mx, my = inner.shape
    coarse = wavelet_downsample(wavelet_downsample(inner, 0), 1)
    smooth = wavelet_upsample(coarse, 1, my)
    smooth = wavelet_upsample(smooth, 0, mx)
    out = np.zeros(e.shape)
    out[INTERIOR] = inner - smooth
    return out


def extrapolate_ghost_ring(q):
    q = np.array(q, dtype=float)
    q[0, :] = 2 * q[1, :] - q[2, :]
    q[-1, :] = 2 * q[-2, :] - q[-3, :]
    q[:, 0] = 2 * q[:, 1] - q[:, 2]
    q[:, -1] = 2 * q[:, -2] - q[:, -3]
    return q


def advect_texture_coordinates(s, t, u, v, dx, dt):
    s = advect_semi_lagrangian(extrapolate_ghost_ring(s), u, v, dx, dt)
    t = advect_semi_lagrangian(extrapolate_ghost_ring(t), u, v, dx, dt)
    return extrapolate_ghost_ring(s), extrapolate_ghost_ring(t)


def texture_stretch(jac, measure="singular"):
    a, b = jac[..., 0, 0], jac[..., 0, 1]
    c, d = jac[..., 1, 0], jac[..., 1, 1]
    det = a * d - b * c
    if measure == "eigenvalues":
        half = 0.5 * (a + d)
        root = np.sqrt(half.astype(complex) ** 2 - det)
        one, two = np.abs(half + root), np.abs(half - root)
        return np.maximum(one, two), np.minimum(one, two)
    f = 0.5 * (a**2 + b**2 + c**2 + d**2)
    root = np.sqrt(np.maximum(f**2 - det**2, 0.0))
    return np.sqrt(f + root), np.sqrt(np.maximum(f - root, 0.0))


def regenerate_texture_coordinates(s, t, dx, big, small, limit=2.0):
    rest_s, rest_t = cell_centers(*s.shape, dx)
    reset = np.zeros(s.shape, dtype=bool)
    reset[INTERIOR] = ((big >= limit) | (small <= 1.0 / limit))[INTERIOR]
    s = np.where(reset, rest_s, s)
    return s, np.where(reset, rest_t, t), reset


def coarse_to_fine(q, amplify):
    nx, ny = q.shape
    fine = np.zeros((amplify * (nx - 2) + 2, amplify * (ny - 2) + 2))
    i, j = np.indices(fine.shape)
    a = (i[INTERIOR] - 0.5) / amplify + 0.5
    b = (j[INTERIOR] - 0.5) / amplify + 0.5
    fine[INTERIOR] = sample_grid(q, a, b)
    return fine


def turbulence_velocity(
    u, v, s, t, band, dx, tile, amplify=2, strength=1.0, falloff=2.0 ** (-5.0 / 6.0)
):
    big_u = coarse_to_fine(u, amplify)
    big_v = coarse_to_fine(v, amplify)
    jac = velocity_gradient(s, t, dx)
    parts = [extrapolate_ghost_ring(jac[..., a, b]) for a in (0, 1) for b in (0, 1)]
    jac = np.stack([coarse_to_fine(q, amplify) for q in parts], axis=-1)
    jac = jac.reshape(jac.shape[:2] + (2, 2))
    s, t = coarse_to_fine(s, amplify), coarse_to_fine(t, amplify)
    energy = coarse_to_fine(np.abs(band), amplify)
    size = strength * np.sqrt(2.0 * energy)
    for k in range(int(round(np.log2(amplify)))):
        size = falloff * size
        scale = 2**k / dx
        w_x, w_y = curl_noise(tile, scale * s, scale * t, jac)
        big_u[INTERIOR] += (size * w_x)[INTERIOR]
        big_v[INTERIOR] += (size * w_y)[INTERIOR]
    return big_u, big_v


def wavelet_turbulence_step(
    u,
    v,
    s,
    t,
    d_big,
    dx,
    dt,
    tile,
    amplify=2,
    strength=1.0,
    measure="singular",
    source=None,
):
    s, t = advect_texture_coordinates(s, t, u, v, dx, dt)
    jac = velocity_gradient(s, t, dx)
    big, small = texture_stretch(jac, measure)
    s, t, _ = regenerate_texture_coordinates(s, t, dx, big, small)
    s, t = extrapolate_ghost_ring(s), extrapolate_ghost_ring(t)
    band = energy_high_band(kinetic_energy(u, v))
    big_u, big_v = turbulence_velocity(u, v, s, t, band, dx, tile, amplify, strength)
    d_big = step_density(
        d_big, big_u, big_v, dx / amplify, dt, source, advect=advect_semi_lagrangian
    )
    return s, t, d_big, big_u, big_v


def jacobi(b, p0, dx, sweeps, boundary="dirichlet", omega=1.0):
    p = p0.copy()
    step = omega * dx * dx / 4.0

    def residual():
        return (b - poisson_apply(p, dx, boundary))[INTERIOR]

    history = [np.linalg.norm(residual())]
    for _ in range(sweeps):
        p[INTERIOR] += step * residual()
        history.append(np.linalg.norm(residual()))
    return fill_ghost_ring(p, boundary), history


def prolongation_1d(m, boundary="dirichlet", kind="linear"):
    P = sparse.lil_matrix((2 * m, m))
    for c in range(m):
        if kind == "constant":
            P[2 * c, c] = P[2 * c + 1, c] = 1.0
            continue
        for f, nb in ((2 * c, c - 1), (2 * c + 1, c + 1)):
            P[f, c] += 0.75
            if 0 <= nb < m:
                P[f, nb] += 0.25
            elif boundary == "neumann":
                P[f, c] += 0.25
            elif boundary == "periodic":
                P[f, nb % m] += 0.25
    return P.tocsr()


def prolongation_matrix(mx, my, boundary="dirichlet", kind="linear"):
    Px = prolongation_1d(mx, boundary, kind)
    Py = prolongation_1d(my, boundary, kind)
    return sparse.kron(Px, Py).tocsr()


class Multigrid:
    def __init__(
        self, nx, ny, dx, boundary="dirichlet", prolong="linear", omega=0.8, sweeps=1
    ):
        self.A = [poisson_matrix(nx, ny, dx, boundary)]
        self.P = []
        mx, my = nx - 2, ny - 2
        while mx % 2 == 0 and my % 2 == 0:
            mx, my = mx // 2, my // 2
            P = prolongation_matrix(mx, my, boundary, prolong)
            self.P.append(P)
            self.A.append((P.T @ self.A[-1] @ P / 4.0).tocsr())
        self.coarse = np.linalg.pinv(self.A[-1].toarray())
        self.omega, self.sweeps = omega, sweeps
        self.singular = boundary != "dirichlet"

    def smooth(self, level, x, b):
        A = self.A[level]
        w = self.omega / A.diagonal()
        for _ in range(self.sweeps):
            x = x + w * (b - A @ x)
        return x

    def cycle(self, b, x, level=0, kind="V"):
        if level == len(self.P):
            return self.coarse @ b
        x = self.smooth(level, x, b)
        rc = self.P[level].T @ (b - self.A[level] @ x) / 4.0
        ec = np.zeros(rc.shape)
        last = level + 1 == len(self.P)
        for _ in range(2 if kind == "W" and not last else 1):
            ec = self.cycle(rc, ec, level + 1, kind)
        x = x + self.P[level] @ ec
        return self.smooth(level, x, b)

    def solve(self, b, x0, tol=1e-10, max_cycles=100, kind="V"):
        x = x0.copy()
        stop = tol * np.linalg.norm(b)
        history = [np.linalg.norm(b - self.A[0] @ x)]
        while history[-1] > stop and len(history) <= max_cycles:
            x = self.cycle(b, x, 0, kind)
            history.append(np.linalg.norm(b - self.A[0] @ x))
        return x, history

    def precondition(self, r):
        z = self.cycle(r, np.zeros(r.shape))
        return z - z.mean() if self.singular else z


def preconditioned_conjugate_gradient(
    apply_a, b, x0, precondition, tol=1e-10, max_iter=1000
):
    x = x0.copy()
    r = b - apply_a(x)
    z = precondition(r)
    d = z.copy()
    delta = np.vdot(r, z)
    stop = tol * np.linalg.norm(b)
    history = [np.linalg.norm(r)]
    for _ in range(max_iter):
        if history[-1] <= stop:
            break
        q = apply_a(d)
        alpha = delta / np.vdot(d, q)
        x += alpha * d
        r -= alpha * q
        z = precondition(r)
        delta_old, delta = delta, np.vdot(r, z)
        d = z + (delta / delta_old) * d
        history.append(np.linalg.norm(r))
    return x, history


def multigrid_pressure_solve(
    b, dx, boundary="dirichlet", method="mgpcg", tol=1e-10, max_iter=100
):
    mg = Multigrid(*b.shape, dx, boundary)
    rhs = b[INTERIOR].ravel()
    if mg.singular:
        rhs = rhs - rhs.mean()
    x0 = np.zeros(rhs.shape)
    if method == "mgpcg":
        x, history = preconditioned_conjugate_gradient(
            mg.A[0].dot, rhs, x0, mg.precondition, tol, max_iter
        )
    else:
        x, history = mg.solve(rhs, x0, tol, max_iter, method)
    p = np.zeros(b.shape)
    p[INTERIOR] = x.reshape(p[INTERIOR].shape)
    return fill_ghost_ring(p, boundary), history


def iterated_orthogonal_projection(
    u,
    v,
    dx,
    solid,
    iterations,
    solid_velocity=(0.0, 0.0),
    boundary="periodic",
    method="direct",
):
    us, vs = solid_velocity
    history = []
    for _ in range(iterations):
        u = fill_ghost_ring(np.where(solid, us, u), boundary)
        v = fill_ghost_ring(np.where(solid, vs, v), boundary)
        u, v, _ = project(u, v, dx, 1.0, boundary=boundary, method=method)
        history.append(np.hypot(u - us, v - vs)[solid].max())
    return (fill_ghost_ring(u, boundary), fill_ghost_ring(v, boundary), history)
