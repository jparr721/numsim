from dataclasses import dataclass

import numpy as np

DEFAULT_DX = 0.01
DEFAULT_DT = 0.1


@dataclass(frozen=True)
class GrayScott:
    da: float = 2e-4
    db: float = 1e-5
    f: float = 0.05
    k: float = 0.0675

    def reaction(self, a, b):
        ab2 = a * b * b
        r_a = -ab2 + self.f * (1.0 - a)
        r_b = ab2 - (self.f + self.k) * b
        return r_a, r_b

    def rates(self, a, b, lap_a, lap_b):
        r_a, r_b = self.reaction(a, b)
        return self.da * lap_a + r_a, self.db * lap_b + r_b

    def steady_states(self):
        f, s = self.f, self.f + self.k
        states = [(1.0, 0.0)]
        disc = f * f - 4.0 * f * s * s
        if disc >= 0.0:
            for sign in (1.0, -1.0):
                b = (f + sign * np.sqrt(disc)) / (2.0 * s)
                states.append((s / b, b))
        return states


def center_slice(n, width):
    lo = int(round((0.5 - width / 2) * n))
    return slice(lo, n - lo)


def pearson_initial_state(nx, ny, box=0.1, noise=0.01, seed=0):
    a = np.ones((nx, ny))
    b = np.zeros((nx, ny))
    square = (center_slice(nx, box), center_slice(ny, box))
    a[square] = 0.5
    b[square] = 0.25
    rng = np.random.default_rng(seed)
    a *= 1.0 + noise * rng.uniform(-1.0, 1.0, a.shape)
    b *= 1.0 + noise * rng.uniform(-1.0, 1.0, b.shape)
    return a, b


def roll_laplacian(u, dx):
    return (
        np.roll(u, 1, axis=0)
        + np.roll(u, -1, axis=0)
        + np.roll(u, 1, axis=1)
        + np.roll(u, -1, axis=1)
        - 4.0 * u
    ) / dx**2


def explicit_gray_scott_step(model, a, b, dx, dt):
    lap_a = roll_laplacian(a, dx)
    lap_b = roll_laplacian(b, dx)
    da_dt, db_dt = model.rates(a, b, lap_a, lap_b)
    return a + dt * da_dt, b + dt * db_dt


from scipy.special import erfc


def grid_spacing(length, n):
    return length / n


def cell_centers(length, n):
    return (np.arange(n) + 0.5) * grid_spacing(length, n)


def forward_difference(u, dx):
    return (u[2:] - u[1:-1]) / dx


def backward_difference(u, dx):
    return (u[1:-1] - u[:-2]) / dx


def central_difference(u, dx):
    return (u[2:] - u[:-2]) / (2.0 * dx)


def second_difference(u, dx):
    return (u[2:] - 2.0 * u[1:-1] + u[:-2]) / dx**2


def wide_second_difference(u, dx):
    return (u[4:] - 2.0 * u[2:-2] + u[:-4]) / (4.0 * dx**2)


def interior_laplacian(u, dx, dy=None):
    dy = dx if dy is None else dy
    c = u[1:-1, 1:-1]
    uxx = (u[2:, 1:-1] - 2.0 * c + u[:-2, 1:-1]) / dx**2
    uyy = (u[1:-1, 2:] - 2.0 * c + u[1:-1, :-2]) / dy**2
    return uxx + uyy


def interior_gradient(u, dx, dy=None):
    dy = dx if dy is None else dy
    ux = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2.0 * dx)
    uy = (u[1:-1, 2:] - u[1:-1, :-2]) / (2.0 * dy)
    return ux, uy


def heat_kernel_1d(x, t, d):
    spread = 4.0 * d * t
    return np.exp(-(x**2) / spread) / np.sqrt(np.pi * spread)


def heat_step_1d(x, t, d):
    return 0.5 * erfc(-x / np.sqrt(4.0 * d * t))


BOUNDARIES = ("dirichlet", "periodic", "neumann")


def fill_padding(p, boundary, value=0.0):
    if boundary == "dirichlet":
        p[0, :] = p[-1, :] = value
        p[:, 0] = p[:, -1] = value
    elif boundary == "periodic":
        p[0, :] = p[-2, :]
        p[-1, :] = p[1, :]
        p[:, 0] = p[:, -2]
        p[:, -1] = p[:, 1]
    elif boundary == "neumann":
        p[0, :] = p[1, :]
        p[-1, :] = p[-2, :]
        p[:, 0] = p[:, 1]
        p[:, -1] = p[:, -2]
    else:
        raise ValueError(f"unknown boundary {boundary!r}")
    return p


def pad(u, boundary, value=0.0):
    nx, ny = u.shape
    p = np.empty((nx + 2, ny + 2))
    p[1:-1, 1:-1] = u
    return fill_padding(p, boundary, value)


def padded_laplacian(u, dx, boundary="dirichlet", value=0.0):
    return interior_laplacian(pad(u, boundary, value), dx)


def taylor_polynomial(derivatives, dt):
    total, scale = 0.0, 1.0
    for k, value in enumerate(derivatives):
        total = total + scale * value
        scale *= dt / (k + 1)
    return total


def euler_step(rate, u, dt):
    return u + dt * rate(u)


def heat_rate(dx, d, boundary="dirichlet", value=0.0):
    def rate(u):
        return d * padded_laplacian(u, dx, boundary, value)

    return rate


def heat_euler_step(u, dx, d, dt, boundary="dirichlet", value=0.0):
    return euler_step(heat_rate(dx, d, boundary, value), u, dt)


def gray_scott_rate(model, dx, boundary="periodic"):
    def rate(state):
        a, b = state
        lap_a = padded_laplacian(a, dx, boundary, 1.0)
        lap_b = padded_laplacian(b, dx, boundary, 0.0)
        return np.stack(model.rates(a, b, lap_a, lap_b))

    return rate


def gray_scott_euler_step(model, a, b, dx, dt, boundary="periodic"):
    rate = gray_scott_rate(model, dx, boundary)
    a_new, b_new = euler_step(rate, np.stack((a, b)), dt)
    return a_new, b_new


def euler_diffusion_limit(dx, d, dims=2):
    return dx * dx / (2.0 * dims * d)


def midpoint_step(rate, u, dt):
    half = u + 0.5 * dt * rate(u)
    return u + dt * rate(half)


def leapfrog_step(rate, u_old, u, dt):
    return u, u_old + 2.0 * dt * rate(u)


def rk4_step(rate, u, dt):
    k1 = rate(u)
    k2 = rate(u + 0.5 * dt * k1)
    k3 = rate(u + 0.5 * dt * k2)
    k4 = rate(u + dt * k3)
    return u + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def amplification_factor(step, z):
    return step(lambda y: z * y, 1.0 + 0.0j, 1.0)


def real_stability_limit(step, largest=1e3, tol=1e-12):
    def stable(x):
        return abs(amplification_factor(step, -x)) <= 1.0

    high = 1.0
    while stable(high):
        high *= 2.0
        if high > largest:
            return np.inf
    low = 0.0
    while high - low > tol * high:
        middle = 0.5 * (low + high)
        if stable(middle):
            low = middle
        else:
            high = middle
    return low


def linear_backward_euler_step(matrix, u, dt):
    system = np.eye(len(u)) - dt * matrix
    return np.linalg.solve(system, u)


import scipy.sparse as sp
import scipy.sparse.linalg as spla


def flat_index(i, j, nx):
    return j * nx + i


def vec(u):
    return u.ravel(order="F")


def unvec(v, nx, ny):
    return v.reshape((nx, ny), order="F")


def neighbor_index(i, n, boundary):
    if boundary == "dirichlet":
        return np.where((i >= 0) & (i < n), i, -1)
    if boundary == "periodic":
        return i % n
    if boundary == "neumann":
        return np.clip(i, 0, n - 1)
    raise ValueError(f"unknown boundary {boundary!r}")


def laplacian_matrix(nx, ny, dx, boundary="dirichlet"):
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    k = flat_index(i, j, nx).ravel()
    rows, cols = [k], [k]
    vals = [np.full(k.size, -4.0)]
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ni = neighbor_index(i + di, nx, boundary).ravel()
        nj = neighbor_index(j + dj, ny, boundary).ravel()
        real = (ni >= 0) & (nj >= 0)
        rows.append(k[real])
        cols.append(flat_index(ni[real], nj[real], nx))
        vals.append(np.ones(real.sum()))
    n = nx * ny
    triplets = (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols)))
    matrix = sp.coo_matrix(triplets, shape=(n, n)).tocsr()
    return matrix / dx**2


def dirichlet_term(nx, ny, dx, value):
    lap = laplacian_matrix(nx, ny, dx, "dirichlet")
    return -value * (lap @ np.ones(nx * ny))


def backward_euler_matrix(lap, d, dt):
    eye = sp.identity(lap.shape[0], format="csr")
    return (eye - (dt * d) * lap).tocsc()


def implicit_diffusion(
    nx, ny, dx, d, dt, boundary="dirichlet", value=0.0, method="lu", tol=1e-10
):
    lap = laplacian_matrix(nx, ny, dx, boundary)
    system = backward_euler_matrix(lap, d, dt)
    source = np.zeros(nx * ny)
    if boundary == "dirichlet":
        source = dt * d * dirichlet_term(nx, ny, dx, value)
    if method == "lu":
        solve_vec = spla.splu(system).solve
    elif method == "cg":

        def solve_vec(rhs):
            x, info = spla.cg(system, rhs, x0=rhs, rtol=tol)
            if info != 0:
                raise RuntimeError("CG did not converge")
            return x
    else:
        raise ValueError(f"unknown method {method!r}")

    def solve(u):
        return unvec(solve_vec(vec(u) + source), nx, ny)

    return solve


def heat_backward_euler_step(u, dx, d, dt, boundary="dirichlet", value=0.0):
    nx, ny = u.shape
    solve = implicit_diffusion(nx, ny, dx, d, dt, boundary, value)
    return solve(u)


def gray_scott_imex_stepper(model, nx, ny, dx, dt, boundary="periodic", method="lu"):
    diffuse_a = implicit_diffusion(nx, ny, dx, model.da, dt, boundary, 1.0, method)
    diffuse_b = implicit_diffusion(nx, ny, dx, model.db, dt, boundary, 0.0, method)

    def step(a, b):
        r_a, r_b = model.reaction(a, b)
        return diffuse_a(a + dt * r_a), diffuse_b(b + dt * r_b)

    return step
