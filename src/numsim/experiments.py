from itertools import cycle

import numpy as np

from . import collisions, fem, fluids, particles
from . import reaction_diffusion as rd
from .scene import Frame


def heat_line(profile: str = "spike", diffusivity: float = 1.0):
    x = np.linspace(-4, 4, 241)
    edges = np.column_stack((np.arange(240), np.arange(1, 241)))
    solution = rd.heat_kernel_1d if profile == "spike" else rd.heat_step_1d
    for t in cycle(np.geomspace(0.04, 4, 240)):
        y = solution(x, t, diffusivity)
        yield Frame((-4, -0.25, 4, 2.25), np.column_stack((x, y)), edges)


def oscillator(method: str = "symplectic", stiffness: float = 8.0, dt: float = 0.04):
    spring = particles.AnchorSprings(np.ones(2), [0], [[0, 0]], stiffness)
    step = {
        "forward": particles.forward_euler_step,
        "backward": particles.backward_euler_step,
        "symplectic": particles.symplectic_euler_step,
    }[method]
    while True:
        x, v = np.array([1.0, 0]), np.array([0.0, np.sqrt(stiffness)])
        path = []
        for _ in range(240):
            path.append(x)
            points = np.vstack(([0, 0], x))
            if len(path) > 1:
                trail = np.asarray(path[-90:])
                trail_lines = np.stack([trail[:-1], trail[1:]], axis=1)
            else:
                trail_lines = None
            yield Frame(
                (-2, -2, 2, 2), points, np.array([[0, 1]]), dots=True, lines=trail_lines
            )
            x, v = step(spring, x, v, dt)
            if np.linalg.norm(x) > 1.95:
                break


def spring_block(kappa: float = 10.0, height: float = 0.55):
    for t in cycle(range(150)):
        h = 1 - (1 - height) * np.sin(np.pi * t / 150) ** 2
        _, points, faces = fem.squash_block(h, kappa, n=5)
        yield Frame((-0.35, -0.1, 1.35, 1.1), points, faces=faces)


def penalty_drop(ks: float = 2000.0, kd: float = 2.0, normal: str = "face"):
    heights = collisions.drop_vertex_on_edge(ks, kd, normal=normal, dt=0.005, steps=320)
    for h in cycle(heights):
        points = np.array([[0.1, h], [1.0, 0.0], [-1.0, 0.0]])
        lines = np.array([[[0.1, h], [0.1, 0.0]]]) if h < 0.1 else None
        yield Frame(
            (-1.1, -0.3, 1.1, 0.6),
            points,
            np.array([[1, 2]]),
            contacts=lines,
            dots=True,
        )


def jet(wall: str = "slip", force: float = 10.0):
    n, dt = 40, 0.02
    dx = 1 / n
    x, y = fluids.cell_centers(n + 2, n + 2, dx)
    blob = np.exp(-((x - 0.25) ** 2 + (y - 0.5) ** 2) / (2 * 0.05**2))
    push = (force * blob, np.zeros_like(blob))
    while True:
        u, v, d = np.zeros((3, *blob.shape))
        for _ in range(300):
            u, v, _ = fluids.box_fluids_step(u, v, dx, dt, force=push, wall=wall)
            d = fluids.step_density(
                d, u, v, dx, dt, source=5 * blob, advect=fluids.advect_semi_lagrangian
            )
            yield Frame(field=np.clip(d[fluids.INTERIOR].T / 1.5, 0, 1))


def pressure(method: str = "jacobi", seed: int = 5):
    n = 64
    rng = np.random.default_rng(seed)
    rhs = np.zeros((n + 2, n + 2))
    mg = fluids.Multigrid(n + 2, n + 2, 1 / n)
    while True:
        p = np.pad(rng.standard_normal((n, n)), 1)
        for _ in range(120 if method == "jacobi" else 12):
            field = p[fluids.INTERIOR]
            for _ in range(1 if method == "jacobi" else 10):
                yield Frame(field=np.clip(0.5 + field.T / 4, 0, 1))
            if method == "jacobi":
                p, _ = fluids.jacobi(rhs, p, 1 / n, 1, omega=0.8)
            else:
                p[fluids.INTERIOR] = mg.cycle(
                    np.zeros(n * n), field.ravel(), kind=method
                ).reshape(n, n)


SCENES = {
    heat_line: {"profile": ["spike", "step"], "diffusivity": (0.5, 2.0, 0.1)},
    oscillator: {
        "method": ["forward", "symplectic", "backward"],
        "stiffness": (2.0, 12.0, 0.5),
        "dt": (0.01, 0.08, 0.005),
    },
    spring_block: {"kappa": (0.0, 100.0, 1.0), "height": (0.5, 0.9, 0.05)},
    penalty_drop: {
        "ks": (1500.0, 8000.0, 100.0),
        "kd": (0.0, 20.0, 0.5),
        "normal": ["face", "offset"],
    },
    jet: {"wall": ["slip", "no-slip", "outflow"], "force": (2.0, 15.0, 0.5)},
    pressure: {"method": ["jacobi", "V", "W"], "seed": (0, 999, 1)},
}
