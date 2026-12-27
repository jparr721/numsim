import numpy as np

from . import fluids
from . import reaction_diffusion as rd
from .scene import Frame


def heat(boundary: str = "periodic", diffusivity: float = 1.0, method: str = "forward"):
    x, y = np.indices((64, 64))
    if method == "backward":
        solve = rd.implicit_diffusion(64, 64, 1.0, diffusivity, 0.4, boundary)
    start = np.exp(-((x - 54) ** 2 + (y - 48) ** 2) / (2 * 4.0**2))
    while True:
        temperature = start
        for _ in range(300):
            yield Frame(bounds=(0, 0, 64, 64), field=temperature.T.copy())
            if method == "backward":
                temperature = solve(temperature)
                continue
            for _ in range(2):
                temperature = rd.heat_euler_step(
                    temperature, 1.0, diffusivity, 0.2, boundary
                )


def gray_scott(feed: float = 0.05, kill: float = 0.0675, method: str = "explicit"):
    model = rd.GrayScott(f=feed, k=kill)
    n = 96
    if method == "imex":
        step = rd.gray_scott_imex_stepper(model, n, n, rd.DEFAULT_DX, 1.0)
    length = n * rd.DEFAULT_DX
    while True:
        a, b = rd.pearson_initial_state(n, n, box=20 / n)
        for _ in range(750):
            yield Frame(
                bounds=(0, 0, length, length), field=np.clip(b.T / 1.6, 0, 1, order="C")
            )
            if method == "imex":
                for _ in range(4):
                    a, b = step(a, b)
                continue
            for _ in range(40):
                a, b = rd.explicit_gray_scott_step(
                    model, a, b, rd.DEFAULT_DX, rd.DEFAULT_DT
                )


def advection(trace: str = "rk2", period: float = 3.0):
    n = 96
    dx = 1.0 / n
    x, y = fluids.cell_centers(n + 2, n + 2, dx)
    u, v = -2 * np.pi * (y - 0.5), 2 * np.pi * (x - 0.5)
    ticks = round(60 * period)
    feet = fluids.foot_points(u, v, dx, 1.0 / ticks, trace=trace)
    start = np.exp(-((x - 0.5) ** 2 + (y - 0.78) ** 2) / (2 * 0.06**2))
    while True:
        dye = start.copy()
        for _ in range(3 * ticks):
            yield Frame(field=dye[fluids.INTERIOR].T.copy())
            dye[fluids.INTERIOR] = fluids.sample_grid(dye, *feet)


def _plume(n, buoyancy, confinement, strength=None):
    dx, dt = 1.0 / n, 0.02
    x, y = fluids.cell_centers(n + 2, n + 2, dx)
    source = 10.0 * ((np.abs(x - 0.5) < 0.06) & (y > 0.05) & (y < 0.12))
    u, v = np.zeros_like(x), np.zeros_like(y)
    density = dt * source
    if strength is not None:
        tile = fluids.wavelet_noise_tile()
        fine_source = fluids.coarse_to_fine(source, 2)
        fine = dt * fine_source
    while True:
        visible = density if strength is None else fine
        field = np.clip(visible[fluids.INTERIOR].T / 3.0, 0, 1, order="C")
        yield Frame(field=field)
        u, v, density = fluids.smoke_step(
            u, v, density, dx, dt, eps=confinement, beta=buoyancy, source=source
        )
        density *= 0.99
        if strength is not None:
            x, y, fine, _, _ = fluids.wavelet_turbulence_step(
                u, v, x, y, fine, dx, dt, tile, strength=strength, source=fine_source
            )
            fine *= 0.99


def smoke(buoyancy: float = 1.0, confinement: float = 15.0):
    yield from _plume(40, buoyancy, confinement)


def wavelet_turbulence(buoyancy: float = 1.0, strength: float = 1.0):
    yield from _plume(32, buoyancy, 0.0, strength)


def projection(radius: float = 0.15, iterations: int = 12):
    n = 32
    dx = 1.0 / n
    x, y = fluids.cell_centers(n + 2, n + 2, dx)
    solid = (x - 0.5) ** 2 + (y - 0.5) ** 2 < radius**2
    u, v = np.ones_like(x), np.zeros_like(y)
    angle = np.linspace(0, 2 * np.pi, 97)
    ring = 0.5 + radius * np.column_stack((np.cos(angle), np.sin(angle)))
    outline = np.stack((ring[:-1], ring[1:]), axis=1)
    scale = 3
    x, y = fluids.cell_centers(n * scale + 2, n * scale + 2, dx / scale)
    obstacle = (x - 0.5) ** 2 + (y - 0.5) ** 2 < radius**2
    jet = np.exp(-(((y - 0.5) / 0.18) ** 2))
    dye = jet * (x < 0.12)
    tick = 0
    while True:
        yield Frame(field=dye[fluids.INTERIOR].T.copy(), lines=outline)
        if tick < iterations:
            u, v, _ = fluids.iterated_orthogonal_projection(u, v, dx, solid, 1)
            feet = fluids.foot_points(
                fluids.coarse_to_fine(u, scale),
                fluids.coarse_to_fine(v, scale),
                dx / scale,
                1.0 / 120,
                trace="rk2",
            )
        tick += 1
        dye[fluids.INTERIOR] = fluids.sample_grid(dye, *feet)
        dye[obstacle] = 0.0
        dye[:2] = jet[:2] * (0.55 + 0.45 * np.cos(2 * np.pi * tick / 32))


SCENES = {
    heat: {
        "method": ["forward", "backward"],
        "boundary": ["periodic", "neumann", "dirichlet"],
        "diffusivity": (0.2, 1.2, 0.1),
    },
    gray_scott: {
        "method": ["explicit", "imex"],
        "feed": (0.04, 0.06, 0.001),
        "kill": (0.06, 0.07, 0.0005),
    },
    advection: {"trace": ["euler", "rk2"], "period": (1.0, 6.0, 0.5)},
    smoke: {"buoyancy": (0.5, 2.0, 0.1), "confinement": (0.0, 30.0, 1.0)},
    wavelet_turbulence: {"buoyancy": (0.5, 2.0, 0.1), "strength": (0.0, 2.0, 0.1)},
    projection: {"radius": (0.08, 0.25, 0.01), "iterations": (1, 16, 1)},
}
