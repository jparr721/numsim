import numpy as np

from . import fem, newton, particles
from .scene import Frame

_DT = 1 / 60


def hanging_sheet(stiffness: float = 2.5):
    system, rest, edges = particles.hanging_sheet(c=stiffness)
    while True:
        x, v = rest, np.zeros_like(rest)
        for _ in range(240):
            yield Frame((-0.2, -1.45, 1.7, 1.2), x.reshape(-1, 2), edges, dots=True)
            x, v = particles.backward_euler_step(system, x, v, _DT)


def _impact(system, rest, springs, obstacle, outline, bounds, ticks, pins=()):
    ids = np.arange(len(outline)) + rest.size // 2
    edges = np.vstack((springs, np.column_stack((ids[:-1], ids[1:]))))
    while True:
        step = particles.KinematicStepper([obstacle], pins=pins)
        x, v = rest, np.zeros_like(rest)
        for _ in range(ticks):
            points = x.reshape(-1, 2)
            touch = points[list(step.contacts)]
            contacts = np.stack((touch, touch + 0.12 * obstacle.normal(touch)), axis=1)
            yield Frame(bounds, np.vstack((points, outline)), edges, contacts=contacts)
            x, v = step(system, x, v, _DT)


def slope_impact(angle: float = 25.0):
    system, x, edges, _ = particles.free_sheet(nx=4, ny=3, c=50.0)
    x = (x.reshape(-1, 2) + [-1.5, 1.2]).ravel()
    a = np.radians(angle)
    slope = particles.HalfPlane([0, 0], [np.sin(a), np.cos(a)])
    s = np.array([-2.0, 3.0])
    outline = np.column_stack((s, -np.tan(a) * s))
    yield from _impact(system, x, edges, slope, outline, (-2, -2.2, 3, 2), 72)


def disk_impact(radius: float = 0.3):
    system, x, edges, corners = particles.free_sheet(nx=9, ny=5, spacing=0.2, c=5.0)
    disk = particles.Disk([0.8, -0.45], radius)
    a = np.linspace(0.0, 2 * np.pi, 81)
    outline = disk.center + radius * np.column_stack((np.cos(a), np.sin(a)))
    yield from _impact(
        system, x, edges, disk, outline, (-0.2, -1.1, 1.8, 1), 180, corners
    )


def spring_triangle(speed: float = 3.0):
    system, rest = particles.spring_triangle()
    edges = np.array([[0, 1], [1, 2], [2, 0]])
    while True:
        x = rest
        v = speed * np.array([0.0, 0.5, 0.0, 0.5, 0.0, -1.0])
        for _ in range(480):
            yield Frame((-1.8, -1.8, 1.8, 2.4), x.reshape(-1, 2), edges, dots=True)
            x, v = particles.backward_euler_step(system, x, v, _DT)


def cantilever(young_modulus: float = 1000.0, poisson_ratio: float = 0.3):
    material = fem.StVK(*fem.lame_parameters(young_modulus, poisson_ratio))
    system, rest, pins = fem.cantilever(material)
    faces = system.mesh.triangles
    edges = fem.unique_edges(faces)
    while True:
        x, v = rest, np.zeros_like(rest)
        for _ in range(240):
            yield Frame((-0.25, -1.65, 2.25, 0.8), x.reshape(-1, 2), edges, faces)
            x, v = particles.backward_euler_step(system, x, v, _DT, constraints=pins)


def compression(
    height: float = 0.7, poisson_ratio: float = 0.3, material: str = "corotational"
):
    lame = fem.lame_parameters(1000.0, poisson_ratio)
    law = {
        "corotational": fem.CoRotational,
        "neo-hookean": fem.NeoHookean,
        "stable-neo-hookean": fem.StableNeoHookean.from_lame,
    }[material](*lame)
    rest, faces = fem.grid_mesh(6, 6)
    edges = fem.unique_edges(faces)
    system = fem.ElasticSystem(fem.TriangleMesh(rest, faces), law, gravity=(0, 0))
    pins = particles.Constraints(rest.size)
    for i in np.flatnonzero(rest[:, 1] == 0):
        pins.pin(i)
    top = np.flatnonzero(rest[:, 1] == 1)
    x = rest.ravel()
    v = np.zeros_like(x)
    while True:
        for tick in range(1, 181):
            points = x.reshape(-1, 2)
            yield Frame((-0.5, -0.15, 1.5, 1.2), points, edges, faces)
            target = 1 + (height - 1) * (1 - np.cos(2 * np.pi * tick / 180)) / 2
            for i in top:
                pins.pin(i, [0, target - points[i, 1]])
            x, v = particles.backward_euler_step(system, x, v, _DT, constraints=pins)


def kicked_chain(links: int = 4, kick: float = 3.0):
    chain = newton.hanging_chain(n=links)
    guess = np.arange(1, links + 1)[:, None] * [0.3, -0.3]
    rest, _ = newton.static_equilibrium(chain, guess.ravel())
    edges = chain.edges % (links + 1)
    length = -rest[-1]
    span = length + 0.5
    while True:
        x, v = rest, np.tile([kick, 0.0], links)
        for _ in range(360):
            points = np.vstack((x.reshape(-1, 2), chain.anchor))
            yield Frame((-span, -span, span, 0.35), points, edges, dots=True)
            x, v = newton.newton_backward_euler_step(chain, x, v, _DT)


def spring_equilibrium(load: float = 3.0, method: str = "newton"):
    spring = newton.HardeningSpring()
    trace = []
    solution, _ = newton.spring_equilibrium(spring, load, trace=trace)
    if method == "picard":
        trace = []
        try:
            newton.picard_1d(
                spring.secant_stiffness, load, 0.0, max_iter=14, trace=trace
            )
        except newton.SolverDidNotConverge:
            pass
    coil = np.linspace(0, 1, 19)
    y = np.zeros_like(coil)
    y[1:-1:2] = 0.1
    y[2:-1:2] = -0.1
    ids = np.arange(len(coil))
    edges = np.column_stack((ids[:-1], ids[1:]))
    target = np.array([[[solution, -0.25], [solution, 0.25]]])
    bounds = (-0.7, -0.5, load + 0.2, 0.5)
    while True:
        for start, end in zip(trace, trace[1:]):
            for tick in range(30):
                tip = start + (end - start) * min(tick / 18, 1)
                points = np.column_stack((-0.5 + (tip + 0.5) * coil, y))
                yield Frame(bounds, points, edges, lines=target)


SCENES = {
    hanging_sheet: {"stiffness": (2.0, 8.0, 0.5)},
    slope_impact: {"angle": (10.0, 35.0, 1.0)},
    disk_impact: {"radius": (0.2, 0.4, 0.05)},
    spring_triangle: {"speed": (1.0, 3.5, 0.1)},
    cantilever: {
        "young_modulus": (600.0, 2000.0, 100.0),
        "poisson_ratio": (0.0, 0.45, 0.05),
    },
    compression: {
        "height": (0.6, 0.9, 0.05),
        "poisson_ratio": (0.0, 0.45, 0.05),
        "material": ["corotational", "stable-neo-hookean", "neo-hookean"],
    },
    kicked_chain: {"links": (2, 6, 1), "kick": (1.0, 4.0, 0.5)},
    spring_equilibrium: {"load": (0.5, 3.0, 0.25), "method": ["newton", "picard"]},
}
