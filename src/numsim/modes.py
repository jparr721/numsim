from itertools import count, product

import numpy as np

from . import eigensystems as eig
from .scene import Frame


def modes(
    material: str = "stable",
    mode: int = 4,
    stretch: float = 1.2,
    mu: float = 2.0,
    lam: float = 4.0,
    amplitude: float = 0.35,
):
    deformation = np.diag([stretch, 1.0, 0.85])
    if material == "arap":
        values, vectors = eig.arap_eigensystem(deformation, mu)
    elif material == "corotational":
        values, vectors = eig.corotational_eigensystem(deformation, mu, lam)
    else:
        values, vectors = eig.stable_neo_hookean_eigensystem(deformation, mu, lam)
    direction = eig.unvec(vectors[:, mode - 1])
    rate = np.sqrt(1 + abs(values[mode - 1]))
    vertices = np.array(list(product([-0.5, 0.5], repeat=3)))
    faces = []
    for axis in range(3):
        for side in (0, 1):
            a, b, c, d = [i for i in range(8) if (i >> axis) & 1 == side]
            faces.extend([[a, b, d], [a, d, c]])
    triangles = np.array(faces)
    for step in count():
        offset = amplitude * np.sin(step * rate / 60)
        points = vertices @ (deformation + offset * direction).T
        yield Frame((-1.5, -1.5, 1.5, 1.5), points, faces=triangles)


SCENES = {
    modes: dict(
        material=["stable", "corotational", "arap"],
        mode=(1, 9, 1),
        stretch=(0.4, 1.8, 0.05),
        mu=(0.1, 10, 0.1),
        lam=(0.1, 10, 0.1),
        amplitude=(0.05, 0.6, 0.05),
    )
}
