from dataclasses import dataclass

import numpy as np


@dataclass
class Frame:
    bounds: tuple[float, float, float, float] = (0, 0, 1, 1)
    points: np.ndarray | None = None
    edges: np.ndarray | None = None
    faces: np.ndarray | None = None
    field: np.ndarray | None = None
    contacts: np.ndarray | None = None
    dots: bool = False
    lines: np.ndarray | None = None
