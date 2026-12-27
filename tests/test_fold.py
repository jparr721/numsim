import numpy as np
import pytest

from numsim.fold import folded_sheet


@pytest.mark.parametrize(
    "gravity,tension,thickness,restitution",
    [(8, 80, 0.03, 0.8), (12, 30, 0.1, 0), (10, 50, 0.06, 0.4)],
)
def test_fold_stays_separated(gravity, tension, thickness, restitution):
    frames = folded_sheet(gravity, tension, thickness, restitution)
    first = next(frames)
    fixed = first.points[:, 1] == 0
    contacts = 0
    released = False
    for _ in range(360):
        frame = next(frames)
        assert np.min(frame.points[~fixed, 1]) >= thickness - 1e-10
        if len(frame.contacts):
            contacts += 1
            np.testing.assert_allclose(frame.contacts[:, 0, 1], thickness)
            np.testing.assert_allclose(frame.contacts[:, 1, 1], 0)
        elif contacts and frame.points[~fixed, 1].min() > 0.15:
            released = True
    assert contacts and released
