from inspect import signature
from itertools import product

import numpy as np
import pytest

from numsim import fields
from numsim.scene import Frame


def advance(scene, ticks):
    for _ in range(ticks):
        next(scene)
    return next(scene).field


def test_scene_controls():
    assert set(fields.SCENES) == {
        fields.heat,
        fields.gray_scott,
        fields.advection,
        fields.smoke,
        fields.wavelet_turbulence,
        fields.projection,
    }
    for scene, controls in fields.SCENES.items():
        parameters = signature(scene).parameters
        assert parameters.keys() == controls.keys()
        for name, options in controls.items():
            param = parameters[name]
            assert type(param.default) is param.annotation
            if isinstance(options, list):
                assert param.annotation is str
                assert param.default in options
            else:
                low, high, step = options
                assert param.annotation in (int, float)
                assert low <= param.default <= high and step > 0
                for value in (param.default, high):
                    steps = (value - low) / step
                    assert steps == pytest.approx(round(steps))


def cases():
    for scene, controls in fields.SCENES.items():
        yield scene, {}
        limits = [v if isinstance(v, list) else v[:2] for v in controls.values()]
        for values in product(*limits):
            yield scene, dict(zip(controls, values, strict=True))


@pytest.mark.parametrize("scene, params", list(cases()))
def test_live_frames(scene, params):
    stream = scene(**params)
    first = next(stream)
    initial = first.field.copy()
    assert initial.ndim == 2 and np.ptp(initial) > 0
    xmin, ymin, xmax, ymax = first.bounds
    assert xmin < xmax and ymin < ymax
    for frame in (first, next(stream), next(stream), next(stream)):
        assert isinstance(frame, Frame)
        assert frame.bounds == first.bounds
        assert frame.field.shape == initial.shape
        assert np.issubdtype(frame.field.dtype, np.floating)
        assert 0 <= frame.field.min() <= frame.field.max() <= 1
    np.testing.assert_array_equal(first.field, initial)
    assert not np.allclose(frame.field, initial)


def test_heat_boundaries():
    start = next(fields.heat()).field
    periodic, insulated, cold = [
        advance(fields.heat(boundary), 100)
        for boundary in ("periodic", "neumann", "dirichlet")
    ]
    assert np.unravel_index(start.argmax(), start.shape) == (48, 54)
    assert periodic.max() < start.max()
    assert periodic[:, 0].max() > insulated[:, 0].max()
    assert periodic.sum() == pytest.approx(start.sum())
    assert insulated.sum() == pytest.approx(start.sum())
    assert cold.sum() < 0.9 * start.sum()


def test_gray_scott_reaction_spreads():
    start = next(fields.gray_scott()).field
    later = advance(fields.gray_scott(), 30)
    assert np.count_nonzero(later > 0.1) > np.count_nonzero(start > 0.1)
    assert later.max() > start.max()


def test_advection_turns_counterclockwise():
    dye = advance(fields.advection(period=2.0), 30)
    row, col = np.unravel_index(dye.argmax(), dye.shape)
    assert row / len(dye) == pytest.approx(0.5, abs=0.02)
    assert col / len(dye) == pytest.approx(0.22, abs=0.02)


@pytest.mark.parametrize("scene", [fields.smoke, fields.wavelet_turbulence])
def test_plume_rises(scene):
    stream = scene()
    initial = next(stream).field
    middle = len(initial) // 2
    assert initial[middle:].max() == 0
    assert advance(stream, 119)[middle:].max() > 0.1


def test_wavelet_strength_changes_fine_density():
    smooth = advance(fields.wavelet_turbulence(strength=0.0), 35)
    turbulent = advance(fields.wavelet_turbulence(strength=2.0), 35)
    assert np.max(np.abs(smooth - turbulent)) > 0.01


def test_dye_flows_around_obstacle():
    stream = fields.projection(radius=0.2)
    outline = next(stream).lines
    assert outline.shape[1:] == (2, 2)
    np.testing.assert_allclose(np.linalg.norm(outline - 0.5, axis=-1), 0.2)
    np.testing.assert_allclose(outline[:, 1], np.roll(outline[:, 0], -1, axis=0))
    dye = advance(stream, 179)
    y, x = (np.indices(dye.shape) + 0.5) / len(dye)
    assert dye[(x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.2**2].max() == 0
    mid = len(dye) // 2
    assert dye[:mid, mid].max() > 0.1
    assert dye[mid:, mid].max() > 0.1
    assert dye[:, x[0] > 0.8].max() > 0.1
