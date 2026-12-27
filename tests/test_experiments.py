from itertools import islice

import numpy as np
import pytest

from numsim import experiments, modes


@pytest.mark.parametrize("material", ["stable", "arap", "corotational"])
@pytest.mark.parametrize("mode", range(1, 10))
def test_mode_deforms_cube(material, mode):
    frames = modes.modes(material=material, mode=mode)
    start = next(frames)
    later = next(islice(frames, 23, None))
    assert later.points.shape == (8, 3)
    assert np.linalg.norm(later.points - start.points) > 0.01
    np.testing.assert_allclose(later.points.mean(axis=0), 0, atol=1e-12)


def test_integrator_energy():
    def radius(method):
        frames = experiments.oscillator(method)
        return np.linalg.norm(next(islice(frames, 40, None)).points[1])

    assert radius("forward") > 1.2
    assert radius("symplectic") == pytest.approx(1, abs=0.07)
    assert radius("backward") < 0.8


@pytest.mark.parametrize("method", ["V", "W", "jacobi"])
def test_pressure_error_decays(method):
    stream = experiments.pressure(method)
    first = next(stream).field
    later = next(islice(stream, 10, None)).field
    assert np.std(later) < np.std(first) * 0.25


@pytest.mark.parametrize("normal", ["face", "offset"])
def test_penalty_rebound(normal):
    frames = list(islice(experiments.penalty_drop(normal=normal), 160))
    y = np.array([f.points[0, 1] for f in frames])
    assert np.any(np.diff(y) > 0)
    assert any(f.contacts is not None for f in frames)


@pytest.mark.parametrize("wall", ["slip", "no-slip", "outflow"])
def test_jet_travels_right(wall):
    frame = next(islice(experiments.jet(wall), 90, None))
    assert np.isfinite(frame.field).all()
    assert frame.field[:, 25:].max() > 0.1


def test_spring_block_expands():
    frame = next(islice(experiments.spring_block(), 75, None))
    assert np.ptp(frame.points[:, 0]) > 1
    assert frame.points[:, 1].max() == pytest.approx(0.55)


@pytest.mark.parametrize("profile", ["step", "spike"])
def test_heat_line_spreads(profile):
    stream = experiments.heat_line(profile)
    start = next(stream)
    later = next(islice(stream, 170, None))
    assert later.points[90, 1] > start.points[90, 1]
