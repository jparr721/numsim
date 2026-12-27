from inspect import signature
from itertools import product

import numpy as np
import pytest

from numsim import motion
from numsim.scene import Frame


def cases():
    for scene, controls in motion.SCENES.items():
        yield pytest.param(scene, {}, id=scene.__name__)
        limits = [v if isinstance(v, list) else v[:2] for v in controls.values()]
        for values in product(*limits):
            name = "-".join([scene.__name__, *map(str, values)])
            yield pytest.param(scene, dict(zip(controls, values)), id=name)


@pytest.mark.parametrize("scene, options", list(cases()))
def test_live_scene(scene, options):
    stream = scene(**options)
    initial = next(stream)
    start = initial.points.copy()
    moved = False
    for tick in range(60):
        frame = initial if tick == 0 else next(stream)
        assert isinstance(frame, Frame)
        points = frame.points
        assert points.ndim == 2 and points.shape[1] == 2
        assert np.isfinite(points).all()
        assert frame.bounds == initial.bounds
        lo, hi = np.reshape(frame.bounds, (2, 2))
        assert (points >= lo).all() and (points <= hi).all(), (
            tick,
            points.min(0),
            points.max(0),
        )
        for indices, width in [(frame.edges, 2), (frame.faces, 3)]:
            if indices is not None:
                assert indices.ndim == 2 and indices.shape[1] == width
                assert np.issubdtype(indices.dtype, np.integer)
                assert 0 <= indices.min() <= indices.max() < len(points)
        if frame.contacts is not None:
            assert frame.contacts.shape[1:] == (2, 2)
            assert np.isfinite(frame.contacts).all()
        moved |= not np.array_equal(points, start)
    assert moved
    np.testing.assert_array_equal(initial.points, start)


@pytest.mark.parametrize("radius", [0.2 + i * 0.05 for i in range(5)])
def test_sheet_hits_disk(radius):
    stream = motion.disk_impact(radius)
    start = next(stream)
    assert start.contacts.size == 0
    hit = False
    for _ in range(180):
        frame = next(stream)
        for p, q in frame.contacts:
            assert np.linalg.norm(p - [0.8, -0.45]) == pytest.approx(radius, abs=1e-5)
            assert np.linalg.norm(q - [0.8, -0.45]) > radius
            hit = True
    assert hit


def test_controls_match_signatures():
    for scene, controls in motion.SCENES.items():
        params = signature(scene).parameters
        assert params.keys() == controls.keys()
        for name, param in params.items():
            assert type(param.default) is param.annotation
            values = controls[name]
            if param.annotation is str:
                assert isinstance(values, list) and param.default in values
            else:
                assert param.annotation in (int, float)
                low, high, step = values
                assert low <= param.default <= high and step > 0
                for value in (param.default, high):
                    steps = (value - low) / step
                    assert steps == pytest.approx(round(steps))


def test_sheet_sags_under_gravity():
    stream = motion.hanging_sheet()
    start = next(stream).points
    for _ in range(30):
        points = next(stream).points
    assert points[:, 1].min() < start[:, 1].min() - 0.3
    assert points[:, 1].max() > 0.95


def test_slope_contact_normal():
    stream = motion.slope_impact()
    frames = [next(stream) for _ in range(72)]
    assert frames[0].contacts.size == 0
    contacts = np.concatenate([frame.contacts for frame in frames])
    assert len(contacts) > 0
    normal = np.array([np.sin(np.radians(25)), np.cos(np.radians(25))])
    np.testing.assert_allclose(contacts[:, 0] @ normal, 0, atol=1e-8)
    assert (contacts[:, 1] @ normal > 0).all()


@pytest.mark.parametrize("speed, flips", [(2.0, False), (3.0, True)])
def test_triangle_inversion(speed, flips):
    stream = motion.spring_triangle(speed)
    frames = [next(stream) for _ in range(120)]
    assert any(f.points[2, 1] < f.points[0, 1] for f in frames) == flips


def test_cantilever_bends_at_free_end():
    stream = motion.cantilever()
    rest = next(stream).points
    for _ in range(30):
        points = next(stream).points
    fixed = rest[:, 0] == 0
    np.testing.assert_allclose(points[fixed], rest[fixed], atol=1e-10)
    tip = rest[:, 0] == 2
    assert np.all(points[tip, 1] < rest[tip, 1] - 0.2)


def test_compression_clamps_and_releases():
    stream = motion.compression(height=0.7)
    start = next(stream).points
    for _ in range(90):
        points = next(stream).points
    np.testing.assert_allclose(points[start[:, 1] == 1, 1], 0.7)
    np.testing.assert_allclose(points[start[:, 1] == 0, 1], 0)
    assert np.ptp(points[:, 0]) > 1
    for _ in range(90):
        points = next(stream).points
    np.testing.assert_allclose(points[start[:, 1] == 1, 1], 1)


def test_kick_moves_chain_but_anchor_stays_fixed():
    stream = motion.kicked_chain()
    initial = next(stream).points
    np.testing.assert_allclose(initial[:, 0], 0, atol=1e-9)
    for _ in range(15):
        points = next(stream).points
    assert (points == [0, 0]).all(axis=1).sum() == 1
    assert points[:, 0].max() > 0.5


def test_newton_spring_converges_and_picard_oscillates():
    for method in ("newton", "picard"):
        stream = motion.spring_equilibrium(load=3.0, method=method)
        tips = [next(stream).points[-1, 0] for _ in range(210)]
        assert tips[0] == 0
        assert max(tips) == pytest.approx(3, abs=1e-10)
        if method == "newton":
            assert tips[-1] + tips[-1] ** 3 == pytest.approx(3, abs=1e-10)
        else:
            assert min(tips[-60:]) < 0.5
            assert max(tips[-60:]) > 2.5
