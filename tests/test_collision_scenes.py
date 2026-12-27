from inspect import signature
from itertools import islice, product

import numpy as np
import pytest

from numsim import collision, collisions, fem
from numsim.scene import Frame


def settings(scene):
    options = collision.SCENES[scene]
    limits = [v if isinstance(v, list) else v[:2] for v in options.values()]
    return [{}] + [dict(zip(options, values)) for values in product(*limits)]


def frames(scene, options, ticks):
    run = scene(**options)
    result = list(islice(run, ticks))
    assert len(result) == ticks
    first = result[0]
    assert isinstance(first, Frame)
    assert not np.array_equal(first.points, result[1].points)
    assert not len(first.contacts)
    assert any(len(frame.contacts) for frame in result)
    dim = first.points.shape[1]
    for indices, size in [(first.edges, 2), (first.faces, 3)]:
        assert indices.shape[1] == size
        assert indices.dtype.kind in "iu"
        assert 0 <= indices.min() <= indices.max() < len(first.points)
    points = np.stack([f.points for f in result])
    assert np.isfinite(points).all()
    assert np.all(points[:, :, :2] >= first.bounds[:2])
    assert np.all(points[:, :, :2] <= first.bounds[2:])
    for frame in result:
        assert frame.contacts.shape[1:] == (2, dim)
        for p, q in frame.contacts:
            assert np.any(np.all(frame.points == p, axis=1))
            assert 0 < np.linalg.norm(p - q) < 0.2
    return result, points


@pytest.mark.parametrize("scene", collision.SCENES)
def test_controls(scene):
    parameters = signature(scene).parameters
    assert parameters.keys() == collision.SCENES[scene].keys()
    for name, param in parameters.items():
        assert param.annotation in (int, float, str)
        assert isinstance(param.default, param.annotation)
        spec = collision.SCENES[scene][name]
        if param.annotation is str:
            assert param.default in spec
        else:
            low, high, step = spec
            assert low <= param.default <= high and step > 0


def check_mesh(result, points):
    faces = result[0].faces
    assert all(np.all(fem.signed_areas(f.points, faces) > 0) for f in result)
    edges = collisions.oriented_surface_edges(faces)
    a, b = points[:, edges[:, 0]], points[:, edges[:, 1]]
    side_a = collisions.cross2((b - a)[:, :, None], a[:, None] - a[:, :, None])
    side_b = collisions.cross2((b - a)[:, :, None], b[:, None] - a[:, :, None])
    straddles = side_a * side_b < -1e-16
    assert not np.any(straddles & straddles.transpose(0, 2, 1))


@pytest.mark.parametrize("options", settings(collision.letter_c))
def test_letter_c_closes_and_reopens_without_crossing(options):
    result, p = frames(collision.letter_c, options, 120)
    check_mesh(result, p)
    base = p[0, :, 1] == 0
    assert np.all(p[:, base] == p[0, base])
    tip = p[0, :, 0] == p[0, :, 0].max()
    lower = tip & (p[0, :, 1] < 0.45)
    upper = tip & ~lower
    opening = p[:, upper, 1].min(axis=1) - p[:, lower, 1].max(axis=1)
    assert 0 < opening.min() < 0.04
    assert opening[-1] > 0.08
    assert not len(result[-1].contacts)


@pytest.mark.parametrize("options", settings(collision.block_pair))
def test_blocks_deform_and_separate(options):
    ticks = round(65 / options.get("speed", 0.9))
    result, p = frames(collision.block_pair, options, ticks)
    check_mesh(result, p)
    lower, upper = np.split(p, 2, axis=1)
    distance = upper[:, :, 1].mean(axis=1) - lower[:, :, 1].mean(axis=1)
    assert distance.min() < distance[0] - 0.4
    assert distance[-1] > distance.min() + 0.01
    lengths = np.linalg.norm(lower[:, 1] - lower[:, 0], axis=1)
    assert np.ptp(lengths) > 1e-4


@pytest.mark.parametrize("options", settings(collision.vertex_face))
def test_vertex_bounces_off_moving_face_and_rim(options):
    result, p = frames(collision.vertex_face, options, 40)
    assert result[0].dots
    assert np.ptp(p[:, 1, 1]) > 0.1
    target = options.get("target", "interior")
    first = next(i for i, frame in enumerate(result) if len(frame.contacts))
    for frame in result:
        for vertex, foot in frame.contacts:
            expected = np.clip(
                vertex, frame.points[1:].min(axis=0), frame.points[1:].max(axis=0)
            )
            np.testing.assert_allclose(foot, expected, atol=1e-12)
            assert np.linalg.norm(vertex - foot) >= 0.12 - 1e-9
    after = p[first : first + 7, 0]
    if target == "interior":
        assert np.diff(after[:, 1]).max() > 0
        assert np.all(p[:, 0, 1] > p[:, 1, 1])
    else:
        assert after[-1, 0] > after[0, 0]
        if target == "corner":
            assert after[-1, 2] > after[0, 2]


def test_incident_faces_and_distant_candidates_do_not_create_contacts():
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.9, 0.01, 0.9]]
    )
    faces = np.array([[0, 1, 2]])
    assert not len(collision._face_lines(points, faces, 0.1))
    points[3] = [0.3, 0.05, 0.3]
    lines = collision._face_lines(points, faces, 0.1)
    np.testing.assert_allclose(lines, [[points[3], [0.3, 0.0, 0.3]]])


@pytest.mark.parametrize("target", ["interior", "edge", "corner"])
def test_fast_vertex_cannot_skip_paddle(target):
    frame = next(collision.vertex_face(target=target))
    velocity = np.array([0.0, -120.0, 0.0])
    end, outgoing = collision._paddle_step(
        frame.points, frame.faces, velocity, 0.05, 0.12, 0.8
    )
    assert outgoing[1] > 0
    assert end[0, 1] > end[1, 1]
    if target == "interior":
        assert outgoing[1] == pytest.approx(3.0 + 0.8 * 123.0)


def test_fast_blocks_do_not_swap_sides_between_frames():
    run = collision.block_pair(speed=20.0, shift=0.0)
    start, end = next(run), next(run)
    lower = start.points[:, 1] < 0.75
    assert end.points[lower, 1].max() < end.points[~lower, 1].min()
    assert len(end.contacts)


def test_fast_near_miss_keeps_velocity():
    frame = next(collision.vertex_face(target="corner"))
    frame.points[0, [0, 2]] = 0.90
    velocity = np.array([0.0, -120.0, 0.0])
    end, outgoing = collision._paddle_step(
        frame.points, frame.faces, velocity, 0.05, 0.12, 0.8
    )
    np.testing.assert_array_equal(outgoing, velocity)
    assert end[0, 1] == pytest.approx(-1.0)


def test_diagonal_seam_produces_one_response():
    frame = next(collision.vertex_face())
    frame.points[0, [0, 2]] = 0.0
    velocity = np.array([0.0, -120.0, 0.0])
    end, outgoing = collision._paddle_step(
        frame.points, frame.faces, velocity, 0.0, 0.12, 0.8
    )
    np.testing.assert_allclose(outgoing, [0.0, 96.0, 0.0], atol=1e-10)
    assert end[0, 1] == pytest.approx(0.12 + 0.8 * 1.12)
