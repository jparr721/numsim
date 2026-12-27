import os
from inspect import signature

import numpy as np
import pytest
from typer.testing import CliRunner

from numsim import viewer
from numsim.cli import SCENES, app


@pytest.fixture(scope="module")
def application():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    return viewer.QApplication.instance() or viewer.QApplication([])


@pytest.mark.parametrize("scene", SCENES)
def test_cli_controls_and_playback(application, monkeypatch, scene):
    params = {name: p.default for name, p in signature(scene).parameters.items()}
    name = next(iter(params))
    limits = SCENES[scene][name]
    params[name] = limits[1] if params[name] == limits[0] else limits[0]
    windows = []

    def show(scenes, selected, options):
        windows.append(viewer.Viewer(scenes, selected, options))

    monkeypatch.setattr(viewer, "run", show)
    result = CliRunner().invoke(
        app,
        [
            scene.__name__.replace("_", "-"),
            "--" + name.replace("_", "-"),
            str(params[name]),
        ],
    )
    assert result.exit_code == 0, result.output
    (window,) = windows
    assert window.scene is scene
    assert {k: read() for k, read in window.inputs.items()} == params
    window.show()
    assert window.timer.isActive()
    start = window.canvas.grab().toImage()
    for _ in range(16):
        window.step()
    assert not window.timer.isActive()
    assert start != window.canvas.grab().toImage()
    window.reset()
    assert start == window.canvas.grab().toImage()
    window.toggle()
    assert window.timer.isActive()
    window.timer.stop()
    window.close()


def test_live_controls(application):
    from numsim.motion import cantilever

    window = viewer.Viewer(SCENES, cantilever, {})
    window.step()
    control = window.form.itemAt(0, viewer.QFormLayout.ItemRole.FieldRole).widget()
    control.setValue(1250)
    window.step()
    frames = cantilever(young_modulus=1250)
    next(frames)
    np.testing.assert_allclose(window.canvas.frame.points, next(frames).points)
    window.menu.setCurrentIndex(0)
    assert window.canvas.frame.field is not None
    window.close()


def test_invalid_input():
    for args in [
        ["heat", "--diffusivity", "nan"],
        ["modes", "--mode", "0"],
        ["jet", "--wall", "unknown"],
    ]:
        assert CliRunner().invoke(app, args).exit_code == 2
