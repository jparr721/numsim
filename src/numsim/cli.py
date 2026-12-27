from inspect import signature
from math import isfinite
from typing import Literal

import typer

from . import collision, experiments, fields, fold, modes, motion

SCENES = (
    fields.SCENES
    | motion.SCENES
    | collision.SCENES
    | fold.SCENES
    | modes.SCENES
    | experiments.SCENES
)
app = typer.Typer(
    no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False
)


def register(scene, controls):
    def launch(**params):
        from .viewer import run

        for name, value in params.items():
            if isinstance(value, float) and not isfinite(value):
                raise typer.BadParameter(name)
        run(SCENES, scene, params)

    spec = signature(scene, eval_str=True)
    options = []
    for name, param in spec.parameters.items():
        limits = controls[name]
        if isinstance(limits, list):
            param = param.replace(annotation=Literal[tuple(limits)])
        else:
            param = param.replace(
                default=typer.Option(param.default, min=limits[0], max=limits[1])
            )
        options.append(param)
    launch.__signature__ = spec.replace(parameters=options)
    app.command(scene.__name__.replace("_", "-"))(launch)


for scene, controls in SCENES.items():
    register(scene, controls)
