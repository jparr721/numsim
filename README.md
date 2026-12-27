# numsim

Interactive Python simulations for [Elementary Numerical Methods for Physical Simulation](https://elementary-numerical-methods.pages.dev/) by Jarred Parr.

## Run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). In a terminal on a desktop computer, run

```sh
git clone https://github.com/jparr721/numsim.git
cd numsim
uv sync --locked
uv run numsim cantilever
```

Select an experiment in the window. Change a value to restart it with the new parameters.

```sh
uv run numsim --help
uv run numsim cantilever --help
uv run numsim cantilever --young-modulus 1200 --poisson-ratio 0.35
uv run numsim gray-scott --feed 0.05 --kill 0.0675
uv run numsim letter-c --gravity 10 --stiffness 4500
uv run numsim vertex-face --target corner
uv run numsim folded-sheet --thickness 0.08
```

## Experiments

| Chapter | Commands |
| --- | --- |
| 1. Reaction and diffusion | `heat-line`, `heat`, `gray-scott` |
| 2. Particles | `oscillator`, `spring-triangle`, `hanging-sheet`, `slope-impact`, `disk-impact` |
| 3. Hyperelasticity | `spring-block`, `compression`, `cantilever` |
| 4. Collisions | `penalty-drop`, `block-pair`, `letter-c`, `vertex-face`, `folded-sheet` |
| 5. Fluids | `advection`, `jet`, `projection`, `pressure`, `smoke`, `wavelet-turbulence` |
| 6. Eigensystems | `modes` |
| 7. Newton's method | `spring-equilibrium`, `kicked-chain` |

## Controls

| Input | Action |
| --- | --- |
| A | Pause or resume |
| Space | Advance one frame |
| R | Restart |
| Scroll | Zoom |
| Drag | Pan in 2D or orbit in 3D |
| Shift and drag | Pan |
| Double-click | Reset the camera |

## Tests

```sh
uv run pytest -q
```

[CC0 1.0 Universal](LICENSE)
