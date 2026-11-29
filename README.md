# Lenia Finder

Code accompanying **Design and Simulation of Zero Player Games**. The repository has two parts:

| Directory | Purpose |
| --- | --- |
| [`old/`](old/README.md) | Three channel Lenia simulation, configuration search, screening, verification, and saved presets used in the report. |
| [`live/`](live/README.md) | Small single channel Lenia demonstration for exploring a few familiar patterns. |

## Replay the verified patterns

The seven configurations shown in the report are included in [`old/simulation/presets.json`](old/simulation/presets.json). To list and replay them:

```bash
cd old
uv run sim.py --list
uv run sim.py mover
```

The `mover` preset is the comet shaped configuration discussed in the report. `sim.py` also accepts `--save` to write an animation; run `uv run sim.py --help` for options. The simulation uses NumPy and Matplotlib and does not need the search dependencies.

## Reproduce the search workflow

The research modules live under `old/simulation/`, `old/evaluation/`, `old/search/`, and `old/experiments/`. Start with the [research code guide](old/README.md) for installation and commands. The full visual search requires a compatible GPU and its additional dependencies. Large run archives and generated media are not stored in Git; the code can create new runs, while the seven verified parameter sets are bundled for replay.

The lightweight demonstration in `live/` is a separate, single channel simulator. Its presets are not the seven verified configurations from the report.
