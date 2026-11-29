# Research code

This directory contains the three channel Lenia search workflow used for **Design and Simulation of Zero Player Games**. Run the commands below from `old/`.

| Path | Role |
| --- | --- |
| `simulation/` | Lenia dynamics, initial patterns, and the seven verified presets. |
| `evaluation/` | Simulation measurements and visual comparison used by the search. |
| `search/` | Target guided search, visual archive construction, and behavioral search. |
| `experiments/` | Screening, verification, and report figure generation. |
| `sim.py` | Standalone replay of the seven verified presets. |

## Replay the verified configurations

With [uv](https://docs.astral.sh/uv/) installed, run:

```bash
uv run sim.py --list
uv run sim.py mover
uv run sim.py mover --save mover.gif
```

`sim.py` uses the parameter sets in `simulation/presets.json`. This path needs only NumPy and Matplotlib, which are declared in `pyproject.toml`. Use `uv run sim.py --help` for playback and export options.

## Run the search pipeline

The full pipeline requires a compatible GPU. From this directory, install the numerical requirements in `requirements.txt`. Install `requirements-visual.txt` as well to run the visual searches, and `requirements-report.txt` for the optional plotting tools. On NVIDIA Linux, install a CUDA build of JAX matching your driver. The standalone `uv` environment uses Python 3.12.

```bash
python -m search.illumination --archive-size 5000 --children 32 \
  --iterations 10000 --output runs/illumination
python -m experiments.screen_soliton_archive runs/illumination runs/screen \
  --stages 500,1000,5000
python -m search.behavior runs/illumination runs/screen/stage-05000.csv \
  runs/neighborhood --phase neighborhood --evaluations 500000
```

The archive begins from the published `5N7KKM` Lenia preset. The visual search proposes mutations, then the numerical screen measures activity, persistence, coherence, and movement. `search.behavior` selects 512 screened parents for neighborhood search, MAP Elites, or a random search comparison. Run each module with `--help` for its full options. `experiments/verify_solitons.py` and `experiments/verify_search_solitons.py` perform the longer control and perturbation checks.

The visual archive uses an image comparison model to select varied rendered outcomes. Its selection method is in `search/illumination.py`. The resulting archive is screened with numerical criteria in `experiments/screen_soliton_archive.py`. This distinction matters when interpreting the results.

Large checkpoints, videos, and previous run data are excluded from Git. The repository includes the seven verified parameter sets for replay, but reproducing the complete search requires running the pipeline again. The Lenia dynamics and starting pattern derive from [LeniaBreeder](https://leniabreeder.github.io/) through [ASAL](https://github.com/SakanaAI/asal).
