# lenia-finder — archived research code

This is the original evolutionary-search project, kept for reference. It is
superseded by the live simulator in the repository (`live/`,
`lenia-simple/`, `./lenia.sh`).

Run the commands below from inside this `old/` directory.

# lenia-finder

This project searches for patterns in a Lenia cellular automaton with three channels. It generates configurations. It simulates each one and scores its behavior. The scores guide the next search step. The simulator and mathematical search work without an image model. Text search and visual diversity search use MobileCLIP2-S2.

The code has four parts:

- `simulation/` runs Lenia.
- `evaluation/` measures trajectories and image similarity.
- `search/` proposes configurations.
- `experiments/` screens archives and makes visualizations.

Run the commands below from the repository root.

## Standalone simulator (3-channel, superseded by live/lenia.py)

The standalone simulator keeps the full Lenia update in
[`sim.py`](sim.py). It opens a live 128×128 simulation
with NumPy FFT and Matplotlib, using no search or evaluation packages. It uses
seven saved configurations from the verified soliton catalog, bundled in
[`simulation/presets.json`](simulation/presets.json). Two move across the world;
five oscillate in place. The JSON contains the full parameter vectors, so the
ignored `archive/` directory is not needed to replay them.

```bash
uv run sim.py --list
uv run sim.py
uv run sim.py small_mover --save small_mover.gif
```

To demonstrate parameter changes, keep the live window focused and press
left/right to decrease/increase the growth mean `m`, `[`/`]` to narrow/widen
the growth width `s`, or down/up to decrease/increase the growth height `h`.
The current offsets and scales appear above the simulation. You can also set
them before starting:

```bash
uv run sim.py mover --m-shift 0.01 --s-scale 1.1 --h-scale 0.9
```

These controls adjust all 15 kernels in the saved rule. The initial cells and
kernel shapes remain those of the selected preset.

The default `uv run sim.py` opens the live demo. Once `.venv` is installed,
this command also works without internet. `run-demo.sh` explicitly forces uv
offline. For another Mac with Apple silicon, build
`dist/lenia-offline-macos-arm64.zip` with `./build-offline-bundle.sh` while you
still have internet. The zip includes uv, Python 3.12, dependencies, code, and
presets. Unzip it and run `./run-demo.sh mover` inside the extracted folder.

The default command opens a live window after 5,000 warmup steps. Use
`--warmup 0` to watch a pattern from its initial seed, `--speed` to set
simulation steps per frame, and `--fps` to set playback speed. `--save` writes
a GIF; `--frames` controls its length. Run `uv run sim.py --help`
for all options.

## Install

Use Python 3.10–3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install `requirements-visual.txt` for visual searches. On NVIDIA Linux, install a CUDA build of JAX that matches your driver. The recorded runs used `jax[cuda12]==0.4.38`.

## Run

Search for the original text target:

```bash
python -m search.target "a biological cell under the microscope" \
  --encoder mobileclip2-s2 --device cuda:0 --iterations 1000 \
  --population 16 --simulation-batch 16 --inference-batch 128 \
  --output runs/cell
```

Visual diversity search:

```bash
python -m search.illumination --archive-size 5000 --children 32 \
  --iterations 10000 --output runs/illumination
```

Screen the saved archive of 5,000 configurations. Then search around its candidates:

```bash
ARCHIVE=archive/runs/vast-59037478/illumination-s2
python -m experiments.screen_soliton_archive "$ARCHIVE" runs/screen --stages 500,1000,5000
python -m search.behavior "$ARCHIVE" runs/screen/stage-05000.csv \
  runs/neighborhood --phase neighborhood --evaluations 500000
```

`search.behavior` also accepts `--phase qd` and `--phase random`. Use `python -m <module> --help` for other options. Searches save checkpoints in their output directories. Add `--resume` to continue a visual search. These examples require substantial GPU time.

## Saved runs

The local `archive/` directory contains completed runs, checkpoints, videos, and source snapshots. Git ignores this directory. Git also ignores new results in `runs/`.

Lenia dynamics and seed patterns come from [LeniaBreeder](https://leniabreeder.github.io/) through [ASAL](https://github.com/SakanaAI/asal). The visual search methods adapt ASAL. Numerical screening draws on Hamon et al. and CARL. The original source checkouts are in `archive/upstream/`.
