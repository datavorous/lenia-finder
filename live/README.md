# Single channel Lenia demonstration

This directory contains a compact interactive simulator. It is separate from the three channel research code in [`old/`](../old/README.md).

```bash
./lenia.sh
./lenia.sh scutium
./lenia.sh orbium 0.16
```

`lenia.sh` creates a local virtual environment on first use. To install manually, run `pip install -r requirements.txt` and then `python lenia.py` from this directory. Use `python lenia.py --help` for the available arguments.

The code is in [`lenia.py`](lenia.py). Its built in presets are `orbium`, `scutium`, and `circium`; optional numbers override the mean, width, and time step in that order. The initial patterns and parameters are adapted from [Chan's Lenia implementation](https://github.com/Chakazul/Lenia).

For the seven patterns verified in the report, use [`old/sim.py`](../old/sim.py) and its bundled parameter sets instead.
