# live

The Lenia simulator in use today: one python file, one runner.

```bash
./lenia.sh                            # orbium, live 128x128 window
./lenia.sh circium                    # another creature: orbium | scutium | circium
./lenia.sh orbium 0.16                # override mean
./lenia.sh orbium 0.147 0.02 0.1      # override mean width dt, in order
```

The runner creates its virtualenv on first use. Without it:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python lenia.py
```

## Files

| file | what |
|---|---|
| `lenia.py` | everything: `Rule`, `RingKernel`, `World`, `LeniaRenderer`, hardcoded `PRESETS`, CLI |
| `lenia.sh` | creates `.venv` if needed, runs `lenia.py` |

## Values

`lenia.py [preset] [mean] [width] [dt]` — trailing numbers replace the
preset's rule in order.

Presets: `orbium` (glides), `scutium` (cruises), `circium` (pulses in place).
Detuning the mean melts the creature: orbium survives m 0.145–0.155, dies at
0.16 — the zone that supports life is a few thousandths wide.

To add a creature, append an entry to `PRESETS` in `lenia.py`: a seed array
and a `Rule(mean, width, dt)`.

## The math

```
potential = kernel (x) world          # circular convolution, torus world
growth    = 2·exp(−(u−m)²/2s²) − 1
world     = clip(world + dt·growth, 0, 1)
```

Seeds and parameters come from Bert Chan's reference Lenia implementation
(`old/archive/upstream/chan-lenia/Python/animals.json` in this repository).
Each preset is verified to run 500+ steps with stable mass.
