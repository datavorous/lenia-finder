# lenia-finder

Two parts:

- [`live/`](live/README.md) — the Lenia simulator in use today
- [`old/`](old/README.md) — the archived evolutionary-search project

## Live

```bash
cd live
./lenia.sh                    # live 128x128 demo window
./lenia.sh circium            # choose a creature: orbium | scutium | circium
./lenia.sh orbium 0.16        # detuned rule: mean, then width, then dt
```

One python file (`live/lenia.py`) with the presets hardcoded in it, and one
runner. No interactivity: every value comes from command-line arguments.

## Old

The original project: evolutionary search for Lenia solitons (text-prompt
search, visual diversity search, quality-diversity screening) with its engine,
evaluation, experiments, tests, docs, run archive, and virtualenv. Nothing
there is needed to run the live simulator. Run its commands from inside
`old/`.
