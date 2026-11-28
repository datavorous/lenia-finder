#!/bin/sh
# One command for the Lenia simulator:
#
#   ./lenia.sh                      # orbium in the live demo window (128x128)
#   ./lenia.sh circium              # any preset
#   ./lenia.sh orbium 0.16          # rule override: mean, then width, then dt
#
# Creates the virtualenv on first use.
set -e
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
    .venv/bin/python -m pip install -q -r requirements.txt
fi

exec .venv/bin/python lenia.py "$@"
