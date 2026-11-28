#!/bin/sh
set -eu
cd "$(dirname "$0")"
export UV_OFFLINE=1
export UV_PYTHON_DOWNLOADS=never
if [ -x ./uv ]; then
    uv_command=./uv
    ln -sfn ../../python/bin/python3.12 .venv/bin/python
    cat > .venv/pyvenv.cfg <<EOF
home = $PWD/python/bin
implementation = CPython
version_info = 3.12
include-system-site-packages = false
EOF
else
    uv_command=uv
fi
exec "$uv_command" run --offline --no-sync --python .venv/bin/python sim.py "$@"
