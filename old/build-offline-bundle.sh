#!/bin/sh
set -eu
cd "$(dirname "$0")"
bundle=dist/lenia-offline-macos-arm64
archive=$bundle.zip
python_home=$(cd "$(dirname "$(readlink .venv/bin/python)")/.." && pwd -P)
mkdir -p dist
rm -rf "$bundle" "$archive"
mkdir -p "$bundle/simulation"
cp sim.py pyproject.toml uv.lock .python-version run-demo.sh README.md "$bundle/"
cp simulation/presets.json "$bundle/simulation/"
cp "$(command -v uv)" "$bundle/uv"
cp -R .venv "$bundle/.venv"
cp -R "$python_home" "$bundle/python"
ditto -c -k --keepParent "$bundle" "$archive"
echo "$archive"
