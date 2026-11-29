#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT

uv export --locked --no-default-groups --no-emit-project --no-hashes   --output-file "$scratch/constraints.txt" >/dev/null
uv build --wheel --out-dir "$scratch/dist"
uv venv --python 3.12 "$scratch/venv"
python_bin="$scratch/venv/bin/python"
uv pip install --python "$python_bin" --constraint "$scratch/constraints.txt"   jax equinox pydantic pyyaml
uv pip install --python "$python_bin" --no-deps "$scratch"/dist/*.whl

mkdir "$scratch/run"
cd "$scratch/run"
env -u DISPLAY -u WAYLAND_DISPLAY JAX_PLATFORMS=cpu JAX_DISABLE_JIT=0   "$python_bin" -I -B "$repo_root/tests/architecture/isolated_imports.py" minimal
