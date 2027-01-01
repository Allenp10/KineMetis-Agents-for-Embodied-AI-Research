#!/usr/bin/env bash
# Run manually from Ubuntu. All persistent environment files stay inside the project.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$(uname -s)" != Linux || "${1:-}" != --download ]]; then
  echo "Review docs/SIMULATION.md first. Invoke from Ubuntu with --download to allow multi-GB package and model downloads."
  exit 2
fi
base="$PWD/.libero"
mkdir -p "$base"
mkdir -p "$base/home" "$base/tmp"
export HOME="$base/home" TMPDIR="$base/tmp" PIP_DISABLE_PIP_VERSION_CHECK=1
export HF_HOME="$base/cache" PIP_CACHE_DIR="$base/pip-cache" UV_CACHE_DIR="$base/uv-cache"
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 UV_PYTHON_INSTALL_DIR="$base/python"
export UV_LINK_MODE=copy
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
printf '%s\n' "Preparing Python 3.12 and LeRobot 0.7.1 for local simulation" >> "$base/setup.log"
if ! test -x "$base/venv/bin/python"; then
  if command -v python3.12 >/dev/null; then
    python3.12 -m venv "$base/venv"
  else
    python3 -m venv "$base/bootstrap"
    "$base/bootstrap/bin/python" -m pip install --only-binary=:all: uv
    "$base/bootstrap/bin/uv" venv --seed --python 3.12 "$base/venv"
  fi
fi
python="$base/venv/bin/python"
"$python" -I -c "import sys; assert sys.version_info[:2] == (3,12)"
if test -x "$base/bootstrap/bin/uv"; then
    "$base/bootstrap/bin/uv" pip install --python "$python" -c configs/libero-linux-py312.txt 'lerobot[evaluation,libero,smolvla]==0.7.1'
else
    "$python" -m pip install -c configs/libero-linux-py312.txt 'lerobot[evaluation,libero,smolvla]==0.7.1'
fi
"$python" -m pip check
"$python" -m pip freeze > "$base/requirements.lock"
"$python" -I scripts/cache-libero.py
"$python" -I scripts/cache-scenes.py
assets="$base/venv/lib/python3.12/site-packages/libero/libero/assets"
if ! test -e "$assets"; then
    ln -s "$base/scenes" "$assets"
fi
echo "Files prepared. Use Simulation Lab to check the environment before enabling GPU evaluation."
