#!/bin/sh
# Runs worldmodel code in its own Linux environment, offline and without inherited settings.
#   sh worldmodel/run.sh worldmodel.job JOB.json
# The environment is ~/kinemetis-wm. Set KINEMETIS_WM to use another folder.
set -eu
base="${KINEMETIS_WM:-$HOME/kinemetis-wm}"
code="$(cd "$(dirname "$0")/.." && pwd -P)"
if [ ! -x "$base/venv/bin/python" ]; then
  echo 'km.failed {"reason": "environment"}'
  exit 3
fi
mkdir -p "$base/home"
exec /usr/bin/env -i PATH=/usr/bin:/bin:/usr/lib/wsl/lib LD_LIBRARY_PATH=/usr/lib/wsl/lib \
  HOME="$base/home" LANG=C.UTF-8 KINEMETIS_WM="$base" PYTHONPATH="$code" PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 NUMBA_CACHE_DIR="$base/home/numba" \
  MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=1 \
  "$base/venv/bin/python" -P -m "$@"
