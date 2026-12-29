$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$python = '.\.venv-rl\Scripts\python.exe'
if (-not (Test-Path $python)) {
    & .\.venv\Scripts\python.exe -m venv .venv-rl
    if ($LASTEXITCODE -ne 0) { throw 'Run scripts\start.ps1 once to prepare the base environment.' }
}
& $python -m pip install --only-binary=:all: -r configs/rl-windows-py312.txt
if ($LASTEXITCODE -ne 0) { throw 'RL installation failed.' }
& $python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Incompatible RL packages.' }
& $python -I -c "import torch, gymnasium, stable_baselines3; print('PyTorch',torch.__version__, 'Gymnasium',gymnasium.__version__, 'SB3',stable_baselines3.__version__)"
if ($LASTEXITCODE -ne 0) { throw 'RL imports failed.' }
Set-Content -LiteralPath .venv-rl\.installed -Value 'ready'
