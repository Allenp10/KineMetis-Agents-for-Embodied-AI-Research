$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$python = '.\.venv-sim\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    & .\.venv\Scripts\python.exe -m venv .venv-sim
    if ($LASTEXITCODE -ne 0) { throw 'Unable to create the simulation environment.' }
}
& $python -m pip install --only-binary=:all: -r configs/sim-py312.txt
if ($LASTEXITCODE -ne 0) { throw 'Simulation dependencies failed to install.' }
& $python -I -c "import mujoco; assert mujoco.__version__ == '3.3.7'; print('MuJoCo CPU simulation ready')"
if ($LASTEXITCODE -ne 0) { throw 'MuJoCo import failed.' }
