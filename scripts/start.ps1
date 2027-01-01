param([int]$Port=8765,[switch]$Rebuild,[switch]$WithOllama,[switch]$AllowHosted,[switch]$AllowLibero)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
function Confirm-CommandExit {
    if ($LASTEXITCODE -ne 0) { throw "Command failed with exit code $LASTEXITCODE" }
}
$python = '.\.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    $choices = @('python', "$HOME\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe", 'python3')
    $found = $false
    foreach ($exe in $choices) {
        if (Get-Command $exe -ErrorAction SilentlyContinue) {
            & $exe -c 'import sys; sys.exit(sys.version_info < (3,11))'
            if ($LASTEXITCODE -eq 0) {
                & $exe -m venv .venv
                Confirm-CommandExit
                $found = $true
                break
            }
        }
    }
    if (-not $found) { throw 'Install Python 3.11+ and add it to PATH.' }
    $Rebuild = $true
}
if ($Rebuild -or -not (Test-Path '.venv\.installed')) {
    & $python -m pip install -r requirements.txt
    Confirm-CommandExit
    Set-Content .venv\.installed 'ready'
}
if ($Rebuild -or -not (Test-Path 'frontend\dist\index.html') -or -not (Test-Path 'frontend\dist\reference.html')) {
    Push-Location frontend
    try {
        if (Get-Command pnpm.cmd -ErrorAction SilentlyContinue) {
            & pnpm.cmd install --frozen-lockfile
        } else {
            & npm.cmd install --no-package-lock
        }
        Confirm-CommandExit
        & node node_modules/typescript/bin/tsc --noEmit
        Confirm-CommandExit
        & node node_modules/vite/bin/vite.js build
        Confirm-CommandExit
    } finally { Pop-Location }
}
if ($WithOllama) { & .\scripts\start-ollama.ps1 }
Write-Host "Open http://127.0.0.1:$Port"
Write-Host "Sign in as operator with the password from DATA_DIR/.operator-token (default .data)."
$oldHosted = $env:KINEMETIS_ALLOW_HOSTED
$oldLibero = $env:KINEMETIS_ALLOW_LIBERO
try {
    if ($AllowHosted) { $env:KINEMETIS_ALLOW_HOSTED = '1' }
    if ($AllowLibero) { $env:KINEMETIS_ALLOW_LIBERO = '1' }
    & $python -m uvicorn backend.main:app --host 127.0.0.1 --port $Port --no-access-log
    Confirm-CommandExit
} finally {
    $env:KINEMETIS_ALLOW_HOSTED = $oldHosted
    $env:KINEMETIS_ALLOW_LIBERO = $oldLibero
}
