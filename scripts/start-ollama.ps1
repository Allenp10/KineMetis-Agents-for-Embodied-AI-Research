$ErrorActionPreference = 'Stop'
function Get-LocalOllamaModels {
    try {
        return (Invoke-RestMethod 'http://127.0.0.1:11434/api/tags' -TimeoutSec 3).models
    } catch { return $null }
}
if (-not (Get-LocalOllamaModels)) {
    $exe=(Get-Command ollama.exe).Source
    $env:OLLAMA_HOST='127.0.0.1:11434'
    $env:OLLAMA_NO_CLOUD='1'
    Start-Process -FilePath $exe -ArgumentList 'serve' -WindowStyle Hidden
    for ($i=0;$i -lt 12;$i++) {
        Start-Sleep -Seconds 1
        if (Get-LocalOllamaModels) {break}
    }
}
$models=Get-LocalOllamaModels
if (-not $models) { throw 'No local Ollama model is available.' }
$models | Select-Object name,size
