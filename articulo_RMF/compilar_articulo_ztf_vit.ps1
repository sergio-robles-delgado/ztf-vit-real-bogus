param([switch]$Offline)
$ErrorActionPreference = "Stop"
Push-Location -LiteralPath $PSScriptRoot
try {
    $compiler = Join-Path $PSScriptRoot "tools\tectonic-0.17.0\tectonic.exe"
    if (-not (Test-Path -LiteralPath $compiler)) {
        throw "Falta Tectonic local. Consulte LEEME_RMF.md."
    }
    $env:TECTONIC_CACHE_DIR = Join-Path $PSScriptRoot "tools\tectonic-cache"
    $env:FONTCONFIG_FILE = Join-Path $PSScriptRoot "tools\fontconfig-ztf.conf"
    New-Item -ItemType Directory -Path (Join-Path $PSScriptRoot "tools\fontconfig-cache") -Force | Out-Null
    $compileArgs = @("--keep-logs", "--keep-intermediates", "--untrusted")
    if ($Offline) { $compileArgs += "--only-cached" }
    $compileArgs += "articulo_ztf_vit_rmf.tex"
    & $compiler @compileArgs
    if ($LASTEXITCODE -ne 0) { throw "Tectonic terminó con código $LASTEXITCODE" }
    Write-Output "PDF generado: $(Join-Path $PSScriptRoot 'articulo_ztf_vit_rmf.pdf')"
}
finally {
    Pop-Location
}
