param([switch]$LoadOnly)

$ErrorActionPreference = 'Stop'
$project = $PSScriptRoot
$python = Join-Path $project '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw 'Create the Python 3.12 environment with START_WINDOWS.bat first.'
}

if (-not $env:PGHOST) { $env:PGHOST = '127.0.0.1' }
if (-not $env:PGPORT) { $env:PGPORT = '5432' }
if (-not $env:PGDATABASE) { $env:PGDATABASE = 'retention_lens' }
if (-not $env:PGUSER) { $env:PGUSER = 'retention_etl' }
$localPassfile = Join-Path $project '.local/pgpass.conf'
if (-not $env:PGPASSFILE -and (Test-Path -LiteralPath $localPassfile)) {
    $env:PGPASSFILE = $localPassfile
}

Push-Location -LiteralPath $project
try {
    $options = @()
    if ($LoadOnly) { $options += '--load-only' }
    & $python -m src.etl @options
    if ($LASTEXITCODE -ne 0) { throw "Warehouse refresh failed with exit code $LASTEXITCODE." }
} finally {
    Pop-Location
}
