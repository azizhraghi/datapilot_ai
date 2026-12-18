$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

$venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$installedPython = Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.14-64\python.exe'

if (Test-Path $venvPython) {
    $pythonExe = $venvPython
} elseif (Test-Path $installedPython) {
    $pythonExe = $installedPython
} else {
    $pythonExe = 'python'
}

$vendor = Join-Path $PSScriptRoot '.vendor'
if ((Test-Path $vendor) -and -not (Test-Path $venvPython)) {
    $env:PYTHONPATH = $vendor
}

if (-not (Test-Path 'frontend\node_modules')) {
    npm --prefix frontend ci
    if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency installation failed.' }
}

npm --prefix frontend run build
if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }

& $pythonExe -m uvicorn backend:app --host 127.0.0.1 --port 8000
