# Single-command local runner for Speech to Text (Backend + Frontend)
$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Join-Path $RootDir "backend"
$FrontendDir = Join-Path $RootDir "frontend"

$VenvPython = Join-Path $BackendDir ".venv\Scripts\python.exe"
$AlembicExe = Join-Path $BackendDir ".venv\Scripts\alembic.exe"
$UvicornExe = Join-Path $BackendDir ".venv\Scripts\uvicorn.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Error "Backend virtualenv not found at $VenvPython. Run 'py -3.11 -m venv backend\.venv' and 'pip install -r backend\requirements.txt' first."
    exit 1
}

if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    Write-Host "Installing frontend dependencies..." -ForegroundColor Yellow
    Push-Location $FrontendDir
    & npm.cmd install
    Pop-Location
}

if (-not $env:DATABASE_URL -and -not (Test-Path (Join-Path $BackendDir ".env"))) {
    $env:DATABASE_URL = "sqlite:///./local.db"
}

Write-Host "Running database migrations..." -ForegroundColor Cyan
Push-Location $BackendDir
try {
    & $AlembicExe upgrade head
    if ($LASTEXITCODE -ne 0) {
        throw "Alembic migration failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}

Write-Host ""
Write-Host "Starting Backend  -> http://localhost:8000 (Docs: http://localhost:8000/docs)" -ForegroundColor Green
Write-Host "Starting Frontend -> http://localhost:5173" -ForegroundColor Green
Write-Host "Press Ctrl+C to stop both servers." -ForegroundColor Yellow
Write-Host ""

$backendProc = $null
$frontendProc = $null

try {
    $backendProc = Start-Process -FilePath $UvicornExe `
        -ArgumentList "app.main:app", "--reload", "--host", "0.0.0.0", "--port", "8000" `
        -WorkingDirectory $BackendDir `
        -NoNewWindow `
        -PassThru

    $frontendProc = Start-Process -FilePath "npm.cmd" `
        -ArgumentList "run", "dev" `
        -WorkingDirectory $FrontendDir `
        -NoNewWindow `
        -PassThru

    while (-not $backendProc.HasExited -and -not $frontendProc.HasExited) {
        Start-Sleep -Milliseconds 500
    }
}
finally {
    Write-Host "`nStopping servers..." -ForegroundColor Yellow
    foreach ($proc in @($backendProc, $frontendProc)) {
        if ($proc -and -not $proc.HasExited) {
            # Kill full process tree (uvicorn --reload and vite spawn child processes)
            & taskkill /PID $proc.Id /T /F *> $null
        }
    }
    Write-Host "Stopped." -ForegroundColor Yellow
}
