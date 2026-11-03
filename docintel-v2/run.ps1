# Start DocIntel. Run from the folder that contains main.py:  .\run.ps1
Set-Location $PSScriptRoot
if (-not (Test-Path .\.venv\Scripts\Activate.ps1)) { Write-Host "No .venv found. Follow the setup steps in README.md first." -ForegroundColor Red; exit 1 }
.\.venv\Scripts\Activate.ps1
Write-Host "Starting DocIntel: open http://localhost:8000  (API docs: http://localhost:8000/docs)" -ForegroundColor Green
uvicorn main:app --port 8000
