# Start FastAPI backend and Streamlit frontend together on Windows
$ErrorActionPreference = "Stop"

Write-Host "Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$backend = Start-Process -FilePath "python" -ArgumentList "-m", "uvicorn", "app.backend:app", "--host", "127.0.0.1", "--port", "8000" -PassThru

try {
    Start-Sleep -Seconds 2
    Write-Host "Starting Streamlit frontend on http://127.0.0.1:8501 ..." -ForegroundColor Green
    python -m streamlit run app/frontend.py --server.port 8501
}
finally {
    if ($backend -and !$backend.HasExited) {
        Stop-Process -Id $backend.Id -Force
    }
}
