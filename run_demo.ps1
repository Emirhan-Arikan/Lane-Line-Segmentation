Set-Location $PSScriptRoot
$candidates = @(
    "$PSScriptRoot\.venv\Scripts\python.exe",
    "$PSScriptRoot\..\.venv\Scripts\python.exe"
)
$pyExe = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $pyExe) { $pyExe = "python" }
& $pyExe -m streamlit run "$PSScriptRoot\app.py"
