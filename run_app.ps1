# 中文路径下勿直接调 streamlit.exe（launcher 会把路径变成 ????）
# 一律：python -m streamlit
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "缺少 .venv，正在创建并安装依赖..."
    py -3.13 -m venv .venv
    & $py -m pip install -r requirements.txt
}
& $py -m streamlit run app.py @args
