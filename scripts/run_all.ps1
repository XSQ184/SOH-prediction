# SOH 项目一键复现（Windows PowerShell）
# 运行环境：conda env batteryml（Python 3.12）
# 用法：powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 [-Python <python.exe>]
# 注意：最后一步会评估 test；只在最终复现/交付时运行，不要用它反复调参。

param([string]$Python = "")

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
if (-not $Python) {
    $default = "D:\anaconda3\envs\batteryml\python.exe"
    if (Test-Path $default) { $Python = $default } else { $Python = "python" }
}
$PY = $Python

Write-Host "== 1/8 feature extraction =="
if (-not (Test-Path "outputs\features.csv")) {
    & $PY src\features\hi_extract.py --workers 4 `
        --out outputs\features.csv `
        --summary-out outputs\logs\hi_extract_summary.json
} else {
    Write-Host "outputs\features.csv exists, skip."
}

Write-Host "== 2/8 Ridge/RF baseline + ablation (about 15-20 min) =="
& $PY src\models\baseline.py --fixed-rf --n-estimators 300 --seeds 42,43,44 --ablation

Write-Host "== 3/8 final test (once) =="
& $PY src\models\final_eval.py --eval-test --n-estimators 300

Write-Host "== 4/8 export ablation + config =="
& $PY src\models\ablation_export.py
& $PY src\models\record_config.py

Write-Host "== 5/8 consolidate predictions/metrics =="
& $PY src\models\consolidate_results.py

Write-Host "== 6/8 figures =="
& $PY src\eda\ppt84_figures.py
& $PY src\eda\failure_analysis.py

Write-Host "== 7/8 EDA =="
& $PY src\eda\eda_analysis.py
& $PY -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks\01_eda.ipynb

Write-Host "== 8/8 checks =="
& $PY scripts\check_deliverables.py

Write-Host "DONE. See outputs/, notebooks/01_eda.ipynb, README.md"
