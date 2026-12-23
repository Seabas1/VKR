# Создание окружения проекта с нуля.
# Запуск:  .\scripts\setup_env.ps1
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$py311 = "C:\Users\Егор\AppData\Local\Programs\Python\Python311\python.exe"
if (-not (Test-Path $py311)) { throw "Python 3.11 не найден: $py311" }

$utf8 = New-Object System.Text.UTF8Encoding($false)
$env:TMP = "D:\Диплом\_piptmp"
$env:TEMP = $env:TMP
$env:PIP_CACHE_DIR = "D:\Диплом\_pipcache"
New-Item -ItemType Directory -Force -Path $env:TMP, $env:PIP_CACHE_DIR | Out-Null

Write-Host "[1/5] Создание .venv (Python 3.11)" -ForegroundColor Cyan
& $py311 -m venv "$root\.venv"
$py = "$root\.venv\Scripts\python.exe"

Write-Host "[2/5] Обновление pip" -ForegroundColor Cyan
& $py -m pip install --upgrade pip setuptools wheel

Write-Host "[3/5] PyTorch с CUDA 12.4 (около 2.5 ГБ)" -ForegroundColor Cyan
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

Write-Host "[4/5] Остальные зависимости" -ForegroundColor Cyan
& $py -m pip install -r "$root\requirements.txt"

Write-Host "[5/5] Обёртка для команды pipeline" -ForegroundColor Cyan
# ВНИМАНИЕ: `pip install -e .` в этом окружении зависает на этапе сборки
# (причина не локализована). Пакет уже импортируется из src, поэтому вместо
# установки создаём .bat-обёртку и .pth-файл — это детерминированно и мгновенно.
$sitePackages = & $py -c "import site; print(site.getsitepackages()[0])"
[System.IO.File]::WriteAllText(
    (Join-Path $sitePackages 'pipeline_src.pth'),
    (Join-Path $root 'src'),
    (New-Object System.Text.UTF8Encoding($false))
)
$bat = "@echo off`r`n`"%~dp0python.exe`" -m pipeline %*`r`n"
[System.IO.File]::WriteAllText(
    (Join-Path $root '.venv\Scripts\pipeline.bat'),
    $bat,
    (New-Object System.Text.ASCIIEncoding)
)

Write-Host "`nГотово. Проверка:" -ForegroundColor Green
& $py -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"
& $py -c "import pipeline; print('pipeline', pipeline.__version__)"