# Lab day, step 1: Python environment with GPU PyTorch (Windows lab PC). ~10-20 min, needs internet (pip).
#   powershell -ExecutionPolicy Bypass -File lab\setup_lab.ps1          (run from the aria_journal folder)
# Creates .venv_lab inside the aria_journal folder, installs CUDA torch + lab\requirements_lab.txt, then checks the GPU.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
Write-Host "== GPU (nvidia-smi)"
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($null -eq $smi) { Write-Host "nvidia-smi not found: no NVIDIA driver on this PC. Stop and tell Claude."; exit 1 }
$smiOut = & nvidia-smi
$smiOut | Select-Object -First 12 | ForEach-Object { Write-Host $_ }
$cudaLine = ($smiOut | Select-String "CUDA Version:\s*([0-9]+)\.([0-9]+)").Matches
$cudaMajor = 12; $cudaMinor = 1
if ($cudaLine.Count -gt 0) { $cudaMajor = [int]$cudaLine[0].Groups[1].Value; $cudaMinor = [int]$cudaLine[0].Groups[2].Value }
Write-Host "driver supports CUDA $cudaMajor.$cudaMinor"

Write-Host "== Python"
$py = $null
foreach ($cand in @("py -3.11", "py -3.12", "py -3.10", "python")) {
    try {
        $v = & cmd /c "$cand --version 2>&1"
        if ($v -match "Python 3\.(10|11|12)") { $py = $cand; Write-Host "using $cand ($v)"; break }
    } catch {}
}
if ($null -eq $py) { Write-Host "Python 3.10-3.12 not found. Install it (python.org, 'install for me only' needs no admin) and re-run."; exit 1 }
if (-not (Test-Path "$root\.venv_lab")) { & cmd /c "$py -m venv `"$root\.venv_lab`"" }
$vpy = "$root\.venv_lab\Scripts\python.exe"
& $vpy -m pip install --upgrade pip

# CUDA build of torch matching the driver (newest that the driver supports)
$idx = "cu118"
if ($cudaMajor -ge 13 -or ($cudaMajor -eq 12 -and $cudaMinor -ge 8)) { $idx = "cu128" }
elseif ($cudaMajor -eq 12 -and $cudaMinor -ge 6) { $idx = "cu126" }
elseif ($cudaMajor -eq 12 -and $cudaMinor -ge 4) { $idx = "cu124" }
elseif ($cudaMajor -eq 12) { $idx = "cu121" }
Write-Host "== torch ($idx)"
& $vpy -m pip install torch --index-url "https://download.pytorch.org/whl/$idx"
Write-Host "== other packages"
& $vpy -m pip install -r "$root\lab\requirements_lab.txt"

Write-Host "== check"
& $vpy -c "import torch, ctranslate2, bitsandbytes, transformers, peft, faster_whisper; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-', '| ctranslate2 GPUs', ctranslate2.get_cuda_device_count(), '| transformers', transformers.__version__, '| peft', peft.__version__)"
Write-Host "Setup done. Next: $vpy scripts\lab_bench.py --models-dir <models folder> --audio-to <datasets folder>"
