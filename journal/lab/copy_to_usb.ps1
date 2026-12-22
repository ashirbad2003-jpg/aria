# Copy the lab kit to a USB drive / external disk / any folder (run on the laptop once the downloads are verified).
#   powershell -ExecutionPolicy Bypass -File "D:\voice rag\aria_journal\lab\copy_to_usb.ps1" -Drive E:
#   powershell -ExecutionPolicy Bypass -File "D:\voice rag\aria_journal\lab\copy_to_usb.ps1" -Dest "F:\backup"
# Needs ~34 GB free; a USB drive must be exFAT or NTFS (FAT32 cannot hold files over 4 GB).
# robocopy resumes and skips files already copied, so it is safe to run again.
param([string]$Drive, [string]$Dest, [switch]$AllCorpora)
if (-not $Dest) {
    if (-not $Drive) { Write-Host "Give -Drive E: or -Dest <folder>"; exit 1 }
    $Dest = "$($Drive.TrimEnd('\'))\aria_lab"
} else { $Dest = "$Dest\aria_lab" }
New-Item -ItemType Directory -Force $Dest | Out-Null
$free = (Get-Item $Dest).PSDrive.Free / 1GB
Write-Host ("free at {0}: {1:N1} GB" -f $Dest, $free)
if ($free -lt 34) { Write-Host "Not enough space (need ~34 GB)."; exit 1 }
$fs = (Get-Volume -FilePath $Dest -ErrorAction SilentlyContinue).FileSystem
if ($fs -eq "FAT32") { Write-Host "This drive is FAT32: files over 4 GB will fail. Reformat as exFAT or NTFS."; exit 1 }
robocopy "D:\voice rag\aria_journal" "$Dest\aria_journal" /E /XD .venv .venv_lab __pycache__ models_ft /R:2 /W:2 /NFL /NDL
robocopy "D:\voice rag\models" "$Dest\models" /E /XD .cache /XF *.log *.err /R:2 /W:2 /NFL /NDL
robocopy "D:\voice rag\datasets\slurp" "$Dest\datasets\slurp" /E /R:2 /W:2 /NFL /NDL
if ($AllCorpora) {   # only if the lab has hours to spare: STOP test audio, Timers, Svarah (another ~12 GB)
    foreach ($c in @("stop", "timers", "svarah")) {
        if (Test-Path "D:\voice rag\datasets\$c") { robocopy "D:\voice rag\datasets\$c" "$Dest\datasets\$c" /E /R:2 /W:2 /NFL /NDL }
    }
}
Write-Host "Kit copied to $Dest. At the lab: copy it to a local disk (e.g. C:\aria_lab) and follow aria_journal\lab\RUNBOOK.md"
