# At the lab, last 15 minutes: copy everything the lab produced back to the USB drive.
#   powershell -ExecutionPolicy Bypass -File lab\copy_back.ps1 -Drive E:          (run from the aria_journal folder)
# Copies: cache\ (new transcripts, Tier B answers), results\ (bench, fine-tune logs), models_ft\*\adapter (LoRA weights,
# ~100-300 MB; checkpoints are skipped), lab\*.log. Nothing large.
param([Parameter(Mandatory = $true)][string]$Drive)
$root = Split-Path $PSScriptRoot -Parent
$dest = "$Drive\aria_lab_return\aria_journal"
robocopy "$root\cache" "$dest\cache" /E /R:2 /W:2 /NFL /NDL
robocopy "$root\results" "$dest\results" /E /R:2 /W:2 /NFL /NDL
robocopy "$root\lab" "$dest\lab" *.log *.json /R:2 /W:2 /NFL /NDL
Get-ChildItem "$root\models_ft" -Directory -ErrorAction SilentlyContinue | ForEach-Object {
    if (Test-Path "$($_.FullName)\adapter") { robocopy "$($_.FullName)\adapter" "$dest\models_ft\$($_.Name)\adapter" /E /R:2 /W:2 /NFL /NDL }
    # newest checkpoint too (LoRA: a few hundred MB), so an unfinished run can resume at the next session
    $ck = Get-ChildItem $_.FullName -Directory -Filter "checkpoint-*" | Sort-Object { [int]($_.Name -replace 'checkpoint-', '') } | Select-Object -Last 1
    if ($ck) { robocopy $ck.FullName "$dest\models_ft\$($_.Name)\$($ck.Name)" /E /R:2 /W:2 /NFL /NDL }
}
Write-Host "Copied to $dest. At home: tell Claude; it merges this into D:\voice rag\aria_journal."
