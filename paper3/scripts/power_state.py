"""Read-only check of the Windows power state, logged next to every timing."""
import subprocess

OVERLAYS = {"ded574b5-45a0-4f42-8737-46345c09c238": "best_performance",
            "00000000-0000-0000-0000-000000000000": "balanced",
            "961cc777-2547-4f9d-8174-7d86181b8a7a": "best_power_efficiency"}


def power_state():
    # % Processor Performance > 100 means turbo; well below 100 under load means
    # the CPU is throttling (seen at 67.7% before the fan profile was changed).
    ps = ("$b=(Get-CimInstance Win32_Battery).BatteryStatus; "
          "$o=(Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Power\\User\\PowerSchemes')"
          ".ActiveOverlayAcPowerScheme; "
          "$p=(Get-Counter '\\Processor Information(_Total)\\% Processor Performance' -SampleInterval 2 "
          "-MaxSamples 2).CounterSamples | Measure-Object CookedValue -Average; "
          "\"$b|$o|$([math]::Round($p.Average,1))\"")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=60).stdout.strip()
        b, o, perf = out.split("|")
        return {"on_ac": b.strip() == "2", "ac_power_mode": OVERLAYS.get(o.strip(), o.strip()),
                "cpu_perf_pct": float(perf)}
    except Exception as exc:
        return {"on_ac": None, "ac_power_mode": f"unknown ({exc})", "cpu_perf_pct": None}
