# DRAFT - research code, results unreviewed.
import json
import platform
import subprocess
from importlib.metadata import version

HEADER = "DRAFT - research code, results unreviewed."

_PS = """
$c = Get-CimInstance Win32_Processor; $m = @(Get-CimInstance Win32_PhysicalMemory)
$o = Get-CimInstance Win32_OperatingSystem; $b = Get-CimInstance Win32_Battery
@{ cpu=$c.Name.Trim(); cores=$c.NumberOfCores; threads=$c.NumberOfLogicalProcessors
   ram_bytes=($m | Measure-Object Capacity -Sum).Sum; ram_modules=$m.Count
   ram_rated_mts=$m[0].Speed; ram_configured_mts=$m[0].ConfiguredClockSpeed
   ram_smbios_type=$m[0].SMBIOSMemoryType; ram_free_kib=$o.FreePhysicalMemory
   os="$($o.Caption) $($o.Version)"
   power_scheme="$(powercfg /getactivescheme)"; battery_status=$b.BatteryStatus } | ConvertTo-Json
"""


def specs():
    raw = subprocess.run(["powershell", "-NoProfile", "-Command", _PS], capture_output=True, text=True, check=True).stdout
    return json.loads(raw) | {
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "torch", "transformers", "tokenizers")},
    }
