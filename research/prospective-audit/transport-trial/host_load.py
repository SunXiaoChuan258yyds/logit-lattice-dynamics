"""Optional Windows host-load log, separate from all timings and decisions."""
import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time


def counter(filetime):
    return (filetime.dwHighDateTime << 32) | filetime.dwLowDateTime


def snapshot(kernel, process):
    idle, system, user = (wintypes.FILETIME() for _ in range(3))
    if not kernel.GetSystemTimes(ctypes.byref(idle), ctypes.byref(system), ctypes.byref(user)):
        raise OSError("GetSystemTimes")
    fields = [wintypes.FILETIME() for _ in range(4)]
    if not kernel.GetProcessTimes(process, *(ctypes.byref(x) for x in fields)):
        raise OSError("GetProcessTimes")
    return counter(idle), counter(system) + counter(user), counter(fields[2]) + counter(fields[3])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pid", type=int)
    ap.add_argument("log", type=Path)
    args = ap.parse_args()
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = wintypes.HANDLE
    handle = kernel.OpenProcess(0x101000, False, args.pid)
    if not handle:
        raise OSError("OpenProcess")
    process = wintypes.HANDLE(handle)
    prev = snapshot(kernel, process)
    begin = time.perf_counter()
    try:
        with args.log.open("a", encoding="utf8") as f:
            while True:
                status = kernel.WaitForSingleObject(process, 15000)
                if status not in (0, 258):
                    raise OSError("WaitForSingleObject")
                now = time.perf_counter()
                cur = snapshot(kernel, process)
                idle, total, own = (b-a for a,b in zip(prev, cur))
                if total > 0:
                    row = dict(end_utc=datetime.now(timezone.utc).isoformat(), seconds=now-begin,
                               host_cpu_percent=100*(total-idle)/total,
                               trial_process_cpu_percent_of_host=100*own/total, logical_cpus=os.cpu_count())
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                if status == 0:
                    break
                prev, begin = cur, now
    finally:
        kernel.CloseHandle(process)


if __name__ == "__main__":
    main()
