"""Run the released CLI on one reconstructed fixture; limit the entire process to two logical CPUs."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import time

from fixture import HERE, ROOT


def two_cpus():
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = ctypes.c_void_p(-1)
    mask, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not api.GetProcessAffinityMask(handle,ctypes.byref(mask),ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())
    cpus = [i for i in range(mask.value.bit_length()) if mask.value & (1 << i)][-2:]
    if not api.SetProcessAffinityMask(handle,ctypes.c_size_t(sum(1<<i for i in cpus))):
        raise ctypes.WinError(ctypes.get_last_error())
    return cpus


def run(name, work):
    cpus = two_cpus()
    raw = ROOT.parent / "public-bpw-replay"
    weight = raw / "weights" / "017c00267458fc28614ec6b783e8e901f64e01b75bcb307fae658a9e1e4bd5be.gguf"
    exe = ROOT.parent / "native-cache" / "bin" / "llama-perplexity.exe"
    rowfile = work / (name + ".native")
    if not rowfile.is_file() or not weight.is_file():
        raise ValueError("Missing reconstructed fixture or verified model")
    # Relative ASCII arguments also work with the published binary's narrow file API on Windows.
    args = [os.path.relpath(exe, work), "-m", os.path.relpath(weight, work), "-c", "768",
            "-b", "768", "-ub", "64", "-np", "1", "-t", "2", "-tb", "2", "-ngl", "0",
            "--no-warmup", "--log-colors", "off", "--kl-divergence", "--kl-divergence-base", rowfile.name]
    log = work / (name + ".cli.log")
    start = time.perf_counter()
    with log.open("wb") as out:
        result = subprocess.run(args, cwd=work, stdout=out, stderr=subprocess.STDOUT)
    receipt = dict(args=args,returncode=result.returncode,wall_s=time.perf_counter()-start,
                   process_affinity=cpus,log=log.name)
    (work/(name+".invocation.json")).write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print(json.dumps(receipt),flush=True)
    if result.returncode or "Mean PPL(base)" not in log.read_text(encoding="utf8",errors="replace"):
        raise RuntimeError("Released CLI did not emit a completed comparison")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name",choices=("chunk147","restored"))
    parser.add_argument("--work",type=Path,default=ROOT.parent/"native-archive-validation")
    args=parser.parse_args()
    run(args.name,args.work.resolve())
