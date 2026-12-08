"""Overlap public downloads and local inference; run one verified candidate at a time."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

from acquire import HERE, RAW, PAIRS, load


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--wait",action="store_true",help="wait for a downloader that is currently running")
    parser.add_argument("--rerun", action="store_true", help="regenerate and verify even when a committed receipt exists")
    args=parser.parse_args()
    objs=load(HERE/"objects.json")["objects"]
    pending=[name for group in PAIRS for name in group if args.rerun or not (HERE/"scores"/(name+".json")).exists() or not (RAW/"candidate-rows"/name).is_dir()]
    while pending:
        ready=next((n for n in pending if (RAW/"weights"/(objs[n]["sha256"]+".gguf")).is_file()),None)
        if ready is None:
            if not args.wait:
                raise FileNotFoundError("Fetch the pinned weights with weights.py, or use --wait during an active download")
            time.sleep(12)
            continue
        pending.remove(ready)
        for script,mode in [("forward.py","forwards"),("reveal.py","scores")]:
            if not args.rerun and (HERE/mode/(ready+".json")).is_file() and (RAW/"candidate-rows"/ready).is_dir():
                continue
            target=RAW/"logs"/(ready+"-"+mode+".log")
            target.parent.mkdir(exist_ok=True,parents=True)
            print("Starting",ready,mode,flush=True)
            with target.open("ab") as out:
                subprocess.run([sys.executable,"-B","-u",str(HERE/script),ready],stdout=out,stderr=subprocess.STDOUT,check=True,
                               creationflags=getattr(subprocess,"BELOW_NORMAL_PRIORITY_CLASS",0))
            print("Verified",ready,mode,flush=True)
