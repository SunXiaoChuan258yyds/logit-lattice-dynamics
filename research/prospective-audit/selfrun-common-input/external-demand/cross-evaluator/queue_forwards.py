"""Overlap public downloads and local inference; run one verified candidate at a time."""
import os
from pathlib import Path
import subprocess
import sys
import time

from acquire import HERE, RAW, PAIRS, load


if __name__=="__main__":
    objs=load(HERE/"objects.json")["objects"]
    pending=[name for group in PAIRS for name in group if not (HERE/"scores"/(name+".json")).exists()]
    while pending:
        ready=next((n for n in pending if (RAW/"weights"/(objs[n]["sha256"]+".gguf")).is_file()),None)
        if ready is None:
            time.sleep(12)
            continue
        pending.remove(ready)
        for script,mode in [("forward.py","forwards"),("reveal.py","scores")]:
            if (HERE/mode/(ready+".json")).is_file():
                continue
            target=RAW/"logs"/(ready+"-"+mode+".log")
            target.parent.mkdir(exist_ok=True,parents=True)
            print("Starting",ready,mode,flush=True)
            with target.open("ab") as out:
                subprocess.run([sys.executable,"-B","-u",str(HERE/script),ready],stdout=out,stderr=subprocess.STDOUT,check=True)
            print("Verified",ready,mode,flush=True)
