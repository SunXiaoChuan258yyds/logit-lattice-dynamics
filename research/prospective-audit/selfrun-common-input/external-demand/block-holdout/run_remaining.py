"""Resume the sealed experiment without starting or repeating any model forward."""
import subprocess
import sys
import time
from plan import HERE,RAW,ROOT,NAMES

def run(cmd):
    result=subprocess.run(cmd,cwd=HERE)
    if result.returncode:raise RuntimeError(f"Failed with exit code {result.returncode}: {cmd}")

def ensure_receipt(path,script):
    if not (HERE/path).exists():
        run([sys.executable,"-B",script])

def commit(message,files):
    paths=[(HERE/name).relative_to(ROOT).as_posix() for name in files]
    for attempt in range(5):
        add=subprocess.run(["git","add","--",*paths],cwd=ROOT)
        if add.returncode==0:break
        time.sleep(5)
    add.check_returncode()
    diff=subprocess.run(["git","diff","--cached","--quiet","--",*paths],cwd=ROOT)
    if diff.returncode==1:
        for attempt in range(5):
            out=subprocess.run(["git","commit","-m",message,"--",*paths],cwd=ROOT)
            if out.returncode==0:break
            time.sleep(5)
        out.check_returncode()
    else:diff.check_returncode()

def main():
    while not all((HERE/"forwards"/(name+".json")).is_file() for name in NAMES):
        time.sleep(15)
    if not (HERE/"weight.json").exists():raise RuntimeError("Full i1 weight receipt missing")
    commit("Bind the eight real candidate forwards on sixteen previously withheld blocks",["forwards","weight.json"])
    ensure_receipt("predictions.json","predict.py")
    commit("Lock sixty-four prospective block choices and their simultaneous confidence intervals",["predictions.json"])
    ensure_receipt("reveal.json","native_reveal.py")
    ensure_receipt("results.json","analyze.py")
    commit("Reveal the held-out native row scores and all registered local selection policies",["reveal.json","results.json","native-fields.f64.gz"])
    ensure_receipt("timing.json","block_benchmark.py")
    commit("Measure actual count and literal services in two historical replay sessions",["timing.json"])
    print("Pipeline complete.",flush=True)
if __name__=="__main__":main()
