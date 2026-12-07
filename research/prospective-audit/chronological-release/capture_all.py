"""Launch independent file captures when completed downloads and input receipts are available."""
import subprocess
import sys
import time
from archive import FILES,HERE,WORK,read,save


def run():
    jobs=[(f,n) for f in ("gpt2","qwen") for n in FILES[f]]
    results={}
    while len(results)<len(jobs):
        progress=False
        for fam,n in jobs:
            key=fam+"-"+n; folder=WORK/"capture"/key
            if key in results:continue
            if (folder/"complete.json").exists():
                results[key]={"status":"ok"};progress=True;continue
            if fam=="gpt2" and not (WORK/"tokenizers/gpt2-anchors.json").exists():continue
            if not (WORK/"weights"/(key+".gguf")).exists():continue
            folder.mkdir(parents=True,exist_ok=True)
            with (folder/"capture.log").open("ab") as log:
                r=subprocess.run([sys.executable,"-u",str(HERE/"capture_late.py"),fam,n],stdout=log,stderr=subprocess.STDOUT)
            results[key]=dict(status="ok" if r.returncode==0 else "failed",returncode=r.returncode)
            save(WORK/"capture-status.json",results)
            print(key,results[key],flush=True);progress=True
        if not progress:time.sleep(5)
    save(WORK/"capture-status.json",results)


if __name__=="__main__":run()
