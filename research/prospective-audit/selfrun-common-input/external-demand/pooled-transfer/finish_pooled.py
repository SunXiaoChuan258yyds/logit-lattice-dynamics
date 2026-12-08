"""Publish compact transport receipts and run the independent survey reconstruction once all scores exist."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import subprocess
import sys
import time
from draw_panel import HERE,ROOT,NAMES,read,freeze,file_hash
from verify_pooled import verify

def invoke(script):
    subprocess.run([sys.executable,"-I","-S",str(HERE/script)],cwd=HERE,check=True)

def commit(message,files):
    paths=[(HERE/x).relative_to(ROOT).as_posix() for x in files]
    def git(*args):
        for _ in range(4):
            r=subprocess.run(["git",*args,"--",*paths],cwd=ROOT)
            if not r.returncode:return
            time.sleep(3)
        r.check_returncode()
    git("add")
    diff=subprocess.run(["git","diff","--cached","--quiet","--",*paths],cwd=ROOT)
    if diff.returncode==1:git("commit","-m",message)
    else:diff.check_returncode()

def main():
    while not (HERE/"source.json").exists():time.sleep(20)
    data=(HERE/"raw/transfers.ndjson").read_bytes();r=read(HERE/"source.json")
    assert sha256(data).hexdigest()==r["transfer_ledger_sha256"]
    path=HERE/"transfers.ndjson.gz"
    if path.exists():assert gzip.decompress(path.read_bytes())==data
    else:path.write_bytes(gzip.compress(data,mtime=0))
    commit("Seal the 256 losslessly retained transfer ranges and their request ledger",["source.json","transfers.ndjson.gz"])
    while not all((HERE/(n+".json")).exists() for n in NAMES):time.sleep(15)
    files=[x for n in NAMES for x in (n+".json",n+"-rows.json.gz")]
    commit("Seal native score fields and full-vector hashes from all three pooled candidates",files)
    invoke("pooled_results.py");invoke("render_pooled.py")
    freeze(HERE/"verification.json",verify())
    commit("Report and independently reproduce the fixed-file prospective transfer result",["results.json","RESULTS.md","verification.json"])
if __name__=="__main__":main()
