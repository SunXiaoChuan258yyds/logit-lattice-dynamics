"""Compare against all five earlier named-tensor objects from the pre-existing private archive."""
import argparse
from pathlib import Path
import shutil
import tempfile
import zipfile

from archive import AUDIT,WORK,read,save,sha
import audit_weights

def extract(archive):
    items=read(AUDIT/"qwen-stress/inputs.json")["models"]
    out={}
    with zipfile.ZipFile(archive) as z,tempfile.TemporaryDirectory(prefix="qwen-earlier-") as tmp:
        f=Path(tmp)/"old.gguf"
        for key,item in items.items():
            if key=="teacher" or key=="control":continue
            entry="04-本轮可离线权重/"+key+"/"+item["upstream_filename"]
            if entry not in z.namelist():
                hits=[n for n in z.namelist() if n.endswith("/"+key+"/"+item["upstream_filename"])]
                assert len(hits)==1
                entry=hits[0]
            with z.open(entry) as source,f.open("wb") as target:shutil.copyfileobj(source,target,4<<20)
            assert f.stat().st_size==item["bytes"] and sha(f)==item["sha256"]
            sig,table,meta=audit_weights.inspect(f)
            out[key]=dict(zip_entry=entry,sha256=item["sha256"],bytes=item["bytes"],signature=sig,
                         named_tensors={k:v["sha256"] for k,v in table.items()})
            print(key,len(table),flush=True)
    assert len(out)==5
    save(WORK/"earlier-identity.json",out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--zip",required=True,type=Path);extract(p.parse_args().zip)
