"""Replay archive 1.1 using local public ranges and v1 artifacts; no model forward."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from cli import two_cpus
from fixture import HERE, RAW, ROOT


def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for part in iter(lambda:f.read(1<<20),b""):
            h.update(part)
    return h.hexdigest()


def run():
    two_cpus()
    app=HERE/"native-archive.pyz"
    previous=json.loads((HERE/"cli-check.json").read_bytes())
    v1=json.loads((HERE/"portable-check.json").read_bytes())["tool_sha256"]
    old=ROOT.parent/"native-archive-validation"
    r=json.loads((HERE.parent/"cross-evaluator/ranges.json").read_bytes())
    maxima=[]
    for s in r["segments"]:
        blob=(RAW/"ranges"/s["file"]).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==s["sha256"]
        words=np.frombuffer(blob,"<u2").reshape(s["stop"]-s["first"],r["row_bytes"]//2)
        headers=words[:,:4].copy().view("<f4").astype(float)
        highest=words[:,4:4+r["vocabulary"]].max(axis=1).astype(float)
        maxima.extend((headers[:,0]*highest+headers[:,1]).astype("<f4").tolist())
    assert len(maxima)==443 and min(maxima)>-16.
    def call(*args):
        result=subprocess.check_output([sys.executable,"-I",str(app),*map(str,args)])
        return json.loads(result)
    with tempfile.TemporaryDirectory(prefix="native-archive-v11-") as td:
        d=Path(td)
        original=call("restore",old/"lossless.nka",d/"source.native")
        packed=call("pack",d/"source.native",d/"effective.nka")
        (d/"source.native").unlink()
        restored=call("restore",d/"effective.nka",d/"effective.native")
        assert original["native_sha256"]==packed["native_sha256"]
        for key in ("native_sha256","archive_sha256","restored_sha256","archive_bytes","native_bytes"):
            assert packed[key]==restored[key]==previous["framing"]["effective"][key]
        assert digest(d/"effective.nka")==packed["archive_sha256"]
        assert digest(d/"effective.native")==packed["restored_sha256"]
    report=dict(former_tool_sha256=v1,current_tool_sha256=digest(app),wire="NKARCH1",original_cli_runs_by_version={"1.0":2,"1.1":0},
                public_rows_checked=len(maxima),smallest_public_surrogate_maximum=min(maxima),
                all_public_rows_unchanged_by_new_branch=True,public_complete_chunk=147,
                physical_repack_and_restore=restored)
    print(json.dumps(report))
    if "--save" in sys.argv:
        (HERE/"public-v11.json").write_bytes((json.dumps(report,indent=2,sort_keys=True)+"\n").encode())


if __name__=="__main__":
    run()
