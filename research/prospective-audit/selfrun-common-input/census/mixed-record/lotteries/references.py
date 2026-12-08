"""Bind the post-lock QA and compatible-world cross-entropy references to the recorded logits."""
from collections import defaultdict
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
MIX=HERE.parent
STUDY=MIX.parents[1]
SC=HERE.parents[1]/"qeval-certificate"
sys.path.insert(0,str(MIX))
from audit_mixed import ROOT, qa_lock, reference_weights, reference_scores
from mixed_record import r
import numpy as np

LOCK="1eb95aef504300402142de7ff2e220501d665296"
WORK=ROOT.parent/"selfrun-common-input"


def checked_array(path, sha):
    assert r.digest(path)==sha
    return np.load(path, mmap_mode="r",allow_pickle=False)


def scores(z, candidates, i):
    y,lo,hi,sl,sh=reference_weights(z)
    p=np.exp(y); p/=p.sum()
    result={}
    for name,arr in candidates.items():
        iv,point=reference_scores(arr[i],p,lo,hi,sl,sh)
        assert iv[0]<=point<=iv[1]
        result[name]=[point,*iv]
    return result


def qa():
    qa_lock(LOCK)
    seal=r.read(STUDY/"publisher-qa/forecasts.json")["families"]
    output={}
    for f,meta in seal.items():
        base=ROOT.parent/"publisher-qa"/f
        assert r.digest(base/"rows.json")==meta["rows_sha256"]
        assert r.digest(base/"row-forecasts.json")==meta["row_forecasts_sha256"]
        assert r.digest(base/"packets/packets.json")==meta["packets_sha256"]
        certs=r.read(base/"row-forecasts.json")
        packet=r.read(base/"packets/packets.json")
        teacher=checked_array(base/"teacher.npy",packet["teacher_sha256"])
        candidates={a:checked_array(base/(a+".npy"),h) for a,h in meta["candidate_sha256"].items()}
        items={}
        for i,z in enumerate(teacher):
            key=certs["4"][i]["id"]
            assert key==certs["8"][i]["id"]==r.read(base/"rows.json")["rows"][i]["doc"]
            items[key]={"ce":scores(z,candidates,i),"bits":{b:certs[b][i] for b in ("4","8")}}
        output[f]={"titles":items,"row_forecasts_sha256":meta["row_forecasts_sha256"]}
    return output


def adverse_worlds():
    meta=r.read(SC/"witness-summary.json")["families"]["smol135"]
    positives=meta["tests"]["designed/4"]["positive_menus"]
    assert r.digest(SC/"witness-smol135.json")==meta["artifact_sha256"]
    src=r.read(SC/"witness-smol135.json")
    h=src["header"]["units"]["designed"]
    folder=WORK/"smol135"
    teacher=checked_array(folder/"teacher.npy",h["teacher_sha256"])
    assert r.digest(folder/"packets/packets.json")==h["manifest_sha256"]
    assert r.digest(folder/"rows.json")==h["rows_sha256"]
    files=r.read(folder/"packets/packets.json")["docs"]
    receipt=r.read(SC/"witness-positive-replay.json")["smol135/designed/4"]
    assert receipt["documents_rewritten_equal"]==96 and receipt["distinct_worlds"]==8
    names=sorted({a for k in positives for a in k.split("/")})
    arrays={a:checked_array(WORK/"census/smol135"/(a+".npy"),h["candidate_sha256"][a]) for a in names}
    all_scores={}
    for source,world in receipt["source_identity"].items():
        if world in all_scores:
            continue
        rec=src["directions"].get("designed/4/"+source)
        recipe=rec["recipe"] if rec else "."*24
        digest=hashlib.sha256()
        rows=[]
        for j,z0 in enumerate(teacher):
            z=z0.copy()
            if recipe[j]!=".":
                doc=f"doc{j//2+1:02d}"
                path=folder/"packets"/(doc+".q4")
                info=files[doc]["topk"]["4"]
                assert r.digest(path)==info["sha256"]
                k=info["k"]
                ids=np.frombuffer(path.read_bytes(),"<i8",k,44+(j%2)*(12*k+4))
                tail=np.flatnonzero(z<z[ids].min())
                a,b=source.split("/")
                d=arrays[b][j].astype(float)-arrays[a][j].astype(float)
                perm=tail[np.argsort(d[tail],kind="stable")]
                z[np.roll(perm,(0,1,16)[int(recipe[j])])]=z[tail[np.argsort(z[tail],kind="stable")]]
            digest.update(z.tobytes())
            rows.append(scores(z,arrays,j))
        assert (world=="original" and recipe=="."*24) or world==digest.hexdigest()==rec["world_sha256"]
        # Per-row outward cross-entropy endpoints yield an exact averaged lower regret.
        all_scores[world]={a:[str(sum(F(x[a][k]) for x in rows)/len(rows)) for k in (1,2)] for a in names}
    return {"menus":positives,"cost_bounds":all_scores}


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Run without -O")
    result={"lock":LOCK,"qa":qa(),"worlds":adverse_worlds()}
    path=HERE/"postlock.json"
    body=(json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
    if path.exists():assert path.read_bytes()==body
    else:path.write_bytes(body)
    print("Portable data SHA256",r.digest(path))

