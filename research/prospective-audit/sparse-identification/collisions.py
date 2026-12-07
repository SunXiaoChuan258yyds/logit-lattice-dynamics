"""Re-emit physical qeval alternatives from archived publisher logits, without new model inference."""
import argparse
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
sys.path[:0] = [str(STUDY), str(ROOT / "experiments")]
from market_score import certified_softmax
from released_readers import qeval
from sparse_replay import summarize

def sha(data):
    return hashlib.sha256(data).hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def bounded_score(z, prob, teacher_error, partition):
    # -E_p z + log partition is cross-entropy. Compare actions on exactly the same teacher.
    v = len(z)
    scale = max(1., float(np.abs(z).max()))
    assert v < 2**20 and teacher_error < 1e-8
    # Covers even a serial binary64 product/sum, discarded tiny teacher mass, and final subtraction.
    error = scale * (2*teacher_error + (4*v+8)*2**-52)
    point = float(np.sum(prob * z, dtype=np.float64))
    return [math.nextafter(partition[0] - point - error, -math.inf),
            math.nextafter(partition[1] - point + error, math.inf)]

def run(work, source):
    torch, api = qeval(source)
    def encode(z):
        pkt = api["topk_of"](torch.from_numpy(z.copy()).log_softmax(-1), 128)
        return (pkt.ids.numpy().astype("<i8").tobytes() + pkt.logprobs.numpy().astype("<f4").tobytes()
                + pkt.tail.numpy().astype("<f4").tobytes())

    registry=read(STUDY/"publisher-transfer/raw-index.json")["files"]
    def verified(rel):
        data=(work/rel).read_bytes()
        assert sha(data)==registry[rel]["sha256"], rel
        return data
    cases={}
    for family,corpus in itertools.product(("smol135","smol360","qwen05","lfm350"),("lambada","wiki")):
        folder=f"{family}/packets/{corpus}"
        meta=json.loads(verified(folder+"/meta.json"))
        packet=verified(folder+"/qeval.bin")
        names=meta["names"]; assert len(names)==3 and len(packet)==48*1540
        rows=[]
        for j,r in enumerate(meta["rows"]):
            def load(name):
                blob=verified(f"{family}/capture/{name}/{r['id']}.npy")
                ans=np.load(io.BytesIO(blob),allow_pickle=False)[0].copy()
                assert ans.dtype.str=="<f4" and np.isfinite(ans).all()
                return ans
            z=load(family+"-teacher")
            orig=packet[1540*j:1540*(j+1)]
            assert encode(z)==orig
            ids=np.frombuffer(orig,dtype="<i8",count=128)
            tail=np.flatnonzero(z<np.min(z[ids]))
            src=tail[np.argsort(z[tail],kind="stable")]
            p,err,_=certified_softmax(z)
            cand=[load(n).astype(np.float64) for n in names]
            norms=[certified_softmax(v)[2] for v in cand]
            worlds=[]
            for a,b in itertools.permutations(range(3),2):
                d=cand[b]-cand[a]
                dst=tail[np.argsort(d[tail],kind="stable")]
                best=float(np.sum(p*d))
                chosen=-1
                best_p=p
                hits=0
                best_z=z
                for shift in (0,1,2,4,8,16):
                    dest=np.roll(dst,shift)
                    alt=z.copy(); alt[dest]=z[src]
                    if encode(alt)!=orig:
                        continue
                    hits+=1
                    pp=p.copy(); pp[dest]=p[src]
                    effect=float(np.sum(pp*d))
                    if effect>best:
                        chosen,best,best_p,best_z=shift,effect,pp,alt
                costs=[bounded_score(v,best_p,err,part) for v,part in zip(cand,norms)]
                worlds.append(dict(pair=[a,b],shift=chosen,hits=hits,sha256=sha(best_z.tobytes()),costs=costs))
            rows.append(dict(id=r["id"],packet_sha256=sha(orig),worlds=worlds))
        cases[family+"/"+corpus]=dict(names=names,observed_packet_sha256=sha(packet),rows=rows)
        print(family,corpus,flush=True)
    return dict(qeval_sha256=sha(source.read_bytes()),torch=torch.__version__,numpy=np.__version__,cases=cases)

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--qeval-source",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    result=run(args.work,args.qeval_source)
    result["summary"]=summarize(result["cases"])
    data=(json.dumps(result,separators=(",",":"),allow_nan=False)+"\n").encode()
    if args.out.exists() and args.out.read_bytes()!=data:raise ValueError("A different result already exists")
    args.out.write_bytes(data)
    print(json.dumps(result["summary"],indent=2))
