"""Offline replay of the public-head decisions, hard enclosures and acquisition costs."""
from fractions import Fraction
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import struct

HERE=Path(__file__).resolve().parent
TRANSFER=HERE.parent/"publisher-transfer"
HEADER=struct.Struct("<4sIII32s32s")

def read(p):
    return json.loads(p.read_bytes())

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verify():
    src=read(TRANSFER/"inputs.json")
    truth=read(TRANSFER/"results.json")["scope_truth"]
    print("family corpus certificate dense upper/gamma row_B warm_B cold_matrix_B cold_gguf_B")
    complete=issued=bad=0
    for fam in src["base_models"]:
        pred=read(HERE/"receipts"/(fam+"-predictions.json"))
        w=read(HERE/"receipts"/(fam+"-writer.json"))
        assert pred["manifest"]==digest(TRANSFER/"inputs.json") and pred["codec"]==digest(HERE/"codec.py")
        assert pred["reader"]==digest(HERE/"run.py")
        mat=w["matrix"]; vocab,d=mat["shape"]
        for corpus,start in [("lambada",0),("wiki",48)]:
            ar=pred["scopes"][corpus];wr=w["scopes"][corpus];t=truth[fam+"/"+corpus]
            p=HERE/"packets"/(fam+"-"+corpus+".bin"); data=p.read_bytes()
            side=p.with_suffix(".sha256")
            assert digest(p)==side.read_text("ascii").strip()==ar["packet_sha256"]==wr["packet_sha256"]
            magic,n,v,width,head,bind=HEADER.unpack_from(data)
            ids=[r["index"] for r in src["dataset"]["documents"][start:start+48]]
            wanted=hashlib.sha256(json.dumps([pred["manifest"],fam,ids]).encode()).hexdigest()
            assert (magic,n,v,width,head.hex(),bind.hex())==(b"PH01",48,vocab,d,mat["sha256"],wanted)
            stride=2*d+4; assert len(data)==HEADER.size+n*stride==ar["bytes"]
            cert_r=[struct.unpack_from("<f",data,HEADER.size+i*stride+2*d)[0] for i in range(n)]
            assert cert_r==wr["per_row_radii"]
            means={k:math.fsum(v)/len(v) for k,v in t["row_kl"].items()}
            winner=min(means,key=lambda k:(means[k],k))
            upper=dict.fromkeys(means,0.)
            for names,(lo,hi) in ar["bounds"].items():
                a,b=names.split("/")
                q="/".join(sorted((a,b)));l,h=t["bounds"][q]
                if a>b:l,h=-h,-l
                assert lo<=l<=means[a]-means[b]<=h<=hi, (fam,corpus,a,b)
                upper[a]=max(upper[a],hi);upper[b]=max(upper[b],-lo)
            assert upper==ar["regret_upper"]
            good=[k for k,x in upper.items() if Fraction.from_float(x)<=Fraction(1,10000)]
            center=min(ar["centers"],key=lambda k:(ar["centers"][k],k))
            pick=center if center in good else min(good,key=lambda k:(upper[k],k),default=None)
            assert ar["pick"]==pick
            complete+=1;issued+=int(bool(pick))
            bad+=int(bool(pick) and means[pick]-means[winner]>1e-4)
            warm=len(data)+side.stat().st_size
            print(fam,corpus,pick or "abstain",winner,round(upper[center]/.0001,3),
                  stride,warm,warm+mat["bytes"],warm+w["full_gguf_bytes"])
    assert complete==8 and bad==0
    print(f"Primary releases {issued}/{complete}, erroneous releases {bad}, predicted at least 6: {issued>=6}.")

if __name__=="__main__":verify()
