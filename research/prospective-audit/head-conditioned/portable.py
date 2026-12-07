"""Recompute the four held-out dense rows and the table from small archived records, without external model weights."""
import hashlib
import io
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def read(name):return json.loads((HERE/(name+".json")).read_bytes())
def key(row):return row["bits"],row["document"],tuple(row["pair"])
def logp(z):
    shifted=z-z.max()
    return shifted-np.log(np.sum(np.exp(shifted)))
def material(bounds):return bounds[0]>.0001 or bounds[1]<-.0001
def check(path,digest):
    b=path.read_bytes()
    assert hashlib.sha256(b).hexdigest()==digest,path
    return b

def main():
    locked=read("predictions");disclosed=read("outcomes")
    check(HERE/"predictions.json",disclosed["frozen_predictions"])
    pred={key(r):r for r in locked["rows"]}
    both={key(r):r["bounds"] for r in read("both-headers")["rows"]}
    sets={b:[set() for _ in range(3)] for b in (4,6,8)}
    log_rows={}
    for model,entry in (read("teacher-packets")["models"]|read("candidate-rows")["models"]).items():
        for r in entry["rows"]:
            buf=check(HERE/"data"/r["row"],r["row_sha256"])
            log_rows[r["document"],model]=logp(np.load(io.BytesIO(buf),allow_pickle=False).astype(float).reshape(-1))
            for pkg in r.get("bits",{}).values():
                data=check(HERE/"data"/pkg["file"],pkg["paid_sha256"])
                assert hashlib.sha256(data[:-4]).hexdigest()==pkg["native_sha256"]
    assert len(log_rows)==16 and len(pred)==len(both)==len(disclosed["decisions"])==36
    for r in disclosed["decisions"]:
        k=key(r);bits,doc,(a,b)=k
        delta=float(np.sum(np.exp(log_rows[doc,"teacher"])*(log_rows[doc,b]-log_rows[doc,a])))
        assert abs(delta)>.0001 and r["paid"]==pred[k]["paid_bounds"]
        for interval in (r["dense"],r["paid"],r["registered_native"],both[k]):
            assert interval[0]<=delta<=interval[1]
        for group,x in zip(sets[bits],(r["registered_native"],both[k],r["paid"])):
            if material(x):group.add(k)
    for bits,expected in ((4,[0,0,0,0,0]),(6,[6,8,7,6,9]),(8,[10,10,10,10,10])):
        box,native,paid=sets[bits]
        actual=list(map(len,(box,native,paid,native&paid,native|paid)))
        assert expected==actual
        print(bits,"box, both native headers, paid, intersection, union:",*actual)
    jobs=[a for t in read("physical-search")["trials"] for a in t["starts"]]
    assert sum(j["calls"] for j in jobs)==9216 and all(j["complete_matches"]==0 for j in jobs)
    assert float(read("six-bit-independent")["KL_gap_lower"])>0.001528
if __name__=="__main__":main()
