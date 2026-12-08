"""Replay the joint threshold contract from the native ledger, physical top IDs and frozen intervals."""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
import gzip
import json
import struct

HERE = Path(__file__).resolve().parent
BLOCK = HERE.parent/"block-holdout"
MAGIC = b"QTOPID01"
VOCAB = 248320
KL_LIMIT, TOP_LIMIT = Q(78,10000), Q(5,1000)


def read(f):
    return json.loads(f.read_bytes())


def tops(blob, k, expected_source):
    assert blob[:8]==MAGIC and sha256(blob[:-32]).digest()==blob[-32:]
    ident, n, v = struct.unpack_from("<III",blob,8)
    assert (ident,n,v)==(k,32,VOCAB) and blob[20:52]==expected_source
    bits = (v-1).bit_length()
    payload = blob[52:-32]
    assert len(payload)==(bits*n+7)//8
    word = int.from_bytes(payload,"little")
    ids = [(word>>(bits*i)) & ((1<<bits)-1) for i in range(n)]
    assert all(id_<v for id_ in ids) and word>>(bits*n)==0
    return ids


def classify(point, lo, hi, true, degradation):
    assert lo<=point<=hi
    kl_only = "pass" if hi<=KL_LIMIT else "fail" if lo>KL_LIMIT else "open"
    joint = "fail" if degradation>TOP_LIMIT else kl_only
    native = "pass" if true<=KL_LIMIT and degradation<=TOP_LIMIT else "fail"
    return dict(estimate=str(point),lo=str(lo),hi=str(hi),truth=str(true),top_degradation=str(degradation),
                kl=kl_only,joint=joint,native=native,wrong=joint not in (native,"open"))


def verify():
    native, choices = read(BLOCK/"reveal.json"), read(BLOCK/"predictions.json")["blocks"]
    ids = read(HERE/"candidate-tops.json")
    packet = gzip.decompress((BLOCK/"native-fields.f64.gz").read_bytes())
    assert sha256(packet).hexdigest()==native["uncompressed_sha256"]
    ledger = iter(struct.iter_unpack("<12d",packet))
    f = native["fields"].index("same_top")
    seen = defaultdict(list)
    for c,j,t in native["rows"]:
        row = {a:next(ledger) for a in native["candidates"]}
        seen[c].append((j,row))
    assert next(ledger,None) is None and len(seen)==16
    pooled = defaultdict(list)
    decisions, totals, extra = [],Counter(),0
    for c,rows in seen.items():
        msg = (HERE/"messages"/(str(c)+".topid")).read_bytes()
        origin = sha256((BLOCK/"messages"/(str(c)+".qcert")).read_bytes()).digest()
        teacher = tops(msg,c,origin)
        extra += len(msg)
        ct=ids[str(c)]
        assert ct["positions"]==[j for j,r in rows]
        for a in native["candidates"]:
            array,=[row for row in read(BLOCK/"forwards"/(a+".json"))["arrays"] if row["chunk"]==c]
            assert ct["arrays"][a]==array["sha256"] and ct["positions"]==array["positions"]
            assert len(ct["ids"][a])==32 and all(0<=v<VOCAB for v in ct["ids"][a])
            for i,(_,r) in enumerate(rows):
                assert r[a][f]==int(teacher[i]==ct["ids"][a][i])
        for menu in choices[str(c)].values():
            for pair,z in menu["pairs"].items():
                a,b = pair.split("/")
                kl = sum(Q(row[a][0])-Q(row[b][0]) for _,row in rows)/32
                dg = Q(sum(int(row[b][f])-int(row[a][f]) for _,row in rows),32)
                vals = [Q(z[k]) for k in ("point","lo","hi")]+[kl,dg]
                pooled[pair].append(vals)
                dec=classify(*vals)
                decisions.append(dict(block=c,pair=pair,**dec))
                totals["joint_"+dec["joint"]]+=1
                totals["actual_"+dec["native"]]+=1
                totals["kl_pass_changed_by_top"]+=dec["kl"]=="pass" and dec["joint"]=="fail"
                totals["wrong_release_or_rejection"]+=dec["wrong"]
    agg={}
    for k, vals in pooled.items():
        assert len(vals)==16
        agg[k]=classify(*(sum(v)/16 for v in zip(*vals)))
    assert len(decisions)==96 and len(agg)==6
    return dict(design="4388c75",score_ledger_sha256=native["uncompressed_sha256"],position_top_agreements=4096,
                extra_teacher_bytes=extra,extra_per_block=extra//16,counts=dict(totals),pooled=agg,decisions=decisions)


if __name__=="__main__":
    result=verify()
    data=(json.dumps(result,indent=2)+"\n").encode()
    dest=HERE/"results.json"
    if dest.exists():
        assert dest.read_bytes()==data
    else:
        dest.write_bytes(data)
    print(result["counts"],result["extra_teacher_bytes"])
    print({k:(v["kl"],v["joint"],v["native"]) for k,v in result["pooled"].items()})
