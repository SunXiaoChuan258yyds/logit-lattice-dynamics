"""Write priced membership bitmaps, reopen them, and certify matched candidate menus."""
import argparse
from collections import defaultdict
import hashlib
import itertools
import math
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mixed_record import feasible, r
from qeval_bounds import physical, prepare_pair
import compare
from tolerance import threshold

FORMATS = ("pure", "mixed")
MODES = ("offset", "avx2")
SEAL = "2e0dbea4d4cf067a512b168d37f8ce27e93e11e6"


def shape(v, kind):
    if kind not in FORMATS or v % 2:
        raise ValueError("Expected a supported format and an even vocabulary")
    maskbytes = (v+7)//8
    fixed = maskbytes + (4 if kind=="pure" else 8+v//2)
    k = (8+v-fixed)//4
    if not 0<k<v:
        raise ValueError("Budget does not fit this vocabulary")
    return k, maskbytes, fixed+4*k


def header(kind, doc, n, v, rowhash):
    return r.document_header(b"BMPS" if kind=="pure" else b"BMIX", n, v, rowhash, doc)


def write_doc(path, kind, doc, idxs, v, rowhash, ref, native, runtime):
    k, _, stride = shape(v,kind)
    torch, api = runtime
    buf = bytearray(header(kind,doc,len(idxs),v,rowhash))
    expected = []
    for j, idx in enumerate(idxs):
        head = api["topk_of"](torch.from_numpy(ref[idx].copy()).log_softmax(-1),k)
        ids,logs = head.ids.numpy(), head.logprobs.numpy().astype("<f4")
        order = np.argsort(ids)
        mask = np.zeros(v,dtype=np.uint8)
        mask[ids] = 1
        if kind=="mixed":
            buf.extend(native[1][j].astype("<f4").tobytes())
            buf.extend(r.pack4(native[2][j]))
        else:
            buf.extend(head.tail.numpy().astype("<f4").tobytes())
        buf.extend(np.packbits(mask,bitorder="little").tobytes())
        buf.extend(logs[order].tobytes())
        expected.append((ids[order],logs[order]))
    assert len(buf)==r.WIRE.size+len(idxs)*stride
    if path.exists():
        assert path.read_bytes()==buf
    else:
        with path.open("xb") as f:
            f.write(buf)
    return {"k":k,"bytes":len(buf),"sha256":hashlib.sha256(buf).hexdigest()},expected


def read_doc(path, kind, doc, n, v, rowhash, receipt):
    data=path.read_bytes()
    k, maskbytes, stride=shape(v,kind)
    assert receipt==dict(k=k, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    assert len(data)==r.WIRE.size+n*stride and data[:r.WIRE.size]==header(kind,doc,n,v,rowhash)
    rows=[]
    for j in range(n):
        pos=r.WIRE.size+j*stride
        if kind=="pure":
            tail=np.frombuffer(data,"<f4",1,pos)[0]
            pos+=4
        else:
            scale=float(np.frombuffer(data,"<f4",1,pos)[0])
            codes=r.unpack4(data[pos+8:pos+8+v//2])
            pos+=8+v//2
        bits=np.unpackbits(np.frombuffer(data,"u1",maskbytes,pos),bitorder="little")
        assert len(bits)>=v and not np.any(bits[v:])
        ids=np.flatnonzero(bits[:v])
        assert len(ids)==k
        logs=np.frombuffer(data,"<f4",k,pos+maskbytes)
        assert np.isfinite(logs).all()
        order=np.argsort(-logs,kind="stable")
        args=(ids[order],logs[order],tail) if kind=="pure" else (scale,codes,ids[order],logs[order])
        rows.append((args,ids,logs))
    return rows


def aggregate(data):
    return {fmt:{m:{k:r.intervals(v) for k,v in pairs.items()} for m,pairs in modes.items()}
            for fmt,modes in data.items()}


def run(work,panel,family,store,out):
    folder,forecast,packets,v,docs,rowhash,candidates,teacher=compare.inputs(work,panel,family)
    runtime=r.qeval(r.QEV)
    assert r.digest(r.QEV)==packets["qeval_sha256"]
    menus=compare.menu_inventory(panel,forecast)
    pairs=sorted({tuple(sorted(p)) for menu in menus.values() for p in itertools.combinations(menu,2)})
    dense=compare.dense_evidence(panel,family)
    truth=compare.dense_pair_enclosures(panel,family,dense,pairs)
    store.mkdir(parents=True,exist_ok=True)
    packet_hashes,scope={},{}
    min_slack={k:{m:math.inf for m in MODES} for k in FORMATS}
    for doc,idxs in docs.items():
        native=next(r.native_rows(folder/"packets",doc,len(idxs),v,rowhash,packets["docs"][doc]["native"]))
        assert native[0]==4
        packets_for_doc={}
        frame={}
        for kind in FORMATS:
            path=store/(doc+"."+kind)
            rec,expected=write_doc(path,kind,doc,idxs,v,rowhash,teacher,native,runtime)
            assert rec["bytes"]<=packets["docs"][doc]["native"]["8"]["bytes"]
            rows=read_doc(path,kind,doc,len(idxs),v,rowhash,rec)
            for (ids,lp),(_,decoded_ids,decoded_lp) in zip(expected,rows,strict=True):
                assert np.array_equal(ids,decoded_ids) and np.array_equal(lp.view("<u4"),decoded_lp.view("<u4"))
            packets_for_doc[kind]=rows
            frame[kind]=rec
        packet_hashes[doc]=frame
        data={k:{m:defaultdict(list) for m in MODES} for k in FORMATS}
        for j,idx in enumerate(idxs):
            boxes={k:{} for k in FORMATS}
            for m in MODES:
                boxes["pure"][m]=physical(*packets_for_doc["pure"][j][0],v,m)
                boxes["mixed"][m]=feasible(*packets_for_doc["mixed"][j][0],m)
            z={a:x[idx] for a,x in candidates.items()}
            parts={a:r.certified_softmax(x)[2] for a,x in z.items()}
            for a,b in pairs:
                name=a+"/"+b
                contrast=prepare_pair(z[a],z[b],parts[a],parts[b])
                low,high=truth[name][idx]
                for kind in FORMATS:
                    for m in MODES:
                        lo,hi=boxes[kind][m].pair(contrast)
                        slack=min(low-lo,hi-high)
                        assert slack>=0,(panel,family,doc,idx,name,kind,m,slack)
                        min_slack[kind][m]=min(slack,min_slack[kind][m])
                        data[kind][m][name].append((lo,hi))
        scope[doc]=aggregate(data)
        print(panel,family,doc,flush=True)
    full={k:{m:{a+"/"+b:[scope[doc][k][m][a+"/"+b] for doc in docs] for a,b in pairs}
             for m in MODES} for k in FORMATS}
    scope["all"]=aggregate(full)
    published={"all":scope["all"]} if panel=="census" else scope
    thresholds={key:{label:{k:{m:threshold(names,bounds[k][m]) for m in MODES} for k in FORMATS}
                     for label,names in menus.items()} for key,bounds in published.items()}
    r.save(out,dict(seal=SEAL,family=family,panel=panel,menus=menus,rows_sha256=rowhash,
                    teacher_sha256=packets["teacher_sha256"],candidates=forecast["candidate_sha256"],
                    packets=packet_hashes,min_dense_enclosure_slack=min_slack,checked_rows=sum(map(len,docs.values())),
                    pairs_per_row=len(pairs),bounds=published,thresholds=thresholds))
    print(panel,family,"complete",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("panel",choices=("census","panel1","panel2"))
    parser.add_argument("family",choices=compare.FAMILIES)
    parser.add_argument("--packets",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    a=parser.parse_args()
    run(a.work,a.panel,a.family,a.packets,a.out)
