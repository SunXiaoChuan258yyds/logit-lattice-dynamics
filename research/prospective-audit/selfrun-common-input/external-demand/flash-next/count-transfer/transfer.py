"""Authenticate the Flash source rows and write the four fixed-budget physical messages."""
import hashlib
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
FLASH = HERE.parent
EXTERNAL = FLASH.parent
COUNT = EXTERNAL/"native-sufficiency/random-workload"
SAMPLE = EXTERNAL/"native-sufficiency/sample-workload"
sys.path[:0] = [str(COUNT),str(SAMPLE)]
import writer
from writer import D, MASS_UNIT, Q, counts, frame, kernel, levels, load, nearest, np, packet, save, sha, stream
from sampler import HEADER as SH, DIRECTORY as SD, allocation, packed_ids, row_samples
from read_samples import parse as read_sample
from runtime import oracle

RAW = oracle.ROOT.parent/"flash-next-raw"
V = 248077
N = 40
LABELS = ("count","nearest","sample_count_budget","sample_nearest_budget")


def records():
    meta = load(FLASH/"frame.json")
    source = sha((FLASH/"frame.json").read_bytes())
    assert (meta["valid_size"],meta["actual_cols"])==(V,248320)
    assert sha((RAW/"vocab.json").read_bytes())==meta["vocab_sha256"]
    assert sha((RAW/"manifest.json").read_bytes())==meta["manifest_sha256"]
    valid = np.asarray(load(RAW/"vocab.json")["valid_token_ids"],dtype="i4")
    assert len(valid)==V and np.all(valid[1:]>valid[:-1])
    corpus = {row["id"]:row["token_ids"] for row in load(RAW/"corpus/wiki2-scored-inputs.json")["cases"]}
    official = load(FLASH/"scorer-transfer/scores.json")
    rows = {}
    for case,m in meta["docs"].items():
        c = int(case.split("_r")[1])
        reference = {r["position"]:r for r in official["documents"][case]["rows"]}
        jj = m["positions"]
        original_targets = [corpus[case][j+1] for j in jj]
        targets = np.searchsorted(valid,original_targets)
        assert np.array_equal(valid[targets],original_targets)
        header = frame(c,jj,targets,m["files"]["teacher"]["sha256"],V)
        path = RAW/"scorer-transfer"/(case+".literal")
        full = path.read_bytes()
        rec = official["native_manifest"]["receipts"][case]["literal"]
        assert len(full)==rec["bytes"] and sha(full)==rec["sha256"] and full.startswith(header)
        off = len(header)
        for j,t in zip(jj,targets):
            size, = struct.unpack_from("<I",full,off)
            tag = full[off+4]
            raw = full[off+5:off+4+size]
            off += 4+size
            declared = reference[j]["native_record"]
            assert tag==ord("R") and sha(raw)==declared["raw_sha256"] and int(t)==declared["target"]
            assert len(raw)==8+2*(V+V%2) and raw[-2:]==bytes(2)
            rows[c,j] = dict(case=case,target=int(t),raw=raw,active=declared["active"],truth=reference[j]["all_native_fields"])
        assert off==len(full)
    assert len(rows)==N and len(meta["docs"])==10
    return source,valid,rows,official


def logits(valid,rows):
    # The newly written cache budgets do not require this candidate-loading routine.
    arrays = {}
    origin = sha((FLASH/"frame.json").read_bytes())
    for who in ("teacher","A","B"):
        index = load(FLASH/(who+"-rows.json"))
        assert index["frame_sha256"]==origin and len(index["rows"])==N
        for r in index["rows"]:
            case,j = r["case"],r["scored_index"]
            key = int(case.split("_r")[1]),j
            raw = (RAW/"rows"/who/(case+"-"+str(j)+".bin")).read_bytes()
            assert sha(raw)==r["payload_sha256"] and len(raw)==248320*4
            z = np.frombuffer(raw,"<f4")[valid]
            assert sha(z.tobytes())==r["valid_sha256"] and np.isfinite(z).all()
            assert key in rows
            arrays.setdefault(key,{})[who]=z
    return arrays


def publish(name,data):
    path=HERE/name
    if path.exists() and path.read_bytes()!=data:
        raise ValueError("Existing physical message differs: "+name)
    tmp=path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return dict(file=name,bytes=len(data),sha256=sha(data))


def encode():
    origin,_,rows,off = records()
    cap_rows = [bytearray(writer.HEADER.pack(b"QCOUNT01",i,Q,10)) for i in (0,1)]
    with kernel() as (weights,_,meta):
        fields={}
        for c in sorted({c for c,j in rows}):
            keys=[k for k in rows if k[0]==c]
            header=frame(c,[j for _,j in keys],[rows[k]["target"] for k in keys],origin,V)
            for wire in cap_rows:
                wire.extend(header)
            for key in keys:
                row=rows[key]
                ids,ticks,mass,base,r=levels(weights(row["raw"],V))
                assert len(ids)==row["active"]
                fields[key]=ids,ticks,mass,base,r
                for wire,y in zip(cap_rows,[counts(stream(*key),base,r,1)[0],nearest(base,r)]):
                    wire.extend(packet(mass,ids,y,v=V))
        archives={}
        for i,name in enumerate(LABELS[:2]):
            wire=cap_rows[i]
            wire+=hashlib.sha256(wire).digest()
            archives[name]=publish(name+".rwc",wire)
            style,parsed=writer.read((HERE/archives[name]["file"]).read_bytes(),expected_v=V)
            assert style==i and set(parsed)==set(rows)
            for key,(target,oid,m,ids,values,_) in parsed.items():
                ii,_,mass,base,r=fields[key]
                y=counts(stream(*key),base,r,1)[0] if i==0 else nearest(base,r)
                assert (target,oid,m)==(rows[key]["target"],origin,mass)
                assert np.array_equal(ids,ii[y!=0]) and np.array_equal(values,y[y!=0])
        caps=[archives[n]["bytes"] for n in LABELS[:2]]
        ks=[allocation(b,N) for b in caps]
        assert all(k>0 for k in ks)
        def occupied(k):
            return SH.size+N*SD.size+N*((18*k+7)//8)+32
        assert all(occupied(k)<=b<occupied(k+1) for k,b in zip(ks,caps))
        heads=[bytearray(SH.pack(b"QSAMPLE1",V,N,k,18,bytes.fromhex(origin))) for k in ks]
        bodies=[bytearray(),bytearray()]
        for i,(key,(ids,ticks,mass,_,_)) in enumerate(fields.items()):
            idx=row_samples(*key,ticks,mass,max(ks))[0]
            tokens=ids[idx] if mass else idx
            for h,buf,k in zip(heads,bodies,ks):
                stride=(18*k+7)//8
                h.extend(SD.pack(*key,rows[key]["target"],mass,SH.size+SD.size*N+i*stride))
                buf.extend(packed_ids(tokens[None,:k])[0].tobytes())
        for name,k,cap,h,body in zip(LABELS[2:],ks,caps,heads,bodies):
            wire=h+body
            wire+=hashlib.sha256(wire).digest()
            archives[name]=dict(**publish(name+".qsa",wire),cap=cap,k=k,unspent=cap-len(wire))
            source,v,n,decoded=read_sample((HERE/archives[name]["file"]).read_bytes())
            assert (source,v,n)==(origin,V,k) and set(decoded)==set(rows)
    data=dict(frame_sha256=origin,vocabulary=V,positions=N,Q=Q,archives=archives,runtime=meta,
              exact_effective_archive_bytes=off["native_manifest"]["physical_bytes"]["effective"])
    save(HERE/"archives.json",data)
    return data


if __name__=="__main__":
    print(encode()["archives"],flush=True)

