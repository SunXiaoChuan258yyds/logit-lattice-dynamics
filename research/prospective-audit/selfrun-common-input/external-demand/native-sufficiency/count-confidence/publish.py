"""Teacher-only publisher of the FP32 upper endpoint and bit-recoverable count record."""
import sys

from wire import COUNT, FLASH, HERE, np, open_record, restore, sha, wrap
from writer import load, save, source
from runtime import oracle


def flash_rows():
    rawdir=oracle.ROOT.parent/"flash-next-raw"
    frame=load(FLASH/"frame.json")
    valid_raw=(rawdir/"vocab.json").read_bytes()
    assert sha(valid_raw)==frame["vocab_sha256"]
    valid=np.asarray(load(rawdir/"vocab.json")["valid_token_ids"])
    log=load(FLASH/"teacher-rows.json")
    assert log["frame_sha256"]==sha((FLASH/"frame.json").read_bytes())
    sys.path.insert(0,str(oracle.ROOT/"research/prospective-audit/native/orbits"))
    from check_cpp_writer import compiled_writer
    with compiled_writer(oracle.SOURCE,oracle.ZIG) as (writer,_):
        for r in log["rows"]:
            case,j=r["case"],r["scored_index"]
            blob=(rawdir/"rows/teacher"/(case+"-"+str(j)+".bin")).read_bytes()
            assert sha(blob)==r["payload_sha256"]
            z=np.frombuffer(blob,"<f4")[valid]
            assert sha(z.tobytes())==r["valid_sha256"]
            yield (int(case.split("_r")[1]),j),writer(z).tobytes()


def publish():
    sources=(("qwen",COUNT/"stochastic.rwc",248320,(((c,j),r) for c,j,_,r,_ in source())),
             ("flash",FLASH/"count-transfer/count.rwc",248077,flash_rows()))
    out={}
    for name,first,v,rows in sources:
        maximum=None
        keys=set()
        for key,raw in rows:
            _,lp,active=oracle.subset(raw,v)
            if len(active):
                value=float(lp[active].max())
                maximum=value if maximum is None else max(maximum,value)
            assert key not in keys
            keys.add(key)
        endpoint=maximum if maximum is not None else 0.
        original=first.read_bytes()
        buf=wrap(original,endpoint)
        path=HERE/(name+".qcert")
        tmp=path.with_suffix(".tmp")
        tmp.write_bytes(buf)
        old,stored=restore(tmp.read_bytes())
        assert old==original and stored==endpoint and len(buf)==len(old)+4
        parsed,width,_,_=open_record(tmp)
        assert set(parsed)==keys and width==v
        tmp.replace(path)
        out[name]=dict(file=path.name,bytes=len(buf),sha256=sha(buf),original_bytes=len(old),original_sha256=sha(old),
                       rows=len(keys),vocabulary=v,active_logprob_upper_hex=stored.hex())
    save(HERE/"archives.json",out)
    print(out,flush=True)


if __name__=="__main__":
    publish()

