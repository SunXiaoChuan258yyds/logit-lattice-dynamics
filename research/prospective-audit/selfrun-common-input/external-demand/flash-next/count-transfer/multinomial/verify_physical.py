"""Verify physical Flash multinomial choices from the three received files, candidate rows and their valid-ID map."""
from fractions import Fraction as F
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import struct
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import transfer as old
src=old.SAMPLE/"multinomial/verify_physical.py"
spec=importlib.util.spec_from_file_location("independent_count_reader",src)
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)


def main():
    source=sha256((old.FLASH/"frame.json").read_bytes()).hexdigest()
    manifest=old.load(HERE/"first-files.json")
    assert source==manifest["frame_sha256"]
    v=old.V
    vocab=old.RAW/"vocab.json"
    assert sha256(vocab.read_bytes()).hexdigest()==old.load(old.FLASH/"frame.json")["vocab_sha256"]
    valid=old.np.asarray(old.load(vocab)["valid_token_ids"],dtype="<i4")
    assert len(valid)==v
    docs={}
    for qstr,info in manifest["archives"].items():
        q=int(qstr)
        fp=HERE/info["file"]
        rule,rate,rows,h=reader.decode(fp,expected_v=v,expected_rows=40)
        assert rule==2 and rate==q and h==info["wire_sha256"][0]
        wire=fp.read_bytes()
        off=17
        for _ in range(10):
            tag,vocab_n,code,n,origin=struct.unpack_from("<4sIII32s",wire,off)
            assert tag==b"BPC1" and n==4 and vocab_n==v and origin.hex()==source
            off+=48+8*n
            for _ in range(n):
                length,=struct.unpack_from("<I",wire,off)
                off+=4+length
        assert off==len(wire)-32
        docs[q]=rows
    losses={q:{} for q in docs}
    with old.kernel() as (_,normalizer,env):
        for name in ("A","B"):
            index=old.load(old.FLASH/(name+"-rows.json"))
            assert index["frame_sha256"]==source and len(index["rows"])==40
            for m in index["rows"]:
                case,j=m["case"],m["scored_index"]
                key=int(case.split("_r")[1]),j
                raw=(old.RAW/"rows"/name/(case+"-"+str(j)+".bin")).read_bytes()
                assert sha256(raw).hexdigest()==m["payload_sha256"] and len(raw)==248320*4
                z=old.np.frombuffer(raw,"<f4")[valid]
                assert sha256(z.tobytes()).hexdigest()==m["valid_sha256"]
                C=F(normalizer(z))
                for q,rows in docs.items():
                    t,mass,r,counts=rows[key]
                    dot=sum(F(float(z[k]))*n for k,n in counts.items())
                    loss=F(mass,1<<47)*(C-dot/r) if r else F(0)
                    losses[q].setdefault(case,{}).setdefault(name,[]).append(loss)
    measured=old.load(HERE/"results.json")
    out={}
    for q,bycase in losses.items():
        a={case:sum(data["A"])/4 for case,data in bycase.items()}
        b={case:sum(data["B"])/4 for case,data in bycase.items()}
        a["all"]=sum(a.values())/len(a);b["all"]=sum(b.values())/len(b)
        stored=measured["fixed"][str(q)]["scopes"]
        out[q]={}
        for case in stored:
            x=reader.rational(a[case]-b[case])
            assert x==stored[case]["first"]
            out[q][case]=dict(A=reader.rational(a[case]),B=reader.rational(b[case]),contrast=x)
    receipt=dict(first_files_sha256=sha256((HERE/"first-files.json").read_bytes()).hexdigest(),
                 results_sha256=sha256((HERE/"results.json").read_bytes()).hexdigest(),restored_scopes=out)
    fp=HERE/"verification.json"
    if fp.exists():assert old.load(fp)==json.loads(json.dumps(receipt))
    else:old.save(fp,receipt)
    print("Verified 66 full native-normalized candidate loss estimates and 33 exact pair contrasts.")


if __name__=="__main__":
    main()
