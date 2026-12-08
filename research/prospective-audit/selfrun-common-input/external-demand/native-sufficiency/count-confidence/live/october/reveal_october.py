"""After predictions are committed, restore the native teacher and compare two independent scoring paths."""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
EXTERNAL=HERE.parents[3]
sys.path.insert(0,str(EXTERNAL/"native-sufficiency"))
sys.path.insert(0,str(EXTERNAL/"native-archive"))
from archive import NATIVE,layout,restore,take
from native_oracle import ROOT,NAMES,compiled_oracle,np,subset
from fetch import digest


def number(x):
    return dict(value=float(x),numerator=str(x.numerator),denominator=str(x.denominator))


def original(x):
    return Fraction(int(x["numerator"]),int(x["denominator"]))


def sealed_receipt():
    fp=HERE/"predictions.json"
    name=fp.relative_to(ROOT).as_posix()
    blob=subprocess.check_output(["git","-C",str(ROOT),"show","HEAD:"+name])
    if blob!=fp.read_bytes():
        raise ValueError("Prediction must be committed byte for byte before the teacher is restored")
    stamp=subprocess.check_output(["git","-C",str(ROOT),"log","-1","--format=%H","--",name],text=True).strip()
    return json.loads(blob),stamp,sha256(blob).hexdigest()


def main():
    pred,pred_commit,pred_hash=sealed_receipt()
    lossless=ROOT.parent/"native-archive-validation/lossless.nka"
    writer=json.loads((HERE/"secondary-write.json").read_bytes())
    assert digest(lossless)==writer["compressed_source_sha256"]
    names={"A":HERE/"raw/147.npy","B":ROOT.parent/"public-bpw-replay/candidate-rows/unsloth/147.npy"}
    arrays={}
    for key,fp in names.items():
        assert digest(fp)==pred["candidate_bindings"][key]["array_sha256"]
        arrays[key]=np.load(fp,mmap_mode="r",allow_pickle=False)
        assert arrays[key].shape==(383,248320) and arrays[key].dtype==np.dtype("<f4")
    prior=json.loads((EXTERNAL/"cross-evaluator/scores/unsloth.json").read_bytes())
    expected={row["position"]:row for row in prior["rows"] if row["chunk"]==147}
    as_bits=lambda fields:struct.pack("<12d",*(fields[k] for k in NAMES))
    rows=[]
    streams={k:sha256() for k in names}
    with tempfile.TemporaryDirectory() as tmp,compiled_oracle() as machine:
        native=Path(tmp)/"verified.kld"
        restored=restore(lossless,native)
        assert restored["restored_sha256"]==writer["source_sha256"] and digest(native)==writer["source_sha256"]
        with native.open("rb") as src:
            dims=layout(take(src,NATIVE.size))
            assert (dims.context,dims.chunks,dims.vocab,dims.positions)==(768,1,248320,383)
            tokens=struct.unpack("<768i",take(src,4*768))
            for k,j in enumerate(range(384,767)):
                raw=take(src,dims.row_size)
                _,lp,active=subset(raw,dims.vocab)
                target=tokens[j+1]
                assert expected[j]["target"]==target
                item=dict(position=j,target=target)
                for key,arr in arrays.items():
                    z=arr[k]
                    dense=machine.score(z,raw,target)
                    independently=machine.sparse_score(z,active,lp[active],target,float(lp[target]),int(lp.argmax()))
                    bits=as_bits(dense)
                    if bits!=as_bits(independently) or (key=="B" and bits!=as_bits(expected[j])):
                        raise ValueError(f"Native scorer parity failed at {key}, position {j}")
                    streams[key].update(bits)
                    item[key]=dense
                rows.append(item)
            assert not src.read(1)
        metadata=machine.metadata
    means={key:sum(Fraction(row[key]["kld"]) for row in rows)/383 for key in names}
    gap=means["A"]-means["B"]
    def excess(choice):
        return max(Fraction(0),gap if choice=="A" else -gap)
    def evaluate_interval(s):
        choice=s["gamma_choice"]
        lo,hi=original(s["lower"]),original(s["upper"])
        return dict(covers=lo<=gap<=hi,strict=s["strict_winner"],released=choice,
                    actual_excess=None if choice is None else number(excess(choice)),
                    below_threshold=None if choice is None else excess(choice)<Fraction(1,10000))
    outcomes={}
    for label,s in pred["requests"].items():
        point=original(s["point"])
        outcomes[label]=dict(point_error=number(point-gap),point_excess=number(excess(s["point_winner"])),
                             intervals={k:evaluate_interval(s[k]) for k in ("nominal95","bonferroni975")})
    published=Fraction(pred["baselines"]["external_mean_difference"])
    baselines=dict(public_full_corpus=dict(point_error=number(published-gap),choice="A",excess=number(excess("A"))),
                   larger_weight=dict(choice="A",excess=number(excess("A"))))
    result=dict(predictions_commit=pred_commit,predictions_sha256=pred_hash,row_count=len(rows),native_source=restored,
                native_mean={k:number(v) for k,v in means.items()},native_difference=number(gap),
                strict_winner="B" if gap>0 else "A" if gap<0 else None,outcomes=outcomes,baselines=baselines,
                row_stream_sha256={k:v.hexdigest() for k,v in streams.items()},scorer=metadata)
    for filename,value in (("native-rows.json",rows),("reveal.json",result)):
        data=(json.dumps(value,indent=2)+"\n").encode()
        fp=HERE/filename
        if fp.exists():
            assert fp.read_bytes()==data
        else:
            fp.write_bytes(data)
    print("Native contrast",float(gap),"over",len(rows),"rows. All dense/sparse fields and archived B fields agree.")


if __name__=="__main__":
    main()
