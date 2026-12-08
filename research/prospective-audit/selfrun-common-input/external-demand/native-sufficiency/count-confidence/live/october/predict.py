"""Open the two candidate tables and sealed messages without accessing any teacher or native score receipt."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import tempfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from reader import AuditedInputs,CROSS,RAW,kernel,native_array_pair
from certificate import interval
from evaluate import exact

MESSAGES=(("primary",HERE.parent/"first.qcert","82c41b300b200cf2547acd58eb7080133899c0c26f5723998c5452c5041165e5"),
          ("secondary",HERE/"secondary.qcert","ab76855dcd658d06eb70825f3e69db979354e2ee37f7c88a76d1b4ac4eb840c2"))
A_SHA="13c16f426047e2de38cd075bdade4a7bcbc8c774384876f677740cda65f8a983"
B_SHA="00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"


def rat(d):
    return Fraction(int(d["numerator"]),int(d["denominator"]))


def main():
    audit=AuditedInputs()
    audits={p.resolve() for _,p,_ in MESSAGES}
    manifests=(HERE/"forward.json",CROSS/"forwards/unsloth.json")
    audits.update(p.resolve() for p in manifests)
    audit.allowed=audits
    results={}
    with tempfile.TemporaryDirectory() as tmp,kernel() as (_,norm,meta):
        inputs=[]
        labels={}
        for which,path,folder,expected in zip("AB",manifests,(HERE/"raw",RAW/"candidate-rows/unsloth"),(A_SHA,B_SHA)):
            obj=json.loads(path.read_bytes())
            weight=obj.get("weight_sha256") if which=="A" else obj["weight"]["sha256"]
            assert weight==expected
            arr,=[x.copy() for x in obj["arrays"] if x["chunk"]==147]
            assert arr["positions"]==list(range(384,767)) and arr["shape"]==[383,248320]
            audit.allowed.add((folder/arr["file"]).resolve())
            arr["chunk"]=0
            alias=Path(tmp)/(which+".json")
            alias.write_bytes(json.dumps({"arrays":[arr]}).encode())
            inputs.extend((alias,folder))
            labels[which]=dict(weight_sha256=weight,array_sha256=arr["sha256"])
        for group,archive,h in MESSAGES:
            blob=archive.read_bytes()
            assert hashlib.sha256(blob).hexdigest()==h
            res=native_array_pair(archive,*inputs,norm)
            vals=res["methods"]["vocabulary_mean"]
            point,W,eps=rat(vals["estimate"]),rat(vals["sum_squared_coefficients"]),rat(res["machine_guard"])
            results[group]=dict(bytes=len(blob),sha256=h,rows=res["rows"],point=exact(point),
                                point_winner="B" if point>0 else "A",machine_guard=exact(eps),
                                sum_squared_coefficients=exact(W),nominal95=vals["intervals"]["1"],
                                bonferroni975=interval(point,W,eps,383,2))
    assert len(audit.seen)==6 and audit.seen==audit.allowed
    out=dict(registration="9f95008",secondary_seal="cabf860",inputs=audit.record(),candidate_bindings=labels,
             requests=results,baselines=dict(external_mean_difference="-0.004961",external_choice="A",
                                            larger_weight_choice="A"),runtime=meta)
    data=(json.dumps(out,indent=2)+"\n").encode()
    path=HERE/"predictions.json"
    if path.exists():
        # Repeat runs keep the existing receipt outside the buyer's input allowlist.
        # This digest was published at bd06354. verify.py separately authenticates the stored file.
        expected="85ea3e7edeb81c71fc4a19dcbc67ab8f07c4b508457caaa4fd0f21bedf57867e"
        if hashlib.sha256(data).hexdigest()!=expected:
            raise ValueError("Recomputed prediction differs from the sealed digest")
    else:
        path.write_bytes(data)
    print([(name,r["point"]["value"],r["bonferroni975"]["lower"]["value"],
            r["bonferroni975"]["upper"]["value"],r["bonferroni975"]["gamma_choice"]) for name,r in results.items()])


if __name__=="__main__":
    main()
