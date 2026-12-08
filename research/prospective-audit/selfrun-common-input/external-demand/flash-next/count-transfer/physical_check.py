"""Independent fractional scoring of the four messages with the candidate rows alone."""
from fractions import Fraction as F

from transfer import FLASH,HERE,LABELS,MASS_UNIT,Q,RAW,V,kernel,load,np,read_sample,save,sha,writer


def fraction(x):
    return F(int(x["numerator"]),int(x["denominator"]))


def run():
    meta=load(FLASH/"frame.json")
    origin=sha((FLASH/"frame.json").read_bytes())
    valid_data=(RAW/"vocab.json").read_bytes()
    assert sha(valid_data)==meta["vocab_sha256"]
    valid=np.array(load(RAW/"vocab.json")["valid_token_ids"])
    receipt=load(HERE/"archives.json")
    expected=load(HERE/"results.json")
    docs={int(name.split("_r")[1]):name for name in meta["docs"]}
    parsed={}
    for label,x in receipt["archives"].items():
        data=(HERE/x["file"]).read_bytes()
        assert len(data)==x["bytes"] and sha(data)==x["sha256"]
        if label in LABELS[:2]:
            sty,rows=writer.read(data,expected_v=V)
            assert sty==LABELS.index(label) and all(r[1]==origin for r in rows.values())
        else:
            oid,v,k,rows=read_sample(data)
            assert (oid,v,k)==(origin,V,x["k"])
        parsed[label]=rows
    totals={label:{case:[F(0),F(0)] for case in meta["docs"]} for label in LABELS}
    checked={}
    with kernel() as (_,norm,_):
        for index,who in enumerate(("A","B")):
            manifest=load(FLASH/(who+"-rows.json"))
            assert manifest["frame_sha256"]==origin
            for r in manifest["rows"]:
                case,j=r["case"],r["scored_index"]
                c=int(case.split("_r")[1])
                path=RAW/"rows"/who/(case+"-"+str(j)+".bin")
                blob=path.read_bytes()
                assert sha(blob)==r["payload_sha256"]
                z=np.frombuffer(blob,dtype="<f4")[valid]
                assert sha(z.tobytes())==r["valid_sha256"]
                C=F(norm(z))
                mid=(F(float(z.min()))+F(float(z.max())))/2
                for method in LABELS:
                    row=parsed[method][c,j]
                    if method in LABELS[:2]:
                        _,_,mass,ids,y,_=row
                        weighted=sum(int(q)*F(float(v)) for q,v in zip(y,z[ids]))
                        value=F(mass,MASS_UNIT)*(C-mid)-(weighted-int(y.sum(dtype=np.uint64))*mid)/Q
                    else:
                        _,mass,counts=row
                        k=receipt["archives"][method]["k"]
                        assert sum(counts.values())==k
                        weighted=sum(q*F(float(z[idx])) for idx,q in counts.items())
                        value=F(mass,MASS_UNIT)*(C-weighted/k)
                    totals[method][case][index]+=value
    for method,scope in totals.items():
        per_doc={name:(a-b)/len(meta["docs"][name]["positions"]) for name,(a,b) in scope.items()}
        overall=sum(a-b for a,b in scope.values())/40
        for name,x in dict(all=overall,**per_doc).items():
            assert x==fraction(expected["scopes"][name]["methods"][method]["first_physical"])
        checked[method]=dict(document_contrasts=len(per_doc),pooled_numerator=str(overall.numerator),
                             pooled_denominator=str(overall.denominator))
    for method in LABELS:
        result=expected["scopes"]["all"]["methods"][method]
        parts=[expected["scopes"][doc]["methods"][method] for doc in docs.values()]
        assert sum(fraction(r["variance"]) for r in parts)/100==fraction(result["variance"])
        for key in ("expectation","native"):
            assert sum(fraction(r[key]) for r in parts)/10==fraction(result[key])
    output=dict(results_sha256=sha((HERE/"results.json").read_bytes()),frame_sha256=origin,
                identical_physical_contrasts=44,methods=checked)
    save(HERE/"verification.json",output)
    print(checked,flush=True)


if __name__=="__main__":
    run()

