"""Standard-library table of six formal three-way crossover repetitions and preparation charges."""
from hashlib import sha256
from pathlib import Path
import json
from statistics import median

HERE=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_bytes())

def summarize():
    t=read(HERE/"timing.json");s=read(HERE.parent/"sealed.json")["blocks"]
    reps=t["trials"][1:];assert [x["order"] for x in reps]==["ABC","BCA","CAB","ACB","CBA","BAC"]
    output={}
    for mode in "ABC":
        totals={metric:[sum(s[metric] for s in r["runs"][mode]) for r in reps] for metric in ("wall","cpu")}
        first=reps[0]["runs"][mode];cost={k:sum(x["charge"][k] for x in first) for k in first[0]["charge"]}
        assert all(sum(x["charge"][k] for x in r["runs"][mode])==v for r in reps for k,v in cost.items())
        output[mode]=dict(**totals,median_wall=median(totals["wall"]),median_cpu=median(totals["cpu"]),
             serving_bytes=cost,integer_fallbacks=sum(s["integer_fallbacks"] for r in reps for s in r["runs"][mode]))
    for m in "BC":assert output[m]["serving_bytes"]["candidate_bytes"]==output["A"]["serving_bytes"]["candidate_bytes"]
    differences={}
    for other in "BC":
        differences[other]={}
        for metric in ("cpu","wall"):
            ds=[a-b for a,b in zip(output["A"][metric],output[other][metric])]
            differences[other][metric]=dict(certified_minus_native=ds,median=median(ds),certified_faster=sum(x<0 for x in ds))
    def native_charge(key,field):return sum(r[key][field] for r in t["charges_before_service"].values())
    W=output["A"]["serving_bytes"]["teacher_bytes"]//2
    L=output["B"]["serving_bytes"]["teacher_bytes"]//2
    S=output["C"]["serving_bytes"]["teacher_bytes"]//2
    jls=[s[str(c)] for c in t["blocks"]]
    assert sum(x["bytes"] for x in jls)==W and native_charge("compact_build","output_bytes")==S
    prep=dict(literal_staging=dict(read=native_charge("staging","source_read_bytes"),write=native_charge("staging","bytes"),
            wall=native_charge("staging","wall"),cpu=native_charge("staging","cpu")),
            certified_first_write=dict(read=sum(x["writer_source_bytes"] for x in jls),write=W,wall=sum(x["writer_seconds"] for x in jls),cpu=sum(x["writer_cpu"] for x in jls)),
            exact_sparse_first_write=dict(read=native_charge("compact_build","source_read_bytes"),write=S,wall=native_charge("compact_build","wall"),cpu=native_charge("compact_build","cpu")))
    return dict(registration=t["registration"],timing_sha256=sha256((HERE/"timing.json").read_bytes()).hexdigest(),
                blocks=t["blocks"],six_orders=[x["order"] for x in reps],systems=output,paired=differences,
                preparation=prep,byte_model_from_existing_literal={k:dict(A=L+(k+1)*W,B=k*L,C=L+(k+1)*S) for k in (1,2,3)},
                parity=t["checks"])

if __name__=="__main__":
    d=summarize();content=(json.dumps(d,indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"summary.json"
    if path.exists():assert path.read_bytes()==content
    else:path.write_bytes(content)
    for m,r in d["systems"].items():print(m,r["median_wall"],r["median_cpu"],r["serving_bytes"])
    print(d["paired"]);print(d["preparation"])
