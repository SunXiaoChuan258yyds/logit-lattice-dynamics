"""Read-only standard-library verification of TinyLlama's two gates and eight result rows."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(p):return json.loads(p.read_bytes())


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()


def selections(bounds,names,cheap):
    regret={n:0.0 for n in names}
    for k,(lo,hi) in bounds.items():
        a,b=k.split("/")
        assert lo<=hi and a<b
        regret[a]=max(regret[a],hi);regret[b]=max(regret[b],-lo)
    ok=[n for n in sorted(names) if regret[n]<=.0001]
    return regret,ok,cheap if cheap in ok else (min(ok,key=lambda n:(regret[n],n)) if ok else None)


def verify(raw):
    inp=read(HERE/"inputs.json");tok=read(HERE/"tokenizer-preflight.json")
    pre=read(HERE/"preflight.json");forecast=read(HERE/"predictions.json");result=read(HERE/"results.json")
    assert len(inp["documents"])==len({d["id"] for d in inp["documents"]})==96
    assert pre["amendment_sha256"]==sha(HERE/"AMENDMENT.md") and pre["tokenizer_preflight_sha256"]==sha(HERE/"tokenizer-preflight.json")
    assert sha(HERE/"inputs.json")==tok["inputs_sha256"]==pre["inputs_sha256"]==forecast["inputs_sha256"]
    assert forecast["preflight_sha256"]==sha(HERE/"preflight.json") and result["prediction_sha256"]==sha(HERE/"predictions.json")
    assert forecast["reader_sha256"]==sha(HERE/"reader.py")
    assert set(pre["names"])=={n for n in tok["native_prefix_sha256"] if n.startswith("imatrix-") and pre["records"][n]["alias_of"] is None}
    assert len({tok["native_prefix_sha256"][n] for n in pre["names"]})==1
    assert all(tok["matches_reference_by_panel"][n]==[0]*8 for n in pre["names"])
    if raw:
        for item in inp["catalog"]:
            if item["role"] in ("candidate","reference"):
                p=raw/"weights"/(item["id"]+".gguf")
                assert p.stat().st_size==item["bytes"] and sha(p)==item["sha256"]
    names=pre["names"];ev=Counter();cost=Counter()
    assert set(forecast["panels"])==set(result["panels"])=={f"panel-{i:02d}" for i in range(1,9)}
    for panel,f in forecast["panels"].items():
        t=result["panels"][panel]["truth"];o=result["panels"][panel]["outcomes"]
        q=f["qeval"];cheap=min(names,key=lambda n:(q["scores"][n],n)); assert cheap==q["pick"]
        assert q["bytes"]==73920 and list(map(int,f["stages"]))==[4,6,8,12,16]
        first=None;prev={}
        assert len(t["dense_intervals"])==len(names)*(len(names)-1)//2
        for bits,st in f["stages"].items():
            assert set(st["intervals"])==set(t["dense_intervals"])
            assert st["native_bytes"]==44+48*8+48*32000*int(bits)//8
            regret,ok,pick=selections(st["intervals"],names,cheap)
            assert (regret,ok,pick)==(st["upper_regret"],st["adequate"],st["pick"])
            if pick is not None and first is None:first=int(bits)
            for k,(lo,hi) in st["intervals"].items():
                if k in prev:assert prev[k][0]<=lo<=hi<=prev[k][1]
                dl,dh=t["dense_intervals"][k];a,b=k.split("/")
                assert lo<=dl<=t["means"][a]-t["means"][b]<=dh<=hi
            prev=st["intervals"]
        assert first==f["first_certificate_bits"] and f["planned_dense"]==(first is None)
        optimum=min(names,key=lambda n:(t["means"][n],n))
        _,valid,_=selections(t["dense_intervals"],names,optimum)
        assert valid==t["adequate"] and optimum==t["strict_point_winner"]
        good=optimum if optimum in valid else None
        st=f["stages"][str(first or 16)];final=st["pick"] or good;full=f["direct"]
        assert selections(full["intervals"],names,cheap)[-1]==full["pick"] and final==o["primary_pick"]
        direct=full["pick"] or good
        assert direct==o["direct_pick"]
        assert t["teacher_bytes"]==128+48*32000*4
        assert o["teacher_bytes"]["primary"]==73920+st["native_bytes"]+(first is None)*t["teacher_bytes"]
        assert o["teacher_bytes"]["direct"]==73920+3072428+(full["pick"] is None)*t["teacher_bytes"]
        withheld=cheap not in f["stages"]["4"]["adequate"]
        assert o["events"]=={"qeval_material_error":cheap not in valid,"stock_material_error":full["stock_pick"] not in valid,
               "beyond_four_bits":first!=4,"dense_fallback":first is None,"direct_dense_fallback":full["pick"] is None,
               "qeval_withheld_at_four":withheld,"adequate_qeval_withheld_at_four":cheap in valid and withheld,
               "adequate_qeval_escalated_beyond_four":cheap in valid and first!=4,
               "changed_adequate_qeval":final is not None and final!=cheap and cheap in valid,
               "corrected_material_qeval":cheap not in valid and final in valid,"primary_unresolved":final is None,
               "primary_material_error":final is not None and final not in valid,"direct_unresolved":direct is None,
               "direct_material_error":direct is not None and direct not in valid}
        a=f["shared_array_verification_seconds"];b=f["certificate_preparation_seconds"];qtime=q["seconds"]
        for k,x in {"qeval_only":qtime,"stock_only":a+full["stock_seconds"],
                    "progressive_native_only":a+b+st["cumulative_seconds"],"direct_native_only":a+b+full["certificate_seconds"],
                    "primary":qtime+a+b+st["cumulative_seconds"]+(first is None)*t["seconds"],
                    "direct":qtime+a+b+full["certificate_seconds"]+(full["pick"] is None)*t["seconds"]}.items():
            assert math.isclose(o["seconds"][k],x,rel_tol=1e-14)
        if raw:
            path=raw/panel
            assert sha(path/"meta.json")==f["meta_sha256"] and sha(path/"qeval.bin")==q["packet_sha256"]
            man=read(path/"native/packet-manifest.json");cell=man["cells"]["simplewiki"]
            assert sha(path/"native/packet-manifest.json")==f["native_manifest_sha256"]
            assert sha(path/"teacher.npy")==man["teacher_sha256"]
            for n,h in f["candidate_sha256"].items():assert sha(path/(n+".npy"))==h
            for k in ("native","progressive"):assert sha(path/"native"/cell[k+"_file"])==cell[k+"_sha256"]
        ev.update(o["events"]);cost.update(o["teacher_bytes"])
        print(panel,first or "dense",cheap,final,o["teacher_bytes"]["primary"],format(o["qeval_regret"],".8g"))
    assert dict(ev)==result["counts_out_of_8"] and dict(cost)==result["total_teacher_bytes"]
    for k,v in result["total_seconds"].items():
        assert math.isclose(v,sum(q["outcomes"]["seconds"][k] for q in result["panels"].values()),rel_tol=1e-14)
    costs=read(HERE/"costs.json");idx=read(HERE/"raw-index.json")
    assert sum(x["bytes"] for x in idx["files"].values())==idx["total_bytes"]
    if raw:
        for name,info in idx["files"].items():
            file=raw/name
            assert file.stat().st_size==info["bytes"]
            if "/" not in name:assert sha(file)==info["sha256"]
    assert costs["attempted_forwards"]<=672 and costs["unique_model_documents"]==(1+len(names))*96
    for n,q in costs["deployed_files"].items():
        case=result["panels"][n]["outcomes"]
        assert q["choice"]==case["primary_pick"]
        if q["choice"]:
            assert q["model_bytes"]==idx["files"]["weights/"+q["choice"]+".gguf"]["bytes"]
            assert q["model_bytes"]+q["free_default_tmp_bytes"]==536870912
    print("Eight panel actions, registered bounds and costs verified.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,help="Optional extracted artifact folder with weights and panel packets")
    verify(p.parse_args().raw)

