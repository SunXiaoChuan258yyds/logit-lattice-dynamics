"""Model-free validation of archived contrasts, physical identities and all reported summaries."""
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy
import struct

HERE=Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def ratio(entry):
    x=Fraction(int(entry["numerator"]),int(entry["denominator"]))
    assert float(x)==entry["value"]
    return x


def close(a,b):
    return math.isclose(a,b,rel_tol=1e-12,abs_tol=4e-18)


def verify():
    count=load(HERE.parent/"random-workload/results.json")
    result=load(HERE/"results.json")
    record=load(HERE/"archives.json")
    check=load(HERE/"verification.json")
    assert check["result_sha256"]==sha256((HERE/"results.json").read_bytes()).hexdigest()
    assert result["rows"]==64 and result["draws"]==128 and result["chunk_blocks"]==16
    assert result["archives"]==record["archives"] and len(result["results"])==6
    caps={}
    for a in result["archives"]:
        blob=(HERE/a["file"]).read_bytes()
        assert sha256(blob).hexdigest()==a["all_record_sha256"][0] and len(set(a["all_record_sha256"]))==128
        assert sha256(blob[:-32]).digest()==blob[-32:]
        ids,v,n,k,width,origin=struct.unpack_from("<8sIIII32s",blob)
        assert (ids,v,n,width)==(b"QSAMPLE1",248320,64,18) and origin.hex()==record["source_sha256"]
        assert len(blob)==a["actual_bytes"]==56+n*24+n*((18*k+7)//8)+32<=a["cap"]
        assert a["cap"]<56+n*24+n*((18*(k+1)+7)//8)+32
        caps[a["cap"]]=a
    for msg in result["results"]:
        cap=msg["cap"];a=caps[cap]
        pair=msg["pair"]
        comparator,=[x for x in count["pairs"] if x["pair"]==pair]
        truth,expect=ratio(msg["truth"]),ratio(msg["expectation"])
        assert (truth,expect)==(ratio(comparator["machine"]),ratio(comparator["linear_expectation"]))
        assert ratio(msg["bias"])==expect-truth
        var=ratio(msg["variance"])
        assert math.sqrt(var)==msg["sd"] and msg["k"]==a["k"]
        assert ratio(check["contrasts_from_physical_files"][a["file"]]["/".join(pair)])==ratio(msg["first"])
        draws=msg["estimated_contrasts"]
        assert len(draws)==128 and draws[0]==msg["first"]["value"]
        blocks=list(msg["chunk_means"].values())
        assert len(blocks)==16 and sum(ratio(r["truth"]) for r in blocks)/16==truth
        assert all(len(r["estimated_contrasts"])==128 for r in blocks)
        assert all(close(x,sum(r["estimated_contrasts"][i] for r in blocks)/16) for i,x in enumerate(draws))
        delta=[v-float(truth) for v in draws]
        assert close(sum(map(abs,delta))/128,msg["mean_absolute_error"]) and close(sum(delta)/128,msg["mean_signed_error"])
        assert sorted(draws)[3]==msg["empirical_central_limits"][0] and sorted(draws)[124]==msg["empirical_central_limits"][1]
        assert sum(v*truth<0 for v in draws)==msg["strict_flips"] and sum(v==0 for v in draws)==msg["ties"]
        assert sum((v>0)!=(truth>0) for v in draws)*int(abs(truth)>Fraction(1,10000))==msg["regret_over_gamma"]
        assert msg["count_control"]=={k:comparator[k] for k in msg["count_control"]}
    for pair in count["pairs"]:
        pair_results=[x for x in result["results"] if x["pair"]==pair["pair"]]
        assert len(pair_results)==2
        hi,lo=pair_results
        assert ratio(hi["variance"])*hi["k"]==ratio(lo["variance"])*lo["k"]
    sizes=load(HERE/"count-size-audit.json")
    assert len(sizes["sizes"])==len(sizes["sha256"])==128 and sizes["sizes"][0]==count["archives"][0]["bytes"]
    assert sizes["sha256"][0]==count["archives"][0]["sha256"]
    for cap in caps:
        available=[i for i,size in enumerate(sizes["sizes"]) if size<=cap]
        stored=sizes["caps"][str(cap)]
        assert stored["accepted_indices"]==available and stored["within_cap"]==len(available)
        for x,y in zip(stored["conditional"],count["pairs"]):
            assert x["pair"]==y["pair"]
            d=[y["estimated_contrasts"][i]-y["machine"]["value"] for i in available]
            if available:
                assert close(sum(map(abs,d))/len(d),x["conditional_MAE"])
            else:
                assert x["conditional_MAE"] is None
    assert (HERE/"count-fallback.json").is_file()
    runpy.run_path(str(HERE/"count_fallback.py"))["main"]()
    print("2 physical categorical caches, 256 wire digests, 6 exact contrasts, 128 draws per budget, 16 block means, 128 count-cache sizes")


if __name__=="__main__":
    verify()
