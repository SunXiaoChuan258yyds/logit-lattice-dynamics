"""Verify the archived decisions read-only; optionally recompute from the original capture."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda:f.read(1<<20), b""):
            h.update(block)
        return h.hexdigest()


def verify(work=None):
    manifest, pred, result = [read(HERE/n) for n in ("manifest.json","predictions.json","results.json")]
    assert pred["manifest_sha256"] == digest(HERE/"manifest.json")
    assert result["predictions_sha256"] == digest(HERE/"predictions.json")
    external = HERE.parent/"transfer/articles.json"
    assert digest(external) == manifest["external_manifest_sha256"]
    docs = result["documents"]
    expected = [x["id"] for x in read(external)["articles"][-24:]]
    assert [x["id"] for x in docs] == [x["id"] for x in manifest["articles"]] == expected
    assert len(set(expected)) == 24
    for row in docs:
        assert row["signed_gap"] == row["KL"]["layer26"]-row["KL"]["layer08"]
    gap = math.fsum(r["signed_gap"] for r in docs)/24
    assert gap == result["signed_gap"]
    for n in ("layer08","layer26"):
        assert result["dense_means"][n] == math.fsum(r["KL"][n] for r in docs)/24
    widths = (4,6,8,12,16)
    def winners(lo,hi):
        return [n for n,x in (("layer26",hi),("layer08",-lo)) if x<=.0001]
    def strict(lo,hi):
        return "layer26" if hi<0 else "layer08" if lo>0 else None
    assert result["dense_strict_winner"] == strict(gap,gap)
    assert result["dense_gamma_actions"] == winners(gap,gap)
    for w in widths:
        block = pred["native"][str(w)]
        cap = 44 + 96*(8+49152*w//8)
        full_document = 4*(8+2*49152)
        assert block["prefix"]["bytes"] == block["maximum-conditioned"]["bytes"] == cap
        matched = block["matched-rows"]
        assert matched["cap"] == cap
        assert matched["opened_documents"] == (cap-44)//full_document
        assert matched["bytes"] == 44+matched["opened_documents"]*full_document
        for item in block.values():
            lo,hi = item["signed_interval"]
            assert lo<=gap<=hi and item["gamma_actions"] == winners(lo,hi)
            assert item["strict_winner"] == strict(lo,hi)
    for method,first in result["first_certifying_width"].items():
        for n, width in first.items():
            assert width == next((w for w in widths if n in pred["native"][str(w)][method]["gamma_actions"]),None)
    forecasts = result["forecasts"]
    assert forecasts["layer26_strictly_better"] == (gap<0)
    assert forecasts["within_absolute_tolerance"] == (abs(gap)<=1e-4)
    assert forecasts["layer26_uncertified_at_8"] == ("layer26" not in pred["native"]["8"]["maximum-conditioned"]["gamma_actions"])
    assert forecasts["layer26_first_at_12"] == (result["first_certifying_width"]["maximum-conditioned"]["layer26"]==12)
    for item in pred["points"].values():
        assert item["choice"] == min(item["scores"],key=lambda n:(item["scores"][n],n))
    hlo,hhi = pred["certified_top512"]["signed_interval"]
    assert hlo<=gap<=hhi and pred["certified_top512"]["gamma_actions"] == winners(hlo,hhi)
    if work is not None:
        import numpy as np
        import run
        from score import run as peak_run
        from paired_reference import normalized
        assert digest(work/"teacher.npy") == result["teacher_rows_sha256"]
        arrays = {n:np.load(work/(n+".npy"),mmap_mode="r",allow_pickle=False) for n in run.MODELS}
        for n,h in pred["row_sha256"].items():
            assert digest(work/(n+".npy")) == h
        for i,doc in enumerate(docs):
            block = slice(4*i,4*i+4)
            teacher = normalized(arrays["teacher"][block])
            for n in run.NAMES:
                terms = np.exp(teacher)*(teacher-normalized(arrays[n][block]))
                assert abs(math.fsum(terms.ravel())/4-doc["KL"][n])<2e-14
        peak = peak_run(work/"meta.json",work,work/"native",None)["cells"][run.CELL]
        for w,item in peak.items():
            lo,hi = item["physical_pair_intervals"]["layer08/layer26"]
            assert [-hi,-lo] == pred["native"][w]["maximum-conditioned"]["signed_interval"]
    print("Verified 24 paired documents, 15 native intervals, two tolerance decisions and four point readers.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,help="Optional original capture for independent dense and packet recomputation")
    verify(p.parse_args().work)
