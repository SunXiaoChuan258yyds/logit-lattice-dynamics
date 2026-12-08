"""Freeze per-row and pooled predictions from exactly the sixteen existing range receipts."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import struct
import sys


HERE = Path(__file__).resolve().parent
HOLD = HERE.parent
DEMAND = HOLD.parent
ROOT = next(p for p in HERE.parents if (p / "paper/main.tex").is_file())
OID = "ca42cdb0a114c9192e6f854279725ed74be09ea43d91fbdcf082574b2d70f641"
REPO = "ttindall/qwen4-35b-a3b-kld-study"
OLD = ROOT.parent / "native-holdout-raw" / OID
sys.path.insert(0, str(DEMAND / "native-archive"))
import archive


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prediction(rows, common, n, source_bytes):
    def projection(field):
        return common + round(Fraction(n * sum(r[field] for r in rows), len(rows)))
    f, e = projection("f"), projection("e")
    delta = f - e
    return dict(full_bytes=f, effective_bytes=e, saved_fraction=delta/f,
                compressed_conversion_threshold=(f+e)//delta+1 if delta>0 else None,
                raw_conversion_threshold=(source_bytes+e)//delta+1 if delta>0 else None,
                at_K={str(k): {"compressed_conversion":k*delta-f-e,
                               "raw_conversion":k*delta-source_bytes-e,
                               "both_fresh":(k+1)*delta} for k in (1,2,4)})


def run():
    dims = archive.layout((OLD / "header.bin").read_bytes())
    overhead = len(archive.PREFIX)+1+archive.NATIVE.size+dims.table_size+archive.TRAILER
    rows = []
    for stage in ("pilot", "holdout"):
        source = json.loads((HOLD / (stage + ".json")).read_bytes())
        panel = next(x for x in source["panels"] if x["repo"] == REPO)
        for group in panel["groups"]:
            chunk = group["chunk"]
            for rec in group["rows"]:
                j = rec["position"]
                raw = (OLD / f"row-{chunk}-{j}.bin").read_bytes()
                assert sha(raw) == rec["source"]["sha256"]
                target, = struct.unpack_from("<i", (OLD / f"tokens-{chunk}.bin").read_bytes(), 4*(j+1))
                assert target == rec["target"]
                can, active = archive.retained(raw, target, dims.vocab)
                rows.append(dict(stage=stage,chunk=chunk,position=j,sha256=sha(raw),target=target,
                                 active=active,f=len(archive.pack_row(raw)),e=len(archive.pack_row(can))))
    assert len({(r["chunk"],r["position"]) for r in rows}) == len(rows) == 16
    old = {s: [r for r in rows if r["stage"]==s] for s in ("pilot","holdout")}
    forecasts = {s: prediction(g,overhead,dims.rows,dims.native_size)
                 for s,g in {**old,"all16":rows}.items()}
    one = [{**r,"prediction":prediction([r],overhead,dims.rows,dims.native_size)} for r in rows]
    artifact = DEMAND / "native-archive/native-archive.pyz"
    return dict(object_sha256=OID,repo=REPO,source_bytes=dims.native_size,rows=dims.rows,
                context=dims.context,vocab=dims.vocab,chunks=dims.chunks,overhead=overhead,
                tool_sha256=sha(artifact.read_bytes()),row_predictions=one,pooled=forecasts)


if __name__ == "__main__":
    data=run()
    (HERE/"prediction.json").write_bytes((json.dumps(data,indent=2)+"\n").encode())
    for name,pred in data["pooled"].items():
        print(name,pred)
