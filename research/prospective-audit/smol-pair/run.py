"""Prepare fixed inputs, capture outputs, seal packet predictions, and reveal the dense pair."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent
REPO = AUDIT.parents[1]
NATIVE = AUDIT / "native"
sys.path[:0] = [str(AUDIT), str(NATIVE), str(NATIVE / "max_condition"), str(REPO / "experiments")]
from capture import POSITIONS, save
from market_score import RECORD, certificate_packet
from rank_native_api import Model, Runtime
from rank_native_gguf import digest_file
from panel_io import lower_mean
from native_intervals import WIDTHS

NAMES = ("layer08", "layer26")
MODELS = ("teacher", *NAMES)
CELL = "simplewiki"
V = 49152


def load(path):
    return json.loads(path.read_bytes())


def prepare(args):
    import pyarrow.parquet as parquet
    source = REPO / "results/layer-selection/manifest.json"
    recipe = load(source)
    articles = AUDIT / "transfer/articles.json"
    external = load(articles)
    docs = external["articles"][-24:]
    assert len(external["articles"]) == 128 and len({doc["id"] for doc in external["articles"]}) == 128
    assert len(docs) == 24 and digest_file(args.corpus) == external["source_sha256"]
    weights = {"teacher": args.teacher, **{n: args.work / (n + ".gguf") for n in NAMES}}
    assert digest_file(args.teacher) == recipe["weight_sha256"]
    for name in NAMES:
        target = weights[name]
        item = recipe["variants"][name]
        if not target.exists():
            part = target.with_suffix(".partial.gguf")
            command = item["command"]
            with (args.work / (name + "-quantize.log")).open("wb") as log:
                subprocess.run([str(args.dll / command[0]), *command[1:-4], str(args.teacher),
                                str(part), *command[-2:]], stdout=log, stderr=subprocess.STDOUT, check=True)
            if digest_file(part) != item["gguf_sha256"]:
                raise ValueError("Rebuilt weight differs from archived GGUF for " + name)
            part.replace(target)
        assert digest_file(target) == item["gguf_sha256"] and target.stat().st_size == recipe["candidate_bytes"]
    wanted = {d["id"] for d in docs}
    texts = {}
    for batch in parquet.ParquetFile(args.corpus).iter_batches(columns=["id", "text"], batch_size=1024):
        for row in batch.to_pylist():
            if str(row["id"]) in wanted:
                texts[str(row["id"])] = row["text"]
    runtime = Runtime(args.dll)
    model = Model(runtime, args.teacher, threads=4, context_size=128, embeddings=False)
    records, tokens = [], []
    try:
        assert model.v == V
        for doc in docs:
            text = texts[doc["id"]]
            assert hashlib.sha256(text.encode()).hexdigest() == doc["text_sha256"]
            ids = np.asarray(model.tokens(text)[:128], dtype="<i4")
            if len(ids) != 128:
                raise ValueError("Fixed article has fewer than 128 tokens: " + doc["id"])
            tokens.append(ids)
            records.append({**{k: doc[k] for k in ("id","title","source_url","text_sha256")},
                            "token_sha256": hashlib.sha256(ids.tobytes()).hexdigest()})
    finally:
        model.close()
    np.save(args.work / "tokens.npy", np.stack(tokens))
    libs = ["llama.dll","ggml.dll","ggml-base.dll","ggml-cpu-alderlake.dll",
            "llama-quantize.exe","llama-quantize-impl.dll"]
    manifest = {"reference_model_rev": recipe["reference_model_rev"], "historical_manifest_sha256": digest_file(source),
                "external_manifest_sha256": digest_file(articles), "simplewiki_sha256": external["source_sha256"],
                "weight_sha256": {n: digest_file(w) for n,w in weights.items()},
                "weight_bytes": {n: w.stat().st_size for n,w in weights.items()},
                "dll_sha256": {n: digest_file(args.dll/n) for n in libs}, "vocab": V,
                "positions": list(POSITIONS), "tokens_npy_sha256": digest_file(args.work/"tokens.npy"),
                "articles": records}
    save(HERE/"manifest.json", manifest)
    print("Prepared", len(records), "fixed documents and three verified GGUFs")


def released(args, method, k, mode):
    exe = args.qeval_python if method == "qeval" else sys.executable
    packet = args.work / f"{method}-{k}.bin"
    subprocess.run([str(exe), str(AUDIT/"released_readers.py"), mode, "--method", method, "--k", str(k),
                    "--capture", str(args.work), "--packet", str(packet), "--qeval-source", str(args.qeval_source),
                    "--report", str(args.work/f"{method}-{k}.json")], check=True)


def capture(args):
    from panel_writer import write
    manifest = load(HERE/"manifest.json")
    assert digest_file(args.work/"tokens.npy") == manifest["tokens_npy_sha256"]
    assert all(digest_file(args.dll/n) == h for n,h in manifest["dll_sha256"].items())
    tokens = np.load(args.work/"tokens.npy", allow_pickle=False)
    rows = [{"corpus": CELL, "id": d["id"], "position": p} for d in manifest["articles"] for p in POSITIONS]
    meta = {"family": "smollm2-135m-single-block", "names": list(NAMES), "rows": rows, "valid": V,
            "teacher_gguf_sha256": manifest["weight_sha256"]["teacher"]}
    save(args.work/"meta.json", meta)
    runtime = Runtime(args.dll)
    for name in MODELS:
        weight = args.teacher if name == "teacher" else args.work/(name+".gguf")
        assert digest_file(weight) == manifest["weight_sha256"][name]
        model = Model(runtime, weight, threads=4, context_size=128, embeddings=False)
        try:
            z = np.concatenate([model.decode(ids, [p+1 for p in POSITIONS])[0] for ids in tokens])
            assert z.shape == (96, V) and z.dtype == np.float32 and np.isfinite(z).all()
            np.save(args.work/(name+".npy"), z)
        finally:
            model.close()
    teacher = np.load(args.work/"teacher.npy", mmap_mode="r")
    with (args.work/"head512.bin").open("wb") as f:
        for row in teacher:
            f.write(certificate_packet(row,512).tobytes())
    write(args.work/"meta.json", args.work/"teacher.npy", V, args.work/"native")
    for method,k in (("qeval",128),("mlx-kld",512)):
        released(args, method, k, "write")
    print("Captured three aligned models and produced the native and top-k packets")


def describe(lo, hi):
    return {"signed_interval":[lo,hi], "gamma_actions":[n for n,x in (("layer26",hi),("layer08",-lo)) if x<=1e-4],
            "strict_winner": "layer26" if hi<0 else "layer08" if lo>0 else None}


def packets(args):
    from panel_reader import run as native_run
    from score import run as peak_run
    from predict import point_scores, row_pair_ticks, SCALE
    meta = args.work/"meta.json"
    raw, reports = args.work/"native", args.work/"packet-reports"
    out = {"manifest_sha256": digest_file(HERE/"manifest.json"), "orientation": "layer26 minus layer08",
           "row_sha256": {n:digest_file(args.work/(n+".npy")) for n in NAMES}, "native": {}, "points": {}}
    for bits in WIDTHS:
        for mode in ("prefix","matched-rows"):
            item = native_run(meta,args.work,raw,reports,mode,bits)["cells"][CELL]
            lo,hi = item["pair_intervals"]["layer08/layer26"]
            out["native"].setdefault(str(bits),{})[mode] = {
                **describe(-hi,-lo),"bytes":item["bytes_read"],"opened_documents":item["opened_rows"]//4,
                "cap":item["byte_cap"], "point_choice":item["bin_center_choice"]}
    peak = peak_run(meta,args.work,raw,None,reports)["cells"][CELL]
    for bits,item in peak.items():
        lo,hi = item["physical_pair_intervals"]["layer08/layer26"]
        out["native"][bits]["maximum-conditioned"] = {**describe(-hi,-lo), "bytes":item["bytes"]}
    candidates = [np.load(args.work/(n+".npy"), mmap_mode="r") for n in NAMES]
    head = np.fromfile(args.work/"head512.bin", dtype=RECORD).reshape(96,512)
    values = {"uniform":[], "grouped":[]}
    ticks = []
    for i,rec in enumerate(head):
        z = np.stack([v[i].astype(float) for v in candidates])
        result = point_scores(rec,z)
        for method in values:
            values[method].append(result[method])
        ticks.append(row_pair_ticks(rec,z))
    out["certified_top512"] = {**describe(lower_mean([-float(t[0,1])/SCALE for t in ticks],False),
                                         lower_mean([float(t[1,0])/SCALE for t in ticks],True)),
                              "bytes": (args.work/"head512.bin").stat().st_size}
    for method, score_rows in values.items():
        scores = np.mean(score_rows,axis=0)
        out["points"][method] = {"scores":dict(zip(NAMES,map(float,scores))), "choice":NAMES[int(np.argmin(scores))],
                                  "bytes":(args.work/"head512.bin").stat().st_size}
    for method,k in (("mlx-kld",512),("qeval",128)):
        released(args, method, k, "read")
        rec = load(args.work/f"{method}-{k}.json")
        scores = {n:math.fsum(doc[n] for doc in rec["per_doc_scores"][CELL].values())/24 for n in NAMES}
        out["points"][method] = {"scores":scores,"choice":min(NAMES,key=lambda n:(scores[n],n)),
                                 "bytes":rec["row_stream_bytes"],"packet_sha256":rec["packet_sha256"]}
    out["native_manifest_sha256"] = digest_file(raw/"packet-manifest.json")
    save(HERE/"predictions.json",out)


def reveal(args):
    from paired_reference import normalized
    pred = load(HERE/"predictions.json")
    manifest = load(HERE/"manifest.json")
    assert pred["manifest_sha256"] == digest_file(HERE/"manifest.json")
    assert all(pred["row_sha256"][n] == digest_file(args.work/(n+".npy")) for n in NAMES)
    raw = [np.load(args.work/(n+".npy"),mmap_mode="r") for n in MODELS]
    doc = []
    for i,d in enumerate(manifest["articles"]):
        lp, *qs = [normalized(x[4*i:4*i+4].astype(float)) for x in raw]
        p = np.exp(lp)
        kl = {n:float(np.mean(np.sum(p*(lp-q),axis=1))) for n,q in zip(NAMES,qs)}
        doc.append({"id":d["id"],"KL":kl,"signed_gap":kl["layer26"]-kl["layer08"]})
    gap = math.fsum(d["signed_gap"] for d in doc)/len(doc)
    for stage in pred["native"].values():
        for record in stage.values():
            lo,hi = record["signed_interval"]
            assert lo<=gap<=hi
    assert pred["certified_top512"]["signed_interval"][0]<=gap<=pred["certified_top512"]["signed_interval"][1]
    first = {method:{n:next((b for b in WIDTHS if n in pred["native"][str(b)][method]["gamma_actions"]),None)
                     for n in NAMES} for method in ("prefix","matched-rows","maximum-conditioned")}
    peak = first["maximum-conditioned"]["layer26"]
    result = {"predictions_sha256":digest_file(HERE/"predictions.json"),"teacher_rows_sha256":digest_file(args.work/"teacher.npy"),
              "dense_means":{n:math.fsum(d["KL"][n] for d in doc)/len(doc) for n in NAMES},
              "signed_gap":gap,"dense_strict_winner": "layer26" if gap<0 else "layer08" if gap>0 else None,
              "dense_gamma_actions":[n for n,x in (("layer26",gap),("layer08",-gap)) if x<=1e-4],
              "first_certifying_width":first,"forecasts":{"layer26_strictly_better":gap<0,
              "within_absolute_tolerance":abs(gap)<=1e-4, "layer26_uncertified_at_8":"layer26" not in pred["native"]["8"]["maximum-conditioned"]["gamma_actions"],
              "layer26_first_at_12":peak==12},"documents":doc}
    save(HERE/"results.json",result)
    print(result["signed_gap"],result["forecasts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","capture","packets","reveal"))
    base = REPO.parent
    parser.add_argument("--work",type=Path,default=base/"smol-pair")
    parser.add_argument("--teacher",type=Path,default=base/"shared-head/inputs/SmolLM2-135M-BF16.gguf")
    parser.add_argument("--dll",type=Path,default=base/"native-cache/bin")
    parser.add_argument("--corpus",type=Path,default=base/"prospective-corpus/simple.parquet")
    parser.add_argument("--qeval-python",type=Path,default=base/"qeval-env/Scripts/python.exe")
    parser.add_argument("--qeval-source",type=Path,default=base/"prospective-corpus/qeval-source.py")
    args = parser.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    {"prepare":prepare,"capture":capture,"packets":packets,"reveal":reveal}[args.stage](args)
