"""Independent GUM test of the five frozen Qwen3.5 GGUF deployments."""
import argparse
import csv
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import platform
import time
from urllib.request import urlopen

import numpy as np

from market_capture import BINARY, SOURCE, acquire
from market_score import METHODS, readers
from rank_native_api import Runtime, Model
from rank_native_collect import write_json
from rank_native_gguf import digest_file

REPO = Path(__file__).resolve().parents[1]
STAGE = REPO / "build/q35-holdout"
OUT = REPO / "results/market-corpus"
UD = "34d01cb603867d0c085896e8286a0fe01229fa37"
FILE = "en_gum-ud-test.conllu"
DIGEST = "99deb5746618d8ab83e5cafc2d07851e76389b2c8babf5ad9e5ef176a4619114"
EARLIER_INPUTS_SHA = "57dc1c3fc845ddc76b49886f0016a186fda7fa5843decf529a282f35c87cd760"
MODELS = sorted(set(SOURCE["models"])-{"control"})
FORECAST_SEED = 20261209
PROTOCOL_COMMIT = "72e4df31c4d43c750540529f2b188c8e95c6f0f2"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source(root):
    p = root / FILE
    if not p.exists():
        urls = [f"https://raw.githubusercontent.com/UniversalDependencies/UD_English-GUM/{UD}/{FILE}",
                f"https://cdn.jsdelivr.net/gh/UniversalDependencies/UD_English-GUM@{UD}/{FILE}"]
        for url in urls:
            try:
                with urlopen(url, timeout=30) as response:
                    raw = response.read()
                if sha(raw) != DIGEST:
                    raise ValueError("Wrong source digest")
                p.write_bytes(raw)
                break
            except OSError:
                if url == urls[-1]:
                    raise
    if digest_file(p) != DIGEST:
        raise ValueError("GUM release bytes differ")
    return p.read_text(encoding="utf8")


def documents(raw):
    docs = {}
    current = None
    for sentence in raw.strip().split("\n\n"):
        lines = sentence.splitlines()
        for line in lines:
            if line.startswith("# newdoc id = "):
                key = line.split(" = ", 1)[1]
                if key in docs:
                    raise ValueError("Noncontiguous duplicate document ID")
                current = dict(id=key, sentences=[], complete=True, attribution={})
                docs[key] = current
            if line.startswith(("# meta::author = ", "# meta::title = ", "# meta::sourceURL = ", "# meta::genre = ")):
                key, value = line[8:].split(" = ", 1)
                current["attribution"][key] = value
        if current is None:
            raise ValueError("Sentence outside document")
        text = [line[len("# text = "):] for line in lines if line.startswith("# text = ")]
        if (len(text) != 1 or not text[0].strip() or not text[0].strip(" _")
                or text[0].strip().lower() in {"[redacted]", "[deleted]", "[removed]"}):
            current["complete"] = False
        else:
            current["sentences"].append(text[0])
    if len(docs) != 26:
        raise ValueError("Unexpected official document count")
    return list(docs.values())


def select(model, corpus):
    entries = []
    for doc in documents(corpus):
        name = doc["id"]
        if not doc["complete"] or "reddit" in name.lower():
            continue
        text = " ".join(doc["sentences"])
        tokens = model.tokens(text)
        if len(tokens) >= 128:
            prefix = tokens[:128]
            key = sha(("q35-corpus-v1|" + name).encode())
            meta = dict(id=name, selection_sha256=key, text_sha256=sha(text.encode()),
                        token_count=len(tokens), sentence_count=len(doc["sentences"]),
                        prefix_sha256=sha(np.asarray(prefix, dtype="<i4").tobytes()),
                        attribution=doc["attribution"])
            entries.append((key, name, meta, prefix))
    entries.sort()
    if len(entries) < 24:
        raise ValueError("Fewer than 24 eligible documents")
    return len(entries), entries[:24]


def earlier_inputs(args):
    path = args.earlier_inputs if args.earlier_inputs.is_file() else args.root/"earlier-cases.json"
    if not path.exists():
        url = f"{args.hub}/datasets/{SOURCE['dataset']}/raw/{SOURCE['revision']}/corpus/all-cases.json"
        with urlopen(url, timeout=40) as response:
            raw = response.read()
        if sha(raw) != EARLIER_INPUTS_SHA:
            raise ValueError("Unexpected earlier source bytes")
        path.write_bytes(raw)
    if digest_file(path) != EARLIER_INPUTS_SHA:
        raise ValueError("Wrong input file for the overlap check")
    return path


def overlap(choices, original_cases):
    source_cases = json.loads(original_cases.read_bytes())["cases"]
    if len(source_cases) != 21:
        raise ValueError("Expected 21 earlier cases")
    n = 32
    old = {tuple(ids[i:i+n])
           for case in source_cases for ids in [case["token_ids"]]
           for i in range(len(ids)-n+1)}
    return {name: sum(tuple(ids[i:i+n]) in old for i in range(len(ids)-n+1))
            for _, name, _, ids in choices}


def capture(args):
    root, out, name = args.root, args.out, args.name
    root.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    file = acquire(root, name, args.hub)
    corpus = source(root)
    previous = earlier_inputs(args)
    started = time.perf_counter()
    model = Model(Runtime(args.dll), file, threads=4, embeddings=False, context_size=128)
    try:
        if model.v != SOURCE["width"]:
            raise ValueError("Unexpected output width")
        eligible, choices = select(model, corpus)
        selection = dict(source_revision=UD, source_sha256=DIGEST, eligible_documents=eligible,
                         selected=[c[2] for c in choices],
                         earlier_32gram_matches=overlap(choices, previous),
                         earlier_inputs_sha256=digest_file(previous))
        frozen = out/"panel.json"
        if frozen.exists():
            if json.loads(frozen.read_bytes()) != selection:
                raise ValueError("Native tokenization or panel differs between files")
        else:
            write_json(frozen, selection)
        dest = root/(name+".npy")
        partial = root/(name+".partial.npy")
        rows = np.lib.format.open_memmap(partial, mode="w+", dtype="<f4", shape=(24, model.v))
        for i, (_, doc, _, ids) in enumerate(choices):
            z, _ = model.decode(ids, [128])
            if not np.isfinite(z).all():
                raise ArithmeticError(f"Nonfinite native output in {doc}")
            rows[i] = z[0]
        rows.flush()
        del rows
        os.replace(partial, dest)
    finally:
        model.close()
    write_json(out/(name+".json"), dict(model=name, gguf=SOURCE["models"][name], sha256=digest_file(dest),
          model_bytes=file.stat().st_size, rows=24, width=SOURCE["width"], dtype="<f4",
          panel_sha256=digest_file(out/"panel.json"), runtime_sha256=digest_file(args.dll/"llama.dll"),
          threads=4, backend="cpu", context=128, cpu=platform.processor(), seconds=time.perf_counter()-started))
    if args.release_file:
        file.unlink()
    print("Captured", name, flush=True)


def write_csv(path, fields, data):
    partial = path.with_suffix(".partial")
    with partial.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    partial.replace(path)


def score(args):
    root, out = args.root, args.out
    panel_path = out/"panel.json"
    panel = json.loads(panel_path.read_bytes())["selected"]
    arrays = {}
    for n in [*MODELS, "control"]:
        rec = json.loads((out/(n+".json")).read_bytes())
        p = root/(n+".npy")
        if (rec["model"] != n or rec["gguf"] != SOURCE["models"][n] or rec["sha256"] != digest_file(p)
                or rec["panel_sha256"] != digest_file(panel_path)):
            raise ValueError("Output identity mismatch: "+n)
        a = np.load(p, mmap_mode="r", allow_pickle=False)
        if a.shape != (24, SOURCE["width"]) or a.dtype.str != "<f4" or not np.isfinite(a).all():
            raise ValueError("Incomplete output: "+n)
        arrays[n] = a[:, :SOURCE["valid"]]
    values = []
    row_records = []
    for i, doc in enumerate(panel):
        scores = readers(arrays["control"][i], np.stack([arrays[n][i] for n in MODELS]))
        values.append(scores)
        for name, s in zip(MODELS, scores):
            row_records.append(dict(document=doc["id"], candidate=name, **dict(zip(METHODS, s))))
    vals = np.stack(values)
    means = vals.mean(axis=0)
    ix = np.random.Generator(np.random.PCG64(FORECAST_SEED)).integers(0, 24, (10000, 24))
    draws = vals[ix].mean(axis=1)
    actions = draws.argmin(axis=1)
    def interval(v):
        return np.percentile(v,[2.5,97.5]).tolist()
    fields = []
    for i, j in combinations(range(len(MODELS)), 2):
        delta = means[i]-means[j]
        for k, m in enumerate(METHODS):
            bounds = interval(draws[:, i, k]-draws[:, j, k])
            fields.append(dict(a=MODELS[i], b=MODELS[j], reader=m, gap=delta[k],
                               lower_95=bounds[0], upper_95=bounds[1],
                               sign_reversal=bool(delta[k]*delta[0] < 0)))
    write_csv(out/"scores.csv", ["document", "candidate", *METHODS], row_records)
    write_csv(out/"pairs.csv", list(fields[0]), fields)
    best = int(means[:, 0].argmin())
    methods = {}
    for k, m in enumerate(METHODS):
        winner = int(means[:, k].argmin())
        methods[m] = dict(winner=MODELS[winner], co_minimizers=[MODELS[j] for j in np.flatnonzero(means[:, k]==means[winner, k])],
            dense_regret=float(means[winner, 0]-means[best, 0]),
            fixed_regret_interval=interval(draws[:, winner, 0]-draws[:, best, 0]),
            bootstrap_selection={n:float((actions[:, k]==j).mean()) for j,n in enumerate(MODELS)},
            mean_score=dict(zip(MODELS,means[:, k].tolist())),
            pair_reversals=sum(f["reader"]==m and f["sign_reversal"] for f in fields))
    transfer = dict(status="earlier scores pending")
    if args.market_scores.exists():
        with args.market_scores.open(encoding="utf8",newline="") as f:
            original = list(csv.DictReader(f))
        obs = {n:[float(r["dense"]) for r in original if r["candidate"]==n] for n in MODELS}
        if not all(len(v)==168 for v in obs.values()):
            raise ValueError("Earlier score panel incomplete")
        old = min(MODELS,key=lambda n:(np.mean(obs[n]),n))
        j = MODELS.index(old)
        transfer = dict(status="complete", earlier_scores_sha256=digest_file(args.market_scores),
                        external_dense_winner=old, gum_dense_winner=MODELS[best],
                        external_winner_is_gum_minimizer=bool(means[j,0]==means[best,0]),
                        gum_regret=float(means[j,0]-means[best,0]),
                        gum_fixed_regret_interval=interval(draws[:,j,0]-draws[:,best,0]))
    result = dict(protocol_commit=PROTOCOL_COMMIT, documents=24, seed=FORECAST_SEED, draws=10000, methods=methods,
        teacher="local control BF16 GGUF", panel_sha256=digest_file(panel_path),
        high_rate_forecast=methods["uniform32768"]["winner"] in methods["dense"]["co_minimizers"],
        low_rate_forecast=all(methods[m]["dense_regret"]<.0001 for m in ("uniform512","grouped512")),
        external_transfer=transfer)
    write_json(out/"summary.json",result)
    print(json.dumps(result,ensure_ascii=False))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["capture","score"])
    p.add_argument("name",nargs="?",choices=SOURCE["models"])
    p.add_argument("--root",type=Path,default=STAGE)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--dll",type=Path,default=(REPO/BINARY))
    p.add_argument("--hub",default="https://huggingface.co")
    p.add_argument("--earlier-inputs",type=Path,default=REPO/"build/q35-market/metadata/corpus/all-cases.json")
    p.add_argument("--market-scores",type=Path,default=REPO/"results/market/scores.csv")
    p.add_argument("--release-file",action="store_true",help="Remove the staged GGUF after verified capture.")
    args=p.parse_args()
    if args.action=="capture":
        if args.name is None:
            p.error("capture requires a frozen model identifier")
        capture(args)
    else:
        score(args)
