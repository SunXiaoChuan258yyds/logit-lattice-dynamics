"""Compare complete matched-budget sparse and native menus on the frozen panels."""
import argparse
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np
from qeval_bounds import ideal, physical, prepare_pair, read_records, r

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
MODES = ("offset", "avx2", "ideal")
FAMILIES = ("smol135", "qwen05")
BITS = (4, 8)


def inputs(work, panel, family):
    if panel == "census":
        folder = work / family
        arrays = work / "census" / family
        source = STUDY / "census/records" / (family + "-forecast.json")
        receipt = STUDY / "records" / family / "packets.json"
    else:
        folder = arrays = work / "natural" / panel / family
        source = STUDY / "natural/records" / panel / (family + "-forecast.json")
        receipt = source.with_name(family + "-packets.json")
    forecast = r.read(source)
    packets = r.read(receipt)
    vocab, rows, docs, rows_hash = r.identity(folder, family)
    r.require(rows_hash == forecast["rows_sha256"] == packets["rows_sha256"], "Row mismatch")
    r.require(r.digest(receipt) == forecast["packets_sha256"], "Packet manifest mismatch")
    candidates = {}
    for name, sha in forecast["candidate_sha256"].items():
        path = arrays / (name + ".npy")
        r.require(r.digest(path) == sha, "Candidate hash mismatch")
        candidates[name] = np.load(path, mmap_mode="r", allow_pickle=False)
    path = folder / "teacher.npy"
    r.require(r.digest(path) == packets["teacher_sha256"], "Ideal reference mismatch")
    teacher = np.load(path, mmap_mode="r", allow_pickle=False)
    r.require(all(x.shape == (len(rows), vocab) and x.dtype.str == "<f4"
                  for x in (*candidates.values(), teacher)), "Unregistered matrix")
    return folder, forecast, packets, vocab, docs, rows_hash, candidates, teacher


def dense_evidence(panel, family):
    if panel == "census":
        path = STUDY / "records/dense-rows.jsonl"
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        return {x["candidate"]: x["rows"] for x in rows if x.get("candidate") and x["family"] == family}
    data = r.read(STUDY / "natural/records/position-risks.json")
    rows = data["units"][panel + "/" + family]
    return {name: [[row[j]] for row in rows] for j, name in enumerate(("early", "late", "middle"))}


def dense_pair_enclosures(panel, family, dense, pairs):
    if panel == "census":
        return {a+"/"+b: [(math.nextafter(x[2]-y[3],-math.inf),math.nextafter(x[3]-y[2],math.inf))
                          for x,y in zip(dense[a],dense[b],strict=True)] for a,b in pairs}
    archived = r.read(STUDY / "natural/records/position-risks.json")
    rows = archived["units"][panel+"/"+family]
    def column(a,b,side):
        return archived["columns"].index(f"{a}-{b}_{side}")
    return {a+"/"+b: [(x[column(a,b,"lower")],x[column(a,b,"upper")]) for x in rows] for a,b in pairs}


def menu_inventory(panel, forecast):
    if panel == "census":
        return {key: tuple(v["names"]) for key, v in forecast["menus"].items()}
    return {"all": tuple(sorted(forecast["names"]))}


def checked_bounds(work, panel, family):
    folder, forecast, packets, vocab, docs, rows_hash, candidates, teacher = inputs(work, panel, family)
    menus = menu_inventory(panel, forecast)
    pairs = sorted({tuple(sorted(pair)) for menu in menus.values() for pair in itertools.combinations(menu, 2)})
    dense = dense_evidence(panel, family)
    r.require(set(candidates) == set(dense), "Missing dense actions")
    truth_intervals = dense_pair_enclosures(panel,family,dense,pairs)
    nesting = {str(bit):{mode:math.inf for mode in MODES} for bit in BITS}
    scoped = {}
    for doc, indices in docs.items():
        row_boxes = {bit: read_records(folder / "packets" / f"{doc}.q{bit}", rows_sha=rows_hash,
                           doc=doc, n=len(indices), v=vocab, bits=bit, receipt=packets["docs"][doc]["topk"][str(bit)])
                     for bit in BITS}
        per = {bit: {mode: {} for mode in MODES} for bit in BITS}
        for j, idx in enumerate(indices):
            boxes = {bit: {mode: physical(*row_boxes[bit][j], vocab, mode) for mode in ("offset", "avx2")}
                     for bit in BITS}
            for bit in BITS:
                boxes[bit]["ideal"] = ideal(teacher[idx], len(row_boxes[bit][j][0]))
            normalizers = {key: r.certified_softmax(x[idx])[2] for key, x in candidates.items()}
            for a, b in pairs:
                key = a + "/" + b
                contrast = prepare_pair(candidates[a][idx], candidates[b][idx], normalizers[a], normalizers[b])
                truth = truth_intervals[key][idx]
                for bit in BITS:
                    for mode, box in boxes[bit].items():
                        lower, upper = box.pair(contrast)
                        slack = min(truth[0]-lower,upper-truth[1])
                        nesting[str(bit)][mode] = min(nesting[str(bit)][mode],slack)
                        r.require(slack >= 0, f"Truth outside {panel}/{family}/{doc}/{idx}/{key}/{bit}/{mode}")
                        per[bit][mode].setdefault(key, []).append((lower,upper))
        scoped[doc] = {bit: {mode: {k:r.intervals(v) for k,v in per[bit][mode].items()}
                             for mode in MODES} for bit in BITS}
        print(panel, family, doc, "complete", flush=True)
    # Each registered document contributes exactly two positions.
    scoped["all"] = {bit:{mode:{a+"/"+b:r.intervals([scoped[doc][bit][mode][a+"/"+b] for doc in docs])
                                    for a,b in pairs} for mode in MODES} for bit in BITS}
    return scoped, menus, forecast, docs, dense, {"contrasts_per_mode_width":len(pairs)*sum(map(len,docs.values())), "minimum_nesting_margin":nesting}


def eligible(menu, bounds):
    def upper(a, b):
        if a < b:
            return bounds[a+"/"+b][1]
        return -bounds[b+"/"+a][0]
    return sorted(a for a in menu if all(upper(a,b) <= r.GAMMA for b in menu if a != b))


def summarize(scoped, menus, forecast, docs, dense, panel):
    checks = {}
    for scope in (["all"] if panel == "census" else ["all", *docs]):
        rows = list(range(24)) if scope == "all" else docs[scope]
        values = {a:math.fsum(dense[a][i][0] for i in rows)/len(rows) for a in dense}
        entries = []
        for label, menu in menus.items():
            best = min(values[a] for a in menu)
            row = {"menu":label, "min_kl":best}
            for bit in BITS:
                native = (forecast["menus"][label]["picks"][str(bit)] if panel=="census"
                          else forecast["scopes"][scope]["tiers"][str(bit)]["menus"]["all"]["picks"])
                methods = {m:eligible(menu,scoped[scope][bit][m]) for m in MODES}
                for actions in methods.values():
                    for a in actions:
                        if values[a]-best >= r.GAMMA-1e-8:
                            raise ArithmeticError(f"Indeterminate or false release: {scope}, {bit}, {label}, {a}")
                row[str(bit)] = {"eligible":methods,"native":{k:native[k] for k in ("paired","midpoint","matched_qeval")},
                                 "regret":{a:values[a]-best for a in menu}}
            entries.append(row)
        checks[scope]=entries
    return checks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--panel",choices=("census","panel1","panel2"),required=True)
    parser.add_argument("--family",choices=FAMILIES,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--verification",type=Path,help="Store row-wise original directed-interval verification margins")
    args=parser.parse_args()
    scoped, menus, forecast, docs, dense, audit = checked_bounds(args.work,args.panel,args.family)
    output={"panel":args.panel,"family":args.family,"protocol":"c2a8f665f738f72d62e3b90a6042b4271a6967ac",
            "gamma":r.GAMMA,"bounds":scoped if args.panel!="census" else {"all":scoped["all"]},
            "menus":summarize(scoped,menus,forecast,docs,dense,args.panel)}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    r.save(args.out,output)
    if args.verification is not None:
        r.save(args.verification,audit)
    for bit in BITS:
        print(bit,{mode:sum(bool(x[str(bit)]["eligible"][mode]) for x in output["menus"]["all"]) for mode in MODES})


if __name__ == "__main__":
    main()
