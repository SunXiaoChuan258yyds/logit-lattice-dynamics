"""Replay the matched-price mixed-record comparison from the six captured forecast ledgers."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
sys.path.insert(0, str(STUDY))
import recompute as base
from natural import replay as natural

PROTOCOL = "af7cf9da76faad30cf3b56a602ba085827177dbb"
MODES = ("offset", "avx2")
GAMMA = Fraction(1, 10000)
GUARD = Fraction(1, 100000000)
HASHES = {
    "census-qwen05": "73407334e2b48dc90ff35450a742ca6ded0dc7bf80f91437a976f8f1790f23a2",
    "census-smol135": "415bdcbd38a43f119eb66abd55fa1437bade12060d58f8eccf61e415fa40fb17",
    "panel1-qwen05": "020b83aa65a5e87f790325a8abe17f6129441d77854c3cacb97ea7cf53a7b809",
    "panel1-smol135": "9fed334e2cb424c0d70da1948e908dd443bb77ee45fe1e7c3f9f8cb951ae0998",
    "panel2-qwen05": "826cf4961b2b6013f222ecc1709e32c466e9ac067dea326a03cff9b366aeaa30",
    "panel2-smol135": "e9d283ee958fcf747a244a1260b9ac556ac01f844b6c9d414136115a72abe43e",
}


def avg(values):
    return sum(map(Fraction, values)) / len(values)


def dense_reference(which, family, indices, pairs):
    if which == "census":
        rows = base.read_stats(base.STATS)[0][family]
        losses = {a: avg([r[i][0] for i in indices]) for a,r in rows.items()}
        boxes = {a: [avg([r[i][j] for i in indices]) for j in (2,3)] for a,r in rows.items()}
        gaps = {f"{a}/{b}": (boxes[a][0]-boxes[b][1], boxes[a][1]-boxes[b][0]) for a,b in pairs}
    else:
        rows = natural.read(natural.DATA/"position-risks.json", natural.POSITION_SHA)["units"][f"{which}/{family}"]
        losses = {a:avg([rows[i][j] for i in indices]) for j,a in enumerate(natural.NAMES)}
        gaps = {f"{a}/{b}": (avg([rows[i][6+2*j] for i in indices]),
                              avg([rows[i][7+2*j] for i in indices])) for j,(a,b) in enumerate(natural.PAIRS)}
    for a,b in pairs:
        lo,hi = gaps[f"{a}/{b}"]
        base.require(lo <= losses[a]-losses[b] <= hi, "Dense point outside the reference bounds")
    return losses,gaps


def allowed(names, intervals):
    return sorted(a for a in names if all(base.directed(intervals, a, b)[1] <= GAMMA for b in names if a != b))


def evaluate(action, names, losses, dense):
    low = max(base.directed(dense,action,b)[0] for b in names)
    high = max(base.directed(dense,action,b)[1] for b in names)
    regret = losses[action]-min(losses[b] for b in names)
    base.require(low <= regret <= high,"Loss outside regret enclosure")
    status = "adequate" if high < GAMMA-GUARD else ("miss" if low > GAMMA+GUARD else "indeterminate")
    return status,float(regret)


def join(tag, left, right, counts):
    category = ("both" if right else "mixed_only") if left else ("pure_only" if right else "neither")
    counts[f"{tag}/{category}"] += 1


def summarize(which, family):
    key = f"{which}-{family}"
    record = natural.read(HERE/"records"/(key+".json"), HASHES[key])
    sparse = natural.read(HERE.parent/"qeval-certificate/upper-bounds"/(key+".json"))
    base.require(record["protocol"] == PROTOCOL and sparse["family"] == family and sparse["panel"] == which,
                 "Experiment identity differs")
    if which == "census":
        pred = base.locked(f"census/records/{family}-forecast.json",base.CENSUS)
        packets = natural.read(STUDY/"records"/family/"packets.json",pred["packets_sha256"])
        menus = {k:v["names"] for k,v in pred["menus"].items()}
    else:
        pred = natural.read(natural.DATA/which/(family+"-forecast.json"), natural.LOCKS[f"{which}/{family}"])
        packets = natural.read(natural.DATA/which/(family+"-packets.json"),pred["packets_sha256"])
        menus = {"all":pred["names"]}
    base.require(record["rows_sha256"] == pred["rows_sha256"] == packets["rows_sha256"]
                 and record["candidates"] == pred["candidate_sha256"],"Mismatched row or candidate archive")
    vocab = {"smol135":49152,"qwen05":151936}[family]
    size = 44+2*(8+vocab//2+12*(vocab//24))
    docs = {f"doc{i:02d}" for i in range(1,13)}
    base.require(set(record["packets"]) == docs == set(packets["docs"])
                 and record["bytes"] == size*12, "Document coverage or total price differs")
    for doc, item in record["packets"].items():
        base.require(item["k"] == vocab//24 and item["bytes"] == size <= packets["docs"][doc]["native"]["8"]["bytes"]
                     and len(bytes.fromhex(item["sha256"])) == 32, "Bad mixed packet receipt")
    base.require(set(record["documents"]) == (set() if which == "census" else docs), "Scope roster differs")
    pairs = sorted({p for menu in menus.values() for p in combinations(sorted(menu),2)})
    pair_keys = {f"{a}/{b}" for a,b in pairs}
    report = {}
    for scope, entry in {"all":record["panel"], **record["documents"]}.items():
        idx = range(24) if scope == "all" else range(2*(int(scope[3:])-1),2*int(scope[3:]))
        losses, dense = dense_reference(which,family,idx,pairs)
        dec = record["decisions"] if scope == "all" else entry["decisions"]
        base.require(set(dec) == set(menus) and set(entry["scores"]) == set(losses)
                     and set(entry["bounds"]) == set(MODES), "Wrong score or menu roster")
        counts, ledger, changes = Counter(), [], []
        max_error = Fraction(0)
        for m, intervals in entry["bounds"].items():
            base.require(set(intervals) == pair_keys, "Missing or extra pair")
            for a,b in pairs:
                pair = a+"/"+b
                lo,hi = dense[pair]
                lower,upper = map(Fraction,intervals[pair])
                base.require(lower <= lo <= hi <= upper, f"{key}/{scope}/{m}/{pair} misses the dense enclosure")
                estimates = entry["scores"]
                error = abs(Fraction(estimates[a])-Fraction(estimates[b])-losses[a]+losses[b])
                max_error = max(max_error,error)
                counts["dense_pair_interval_checks"] += 1
        tier = pred["tiers"]["8"] if which == "census" else pred["scopes"][scope]["tiers"]["8"]
        pure_menu = {r["menu"]:r["8"] for r in sparse["menus"][scope]}
        base.require(set(pure_menu) == set(menus), "Pure menus differ")
        for label, names in menus.items():
            p = min(names,key=lambda a:(entry["scores"][a],a))
            released = {m:allowed(names,entry["bounds"][m]) for m in MODES}
            base.require(dec[label] == {"point":p,"eligible":released}, "Mixed decision differs from own scores or intervals")
            old = pred["menus"][label]["picks"]["8"] if which == "census" else tier["menus"][label]["picks"]
            baseline = {"native":allowed(names,tier["paired"]),
                        **{m:allowed(names,sparse["bounds"][scope]["8"][m]) for m in MODES}}
            base.require(all(baseline[m] == pure_menu[label]["eligible"][m] for m in MODES)
                         and bool(baseline["native"]) == (old["paired"] is not None), "Pure release mismatch")
            status,regret = evaluate(p,names,losses,dense)
            counts["menus"] += 1
            counts["point_"+status] += 1
            counts["point_dense_winner"] += losses[p] == min(losses[a] for a in names)
            for name, chosen in (("native_midpoint",old["midpoint"]),("qeval",old["matched_qeval"])):
                pure_status,_ = evaluate(chosen,names,losses,dense)
                counts[name+"_point_"+pure_status] += 1
                counts[name+"_point_disagreement"] += p != chosen
                join("point_vs_"+name,status=="adequate",pure_status=="adequate",counts)
            for m, choices in released.items():
                counts[m+"_release"] += bool(choices)
                counts[m+"_eligible_actions"] += len(choices)
                for a in choices:
                    base.require(evaluate(a,names,losses,dense)[0] == "adequate",
                                 f"Mixed certificate fails guarded validation: {key}/{scope}/{label}/{m}/{a}")
                for b, other in baseline.items():
                    join(m+"_vs_"+b,bool(choices),bool(other),counts)
            for b, other in baseline.items():
                counts["pure_"+b+"_release"] += bool(other)
            if bool(released["avx2"]) != bool(baseline["avx2"]):
                changes.append(dict(menu=label, mixed_avx2=released["avx2"], pure_avx2=baseline["avx2"]))
            if which != "census" or status != "adequate" or old["matched_qeval"] != p:
                ledger.append(dict(menu=label,point=p,dense_regret=regret,status=status,
                                   qeval_point=old["matched_qeval"],mixed_eligible=released))
        report[scope] = dict(counts=dict(counts),max_point_gap_error=float(max_error),
                             bytes=record["bytes"] if scope=="all" else size,point_audit=ledger,
                             changed_avx2_releases=changes)
    return report


def all_scopes():
    protocol = (HERE/"PROTOCOL.md").read_bytes().replace(b"\r\n", b"\n")
    base.require(hashlib.sha256(protocol).hexdigest() == "134d9a843c7506918ac074e7383823fe1da3cb44831ac02ecb2c5e935113e882",
                 "Mixed protocol differs from its registered Git text")
    return {(panel,family):summarize(panel,family) for panel in ("census","panel1","panel2")
            for family in base.FAMILIES}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", type=Path, help="Write or verify the full per-scope checks and cross-tabs")
    args = p.parse_args()
    results = all_scopes()
    for (panel,family), scopes in results.items():
        c = Counter(scopes["all"]["counts"])
        print(panel, family, "menus",c["menus"],"point adequate",c["point_adequate"],
              "offset",c["offset_release"],"AVX2",c["avx2_release"],"AVX2 vs pure AVX2 (gained/lost)",
              c["avx2_vs_avx2/mixed_only"],c["avx2_vs_avx2/pure_only"])
    if args.json:
        data = {"/".join(k):v for k,v in results.items()}
        raw = (json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
        if args.json.exists():
            base.require(args.json.read_bytes()==raw,"Existing mixed ledger differs")
        else:
            with args.json.open("xb") as f:
                f.write(raw)


if __name__ == "__main__":
    main()

