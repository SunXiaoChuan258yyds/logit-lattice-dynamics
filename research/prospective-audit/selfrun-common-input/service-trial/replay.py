"""Recover the Gemma trial decisions from frozen endpoints using the Python standard library."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
GAMMA = Fraction(1, 10000)
KINDS = ("native", "pure", "mixed")
SINGLE = "IQ4_NL/Q4_0/Q4_K_S"
MATCHED = "IQ4_NL/Q3_K_M"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def mean(xs):
    return math.fsum(xs) / len(xs)


def interval_mean(values):
    return [math.nextafter(math.nextafter(math.fsum(x[i] for x in values), direction)
                           / len(values), direction)
            for i,direction in enumerate((-math.inf, math.inf))]


def collapse(base, header, indices):
    result = {}
    for k, rows in base.items():
        lo,hi = interval_mean([rows[i] for i in indices])
        if k in header:
            lo2,hi2 = interval_mean([header[k][i] for i in indices])
            lo,hi = max(lo,lo2), min(hi,hi2)
        assert lo <= hi
        result[k] = [lo,hi]
    return result


def directed(bounds, a, b):
    if a == b:
        return [0., 0.]
    if a < b:
        return bounds[a + "/" + b]
    lo,hi = bounds[b + "/" + a]
    return [-hi,-lo]


def eligible(bounds, names):
    worst = {a:max(directed(bounds,a,b)[1] for b in names) for a in names}
    good = sorted((a for a in names if Fraction(worst[a]) <= GAMMA), key=lambda a:(worst[a],a))
    return good, min(worst.values())


def classify(bounds, choice, names):
    lo = max(directed(bounds,choice,b)[0] for b in names)
    hi = max(directed(bounds,choice,b)[1] for b in names)
    if Fraction(hi) <= GAMMA:
        return "within"
    if Fraction(lo) > GAMMA:
        return "wrong"
    return "unresolved"


def summarize_scope(indices, cells, truth, menus, prices, leaveout=None):
    result = {}
    dense_rows = [truth[i] for i in indices]
    names = sorted(prices)
    kl = {n:mean([row["kl"][n] for row in dense_rows]) for n in names}
    truth_bounds = {k:interval_mean([row["contrasts"][k] for row in dense_rows])
                    for k in dense_rows[0]["contrasts"]}
    for key,group in menus.items():
        best = min(group,key=lambda a:(kl[a],a))
        exact = all(a == best or directed(truth_bounds,best,a)[1] < 0 for a in group)
        cheapest = min(group,key=lambda n:(prices[n],n))
        result[key] = dict(winner=best, verified_unique=exact, lowest_bytes=cheapest,
                           cheapest_regret=kl[cheapest]-kl[best], methods={})
    for kind in KINDS:
        src = cells[kind]
        cert = src["certificate"]
        bounds = collapse(cert["row_base"], cert["row_header"], indices)
        declared = cert if leaveout is None else src["leaveout"][leaveout]
        assert bounds == declared["bounds"]
        point = src["point"]
        scores = {a:mean([r[i] for i in indices]) for a,r in point["rows"].items()}
        if leaveout is None:
            assert scores == point["scores"]
        picks = point["picks"] if leaveout is None else declared["picks"]
        ablation = cert.get("single_field")
        old = collapse(cert["row_base"], ablation["row_header"], indices) if ablation else None
        if old is not None and leaveout is None:
            assert old == ablation["bounds"]
        for key, group in menus.items():
            valid, tolerance = eligible(bounds, group)
            assert valid == declared["eligible"][key]
            point_choice = min(group,key=lambda a:(scores[a],a))
            assert point_choice == picks[key]
            assert all(classify(truth_bounds,a,group)=="within" for a in valid)
            result[key]["methods"][kind] = dict(eligible=valid, required_tolerance=tolerance,
                point_choice=point_choice, point_status=classify(truth_bounds,point_choice,group),
                point_excess=kl[point_choice]-kl[result[key]["winner"]])
            if old is not None:
                prior,_ = eligible(old,group)
                assert set(prior) <= set(valid) or any(bounds[k] != old[k] for k in bounds)
                if leaveout is None:
                    assert prior == ablation["eligible"][key]
                result[key]["methods"][kind]["field_off"] = prior
    return dict(kl=kl, menus=result)


def replay():
    records = HERE/"records"
    forecast_path = records/"forecast.json"
    f, t = read(forecast_path),read(records/"dense.json")
    assert digest(forecast_path) == t["forecast_sha256"]
    assert digest(records/"seal.json") == f["seal_sha256"]
    assert digest(HERE/"acquisition/sources.json") == t["source_sha256"]
    objects = read(HERE/"acquisition/sources.json")["objects"]
    prices = {k:v["size"] for k,v in objects.items() if k!="teacher"}
    assert prices["IQ4_NL"] == prices["Q3_K_M"] and len(set(f["candidates"].values())) == 7
    assert f["candidates"] == t["candidates"] and t["teacher_sha256"] == read(records/"seal.json")["teacher_sha256"]
    menus = {"/".join(g):list(g) for g in combinations(sorted(prices),3)}
    menus[MATCHED] = MATCHED.split("/")
    assert menus == f["menus"]
    output = {}
    for panel_idx,(panel,cells) in enumerate(f["panels"].items()):
        assert set(cells) == set(KINDS)
        start = panel_idx*12
        full = list(range(12))
        truth = t["rows"][start:start+12]
        docs = [r["doc"] for r in truth[::2]]
        for kind in KINDS:
            src = cells[kind]
            assert src["indices"] == list(range(start,start+12)) and src["documents"] == docs
            c = src["certificate"]
            rowmaps = [c["row_base"],c["row_header"],c.get("single_field",{}).get("row_header",{})]
            for rowmap in rowmaps:
                if not rowmap:
                    continue
                assert set(rowmap)==set(truth[0]["contrasts"])
                for k,values in rowmap.items():
                    assert len(values) == 12
                    for row,(lo,hi) in zip(truth,values):
                        dl,du = row["contrasts"][k]
                        assert lo <= dl <= du <= hi, (panel,kind,k,row["index"])
        output[panel] = summarize_scope(full,cells,truth,menus,prices)
        output[panel]["leaveout"] = {doc:summarize_scope([i for i in full if i//2!=j],cells,truth,menus,prices,doc)
                                     for j,doc in enumerate(docs)}
    return output


def rates(data):
    triples = [d for k,d in data["menus"].items() if k != MATCHED]
    return {kind:sum(bool(x["methods"][kind]["eligible"]) for x in triples) for kind in KINDS}


def main():
    obs = replay()
    print("panel    native  pure  mixed   mixed-only-v-pure  pure-only-v-mixed   point-errors(N/P/M)")
    for panel,x in obs.items():
        counts = rates(x)
        triples = [d for k,d in x["menus"].items() if k!=MATCHED]
        plus = sum(bool(d["methods"]["mixed"]["eligible"]) and not d["methods"]["pure"]["eligible"] for d in triples)
        minus = sum(bool(d["methods"]["pure"]["eligible"]) and not d["methods"]["mixed"]["eligible"] for d in triples)
        errors = [sum(d["methods"][k]["point_status"]=="wrong" for d in triples) for k in KINDS]
        print(panel,*(counts[k] for k in KINDS),plus,minus,*errors)
        print("  delete one document", {k:[min(a),max(a)] for k in KINDS
              for a in [[rates(y)[k] for y in x["leaveout"].values()]]})
        print("  matched byte pair", x["menus"][MATCHED]["winner"],
              {k:x["menus"][MATCHED]["methods"][k]["eligible"] for k in KINDS})
    return obs


if __name__ == "__main__":
    main()
