"""Independent read-only rebuild of Qwen decisions and byte charges from published data."""
import argparse
import csv
import hashlib
import json
import math
import sys
from itertools import combinations
from pathlib import Path


HERE = Path(__file__).resolve().parent
G = .0001
V = 248320
W = (4,6,8,12,16)
N = 96
S = 1 << 40
HEAD = N*512*12
QEVAL = N*(128*12+4)
DEN = N*S


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def need(value, label):
    if not value:
        raise ValueError("Verification failed: " + label)


def eq(actual, expected, label):
    if isinstance(expected, dict):
        need(isinstance(actual, dict), label)
        for k,v in expected.items():
            eq(actual[k],v,f"{label}/{k}")
    elif isinstance(expected,(tuple,list)):
        need(isinstance(actual,(tuple,list)) and len(actual)==len(expected),label+" length")
        for i,(a,b) in enumerate(zip(actual,expected)):
            eq(a,b,f"{label}/{i}")
    elif isinstance(expected,float):
        need(math.isclose(actual,expected,rel_tol=2e-13,abs_tol=3e-14),f"{label}: {actual} vs {expected}")
    else:
        need(actual==expected,f"{label}: {actual} vs {expected}")


def prefix_bytes(b):
    return 44+N*8+N*V*b//8


def risk(intervals, action, feasible):
    rivals = []
    for other in feasible:
        if other==action:
            continue
        left,right = sorted((action,other))
        lo,hi = intervals[left+"/"+right]
        rivals.append(hi if left==action else -lo)
    return max([0.,*rivals])


def verify_track(track, requests, selector, pred, label):
    top = pred["strict_top512"]["upper_ticks"]
    sparse_ticks = max(top[a][j] for a,group in requests for j in group)
    by_bits = {str(b):max(risk(pred["native"][f"prefix-{b}"]["pair_intervals"],a,group)
                          for a,group in requests) for b in W}
    sparse_ok = sparse_ticks<=DEN//10000
    eq(track,{"sparse_upper_ticks":sparse_ticks,"sparse_upper":sparse_ticks/DEN,"sparse_certified":sparse_ok,
              "native_upper_by_bits":by_bits},label)
    trivial = all(len(g)==1 for _,g in requests)
    first = next((b for b in W if by_bits[str(b)]<=G),None)
    for rule in ("sparse_only","native_progressive","sparse_then_progressive","sparse_then_8"):
        sparse_pay = HEAD if rule!="native_progressive" else 0
        native_paid = 0
        if trivial:
            passed,where,sparse_pay = True,"singleton",0
        elif rule=="sparse_only" or (sparse_pay and sparse_ok):
            passed,where = sparse_ok,"top512"
        else:
            depth = 8 if rule=="sparse_then_8" else first or 16
            passed,where,native_paid = by_bits[str(depth)]<=G,f"prefix-{depth}",prefix_bytes(depth)
        cost = sparse_pay+native_paid
        selection = 0 if trivial else (QEVAL if selector=="qeval128" else HEAD-sparse_pay)
        eq(track["policies"][rule],{"certified":passed,"censored":not passed,"stop":where,
           "top512_bytes":sparse_pay,"native_prefix_bytes":native_paid,"proof_bytes_given_action":cost,
           "bytes_including_action_selection":cost+selection},label+"/"+rule)
    return first


def native_checks(pred, out, truth, ids):
    names = sorted(truth)
    pairs = list(combinations(names,2))
    intervals = {m:c["pair_intervals"] for m,c in pred["native"].items()}
    need(set(intervals)=={*[f"{m}-{b}" for b in W for m in ("prefix","matched-rows")],"native16-16"},"11 native methods")
    intervals["strict_top512"] = pred["strict_top512"]["pair_intervals"]
    ordered_docs = sorted(ids,key=lambda d:(hashlib.sha256(("native-byte-v1|qwen3.5-0.8b|simplewiki|"+d).encode()).digest(),d))
    for method,bounds in intervals.items():
        need(set(bounds)=={a+"/"+b for a,b in pairs},method+" pair keys")
        strict = []
        for a,b in pairs:
            key = a+"/"+b
            low,high = bounds[key]
            actual = truth[a]-truth[b]
            need(low<=actual<=high,f"{method}/{key} interval containment")
            if high<0 or low>0:
                strict.append(key)
        cert = sorted(n for n in names if risk(bounds,n,names)<=G)
        rr = out["strict_top512"] if method=="strict_top512" else out["native"][method]
        eq(rr,{"pairs":10,"strict_decided_count":len(strict),"strict_decided_pairs":strict,"coverage_misses":[],
           "strict_wrong_pairs":[],"certified_gamma_actions":cert,"false_gamma_actions":[]},method)
        if method=="strict_top512":
            continue
        cache = pred["native"][method]
        bit = int(method.rsplit("-",1)[1])
        capacity = prefix_bytes(bit)
        if method.startswith(("matched","native16")):
            stride = 8+2*V
            docs = min(24,(capacity-44)//(4*stride))
            cost = 44+docs*4*stride
            eq(cache,{"read_documents":ordered_docs[:docs],"opened_rows":4*docs},method+" rows")
        else:
            cost = capacity
        eq(cache,{"certified_gamma_actions":cert,"bytes_read":cost,"byte_cap":capacity},method+" cache")
        eq(rr["bytes_read"],cost,method+" cost")
    return len(intervals)*len(pairs)


def maximum_reader(prediction_path, pred, truth):
    x = load(prediction_path.with_name("maximum-predictions.json"))
    eq(x["base_prediction_sha256"], sha(prediction_path), "maximum reader lock")
    levels = x["download_thresholds"]
    eq([r["feasible"] for r in levels], [r["feasible"] for r in pred["gguf_frontier"]["levels"]], "maximum-reader threshold groups")
    for level in levels:
        group = level["feasible"]
        for w in W:
            baseline = pred["native"][f"prefix-{w}"]["pair_intervals"]
            packet = x["maximum_pair_bounds_by_bits"][str(w)]
            eq(packet["bytes"], prefix_bytes(w), "physical maximum-reader bytes")
            reported = level["by_bits"][str(w)]
            for which, endpoints in (("old",baseline), ("new",packet["physical_pair_intervals"])):
                upper = {name:risk(endpoints,name,group) for name in group}
                pairs = [a+"/"+b for a,b in combinations(sorted(group),2)]
                strict = {}
                for k in pairs:
                    a,b = k.split("/")
                    lo,hi = endpoints[k]
                    need(lo <= truth[a]-truth[b] <= hi, "nested true gap "+k)
                    if hi < 0 or lo > 0:
                        strict[k] = -1 if hi < 0 else 1
                eq(reported[which], {"upper_regret":upper, "guaranteed":sorted(n for n in group if upper[n] <= G),
                   "strict":strict, "strict_count":len(strict),
                   "sum_interval_widths":math.fsum(endpoints[k][1]-endpoints[k][0] for k in pairs)}, "maximum enclosure")
            gain = sorted(set(reported["new"]["guaranteed"])-set(reported["old"]["guaranteed"]))
            eq(reported["gained_actions"], gain, "maximum-reader actions gained")
        for which in ("old","new"):
            for selector, name in level["selectors"].items():
                rec = level["first_certificate"][which][selector]
                if name is None:
                    need(rec is None, "unavailable selector")
                    continue
                bits = 0 if len(group)==1 else next((w for w in W if name in level["by_bits"][str(w)][which]["guaranteed"]),None)
                eq(rec, {"first_bits":bits,"total_native_bytes":0 if bits==0 else prefix_bytes(bits or 16)}, "first certified width")
    print("All 25 nested budgets and widths checked for two physical readers.")


def fp32(pred,out,truth,ids,names):
    top = pred["strict_top512"]
    j = names.index(pred["primary"]["uniform_incumbent"])
    k = names.index(top["uniform_runner_up"])
    docs = top["article_upper_ticks_in_manifest_order"]
    order = sorted(range(len(ids)),key=lambda i:(-docs[i][j][k]-docs[i][k][j],ids[i]))
    eq(top["registered_article_order"],[ids[i] for i in order],"sparse order")
    evidence = out["primary"]["registered_fp32_accounting"]
    opened = evidence["sparse_then_fp32"]
    events = opened["events"]
    trajectory = opened["upper_ticks_after_each_budget"]
    first = [sum(d[j][k] for d in docs) for k in range(len(names))]
    eq(trajectory[0],first,"starting sparse costs")
    need(len(trajectory)==len(events)+1 and len(events)<=24,"number of acquisitions")
    for step,e in enumerate(events):
        i = order[step]
        eq(e,{"article":ids[i],"bytes":16*V},"sparse acquisition")
        need(max(trajectory[step])>DEN//10000,"opening after a certificate")
        for idx,n in enumerate(names):
            new = trajectory[step+1][idx]-trajectory[step][idx]+docs[i][j][idx]
            actual = (truth[ids[i]][names[j]]-truth[ids[i]][n])*(4*S)
            need(actual-.01<=new<=docs[i][j][idx],"observed acquisition bound")
    stopped = max(trajectory[-1])<=DEN//10000
    need(stopped or len(events)==24,"incomplete sparse search")
    eq(opened,{"certified":stopped,"censored":not stopped,"opened_articles":len(events),"teacher_bytes":HEAD+len(events)*16*V},"sparse FP32 total")
    prefix = pred["primary"]["policies"]["sparse_then_progressive"]
    fallback = not prefix["certified"]
    eq(evidence["sparse_then_progressive_then_fp32"],{"enters_fp32_fallback":fallback,
       "certified":not fallback or stopped,"opened_articles":len(events) if fallback else 0,
       "teacher_bytes":prefix["proof_bytes_given_action"]+(len(events)*16*V if fallback else 0),
       "events":events if fallback else []},"two-format final fallback")
    for policy,reads in pred["primary"]["physical_policy_reads"].items():
        eq(reads[0],{"file":"head512.bin","bytes":HEAD,"offset":0},"physical strict packet")
        end = 0
        for r in reads[1:]:
            eq(r,{"offset":end,"bytes":prefix_bytes(r["bits"])-end},"progressive range")
            end += r["bytes"]
        eq(sum(r["bytes"] for r in reads),pred["primary"]["policies"][policy]["proof_bytes_given_action"],"physical byte total")


def point_reader_table(native, point, truth, table):
    readers = dict(point)
    for method,c in native.items():
        for key in ("b13032_truncated_point_kl","bin_center_cross_entropy","projected_interval_midpoint"):
            if c[key]:
                readers[method+"/"+key] = c[key]
    summary = []
    for reader,scores in readers.items():
        records = []
        for r in table:
            group = r["eligible_files"].split("|")
            choice = min(group,key=lambda n:(scores[n],n))
            best = r["dense_winner"]
            records.append({"reader":reader,"gguf_budget_bytes":r["gguf_budget_bytes"],"files":len(group),
                            "point_choice":choice,"dense_winner":best,"regret":truth[choice]-truth[best],
                            "within_gamma":truth[choice]-truth[best]<=G,"agrees_dense_id":choice==best})
        correct = sum(r["agrees_dense_id"] for r in records if r["files"]>1)
        summary.extend({**r,"correct_nonsingleton_levels":correct} for r in records)
    return summary


def check_csv(path, table):
    if path.is_file():
        with path.open(encoding="utf-8-sig",newline="") as stream:
            csv_rows = list(csv.DictReader(stream))
        comparable = [{k:"" if v is None else str(v) for k,v in row.items()} for row in table]
        eq(csv_rows,comparable,path.name)


def verify(args):
    source, pred, out = load(args.inputs),load(args.predictions),load(args.results)
    need(sha(args.inputs)==pred["inputs_sha256"]["frozen_inputs"] and sha(args.predictions)==out["predictions_sha256"],"content seals")
    ids = [a["id"] for a in source["articles"]]
    names = sorted(set(source["models"])-{"teacher"})
    need(len(ids)==len(set(ids))==24 and len(names)==5 and pred["article_ids"]==ids,"manifest alignment")
    docs = out["per_article_dense_kl"]
    need(set(docs)==set(ids) and all(set(docs[i])==set(names) for i in ids),"dense article matrix")
    truth = {n:math.fsum(docs[i][n] for i in ids)/len(ids) for n in names}
    gaps = {a+"/"+b:truth[a]-truth[b] for a,b in combinations(names,2)}
    eq(out["mean_dense_kl"],truth,"dense means")
    eq(out["actual_pair_gaps_A_minus_B"],gaps,"dense pair gaps")
    count = native_checks(pred,out,truth,ids)
    top = pred["strict_top512"]
    doc_ticks = top["article_upper_ticks_in_manifest_order"]
    for i,a in enumerate(names):
        for j,b in enumerate(names):
            total = sum(d[i][j] for d in doc_ticks)
            eq(top["upper_ticks"][a][b],total,"sparse integer sum")
            if a<b:
                eq(top["pair_intervals"][a+"/"+b],[-top["upper_ticks"][b][a]/DEN,total/DEN],"sparse outward endpoints")
    point = {"uniform":{n:math.fsum(d[j] for d in top["per_article_uniform_kl"])/24 for j,n in enumerate(names)},
             "qeval128":{n:math.fsum(pred["qeval128"]["per_doc_scores"]["simplewiki"][i][n] for i in ids)/24 for n in names}}
    eq(top["mean_uniform_kl"],point["uniform"],"sparse article scores")
    eq(pred["qeval128"]["mean_kl"],point["qeval128"],"qeval article scores")
    rank = sorted(names,key=lambda n:(truth[n],n))
    full_action = min(names,key=lambda n:(point["uniform"][n],n))
    eq(pred["primary"]["uniform_incumbent"],full_action,"provisional file")
    eq(out,{"winner":rank[0],"runner_up":rank[1],"runner_up_gap":truth[rank[1]]-truth[rank[0]]},"full panel")
    sizes = {n:source["models"][n]["bytes"] for n in names}
    cutoffs = sorted(set(sizes.values()))
    pcurve,rcurve = pred["gguf_frontier"],out["gguf_frontier"]
    need(len(cutoffs)==len(pcurve["levels"])==len(rcurve["levels"]),"all download thresholds")
    requests = {k:[] for k in ("uniform","qeval128","global_uniform_when_feasible")}
    table = []
    for size,pr,rr in zip(cutoffs,pcurve["levels"],rcurve["levels"]):
        group = [n for n in names if sizes[n]<=size]
        grank = sorted(group,key=lambda n:(truth[n],n))
        best = grank[0]
        second = grank[1] if len(group)>1 else None
        gap = truth[second]-truth[best] if second else None
        shared = {"gguf_budget_bytes":size,"feasible":group,"global_uniform_feasible":full_action in group}
        eq(pr,shared,"budget")
        eq(rr,{**shared,"winner":best,"runner_up":second,"runner_up_gap":gap,"near_tie":gap<=5*G if second else None,
               "gap_le_gamma":gap<=G if second else None,"gamma_lt_gap_le_five_gamma":G<gap<=5*G if second else None},"dense frontier")
        actions = {}
        depths = {}
        for selector,scores in point.items():
            a = min(group,key=lambda n:(scores[n],n))
            regret = truth[a]-truth[best]
            actions[selector]=(a,regret)
            requests[selector].append((a,group))
            eq(pr["actions"][selector]["candidate"],a,"packet choice")
            eq(rr["actions"][selector],{"candidate":a,"choice":a,"regret":regret,"strict_error":regret>0,"material_error":regret>G},
               "revealed packet choice")
            d = verify_track(pr["actions"][selector],[(a,group)],selector,pred,"level/"+selector)
            verify_track(rr["actions"][selector],[(a,group)],selector,pred,"revealed level/"+selector)
            depths[selector]=d if second else 0
        if full_action in group:
            requests["global_uniform_when_feasible"].append((full_action,group))
            verify_track(pr["global_uniform"],[(full_action,group)],"uniform",pred,"fixed-action level")
        uniform,uniform_regret = actions["uniform"]
        qeval,qeval_regret = actions["qeval128"]
        fixed_at_eight = risk(pred["native"]["prefix-8"]["pair_intervals"],uniform,group)<=G
        matched_depth = next((b for b in W if risk(pred["native"][f"matched-rows-{b}"]["pair_intervals"],uniform,group)<=G),None)
        sparse_ok = max(top["upper_ticks"][uniform][r] for r in group)<=DEN//10000
        uniform_depth = depths["uniform"]
        table.append({"gguf_budget_bytes":size,"eligible_files":"|".join(group),"dense_winner":best,
                      "dense_runner_up":second,"dense_gap":gap,
                      "difficulty":("singleton" if not second else "gap_le_gamma" if gap<=G else
                                    "gamma_lt_gap_le_5gamma" if gap<=5*G else "gap_gt_5gamma"),
                      "uniform_action":uniform,"uniform_regret":uniform_regret,"qeval128_action":qeval,
                      "qeval128_regret":qeval_regret,"uniform_sparse_certified":sparse_ok,
                      "uniform_prefix8_certified":fixed_at_eight,"uniform_first_prefix_bits":uniform_depth,
                      "qeval128_first_prefix_bits":depths["qeval128"],
                      "uniform_first_matched_rows_budget_bits":matched_depth if second else 0,
                      "uniform_sparse_then_prefix_bytes":0 if not second else HEAD+(0 if sparse_ok else prefix_bytes(uniform_depth or 16)),
                      "uniform_sparse_then_prefix_certified":sparse_ok or uniform_depth is not None})
    for key,actions in requests.items():
        selector = "qeval128" if key=="qeval128" else "uniform"
        verify_track(pcurve["simultaneous"][key],actions,selector,pred,"curves/"+key)
        verify_track(rcurve["simultaneous"][key],actions,selector,pred,"revealed curves/"+key)
        worst = max(truth[a]-min(truth[n] for n in g) for a,g in actions)
        eq(rcurve["simultaneous"][key],{"max_dense_regret":worst,"dense_tolerance_met":worst<=G},"joint true regret")
    native = pred["native"]
    any_width,fixed_width = [],[]
    for b in W:
        winners = [n for n in names if risk(native[f"prefix-{b}"]["pair_intervals"],n,names)<=G]
        eq(pred["primary"]["prefix_by_bits"][str(b)],{"certified_actions":winners,"count":len(winners),
           "fixed_certified":full_action in winners,"any_certified":bool(winners)},"whole-library width")
        if winners:
            any_width.append(b)
        if full_action in winners:
            fixed_width.append(b)
    eq(pred["primary"],{"first_any_bits":min(any_width,default=None),"first_fixed_bits":min(fixed_width,default=None)},"first widths")
    full_gap = truth[rank[1]]-truth[rank[0]]
    eq(out["primary"],{"fixed_dense_regret":truth[full_action]-truth[rank[0]],
       "near_tolerance_and_8bit_fixed_certified":full_gap<=5*G and 8 in fixed_width,
       "dense_winner_gamma_certified_at_8":risk(native["prefix-8"]["pair_intervals"],rank[0],names)<=G},"primary endpoint")
    maximum_reader(args.predictions, pred, truth)
    fp32(pred,out,docs,ids,names)
    readers = point_reader_table(native, point, truth, table)
    if args.csv or args.points_csv:
        selected = readers if args.points_csv else table
        writer = csv.DictWriter(sys.stdout,fieldnames=list(selected[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(selected)
        return
    check_csv(args.results.parent/"gguf-frontier.csv",table)
    check_csv(args.results.parent/"point-readers.csv",readers)
    print("GGUF bytes | dense winner | runner-up gap | uniform/regret | qeval/regret | first bits (uniform/qeval)")
    for r in table:
        gap_text = "singleton" if r["dense_gap"] is None else format(r["dense_gap"],".9g")
        print(f"{r['gguf_budget_bytes']} | {r['dense_winner']} | {gap_text} | {r['uniform_action']}/{r['uniform_regret']:.7g} | "
              f"{r['qeval128_action']}/{r['qeval128_regret']:.7g} | {r['uniform_first_prefix_bits']}/{r['qeval128_first_prefix_bits']}")
    print(f"{count} pairwise intervals verified. Fixed first width {min(fixed_width,default=None)}; any first width {min(any_width,default=None)}.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg,default in [("inputs","inputs.json"),("predictions","predictions/predictions.json"),("results","results/results.json")]:
        parser.add_argument("--"+arg,type=Path,default=HERE/default)
    export = parser.add_mutually_exclusive_group()
    export.add_argument("--csv",action="store_true",help="Print the recomputed deployment frontier to standard output")
    export.add_argument("--points-csv",action="store_true",help="Print the point-reader choices at every deployment budget")
    verify(parser.parse_args())
