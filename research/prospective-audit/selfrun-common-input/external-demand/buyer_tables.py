"""Hard-cap decisions and deployable reader intervals for the two public workloads."""
from fractions import Fraction
from decimal import Decimal, ROUND_FLOOR, ROUND_CEILING, localcontext
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
SAMPLES="native-sufficiency/sample-workload"
FLASH_TRANSFER="flash-next/count-transfer"
RANDOM="native-sufficiency/random-workload"
CONFIDENCE="native-sufficiency/count-confidence"



def read(path):
    return json.loads((HERE/path).read_bytes())


def sha(path):
    return hashlib.sha256((HERE/path).read_bytes()).hexdigest()


def check(ok,why):
    if not ok:
        raise ValueError(why)


def rat(x):
    return Fraction(int(x["numerator"]),int(x["denominator"]))


def reproduce_metrics(draws,truth,record):
    check(len(draws)==128 and truth!=0 and all(map(math.isfinite,draws)),"incomplete cap/menu realizations")
    flips=sum(x*truth<0 for x in draws)
    ties=draws.count(0)
    mae=math.fsum(abs(x-truth) for x in draws)/128
    check(flips==record["strict_flips"] and ties==record["ties"] and
          math.isclose(mae,record.get("MAE",record.get("mean_absolute_error")),rel_tol=2e-12,abs_tol=2e-18),
          "capped realized error differs from underlying draw vector")
    return flips,mae


def hard_caps(table):
    for base in (SAMPLES,FLASH_TRANSFER,SAMPLES+"/multinomial",FLASH_TRANSFER+"/multinomial"):
        receipt=read(base+"/verification.json")
        check(sha(base+"/results.json")==receipt.get("result_sha256",receipt.get("results_sha256")),
              "physical reference results differ: "+base)
    qwen,flash=read(SAMPLES+"/results.json"),read(FLASH_TRANSFER+"/results.json")
    qbase=read(RANDOM+"/results.json")
    converted=[]
    for source,label,base,mult,rounding,sizes in (
        ("Qwen","3 pooled",qwen,read(SAMPLES+"/multinomial/results.json"),read(SAMPLES+"/count-fallback.json"),
         read(SAMPLES+"/count-size-audit.json")["sizes"]),
        ("Flash","1 pooled + 10 documents",flash,read(FLASH_TRANSFER+"/multinomial/results.json"),
         read(FLASH_TRANSFER+"/multinomial/control-sizes.json")["caps"],read(FLASH_TRANSFER+"/multinomial/control-sizes.json")["wire_bytes"])):
        for cap_key,compressed in mult["capped"].items():
            cap=int(cap_key)
            fallback=rounding[cap_key]
            kept=[n<=cap for n in sizes]
            fallback_n=kept.count(False)
            check(fallback["nearest_fallback"]==fallback_n and len(kept)==128,"capped rule count")
            if source=="Qwen":
                control=qbase["archives"][1]["bytes"]
                old=[x for x in base["results"] if x["cap"]==cap]
                ordered_bytes=[next(x["actual_bytes"] for x in base["archives"] if x["cap"]==cap)]*128
                compressed_rows=compressed["menus"]
                round_rows=fallback["menus"]
                pairs=[x["pair"] for x in qbase["pairs"]]
                check(all([v["pair"] for v in arr]==pairs for arr in (old,compressed_rows,round_rows)),"menu order")
                names=["/".join(k) for k in pairs]
                truths=[float(rat(x["machine"])) for x in qbase["pairs"]]
                redraw=[(x["estimated_contrasts"],x["physical_nearest"]["contrast"]["value"]) for x in qbase["pairs"]]
                bought=fallback["output_bytes"]
            else:
                names=["all",*sorted(k for k in base["scopes"] if k!="all")]
                check(len(names)==11,"Flash document coverage")
                control=base["archives"]["nearest"]["bytes"]
                key=next(k for k in ("sample_count_budget","sample_nearest_budget") if base["archives"][k]["cap"]==cap)
                old=[base["scopes"][scope]["methods"][key] for scope in names]
                ordered_bytes=[base["archives"][key]["bytes"]]*128
                compressed_rows=[compressed["scopes"][k] for k in names]
                round_rows=[fallback["scopes"][k] for k in names]
                truths=[float(rat(x["native"])) for x in old]
                selected=[base["scopes"][k]["methods"] for k in names]
                redraw=[(r["count"]["estimated_contrasts"],r["nearest"]["first_physical"]["value"]) for r in selected]
                bought=fallback["wire_bytes"]
            check(bought==[n if yes else control for yes,n in zip(kept,sizes)],"incorrect fallback charge")
            cout=compressed["wire_bytes"]
            for i,rate in enumerate(compressed["selection"]):
                selected=mult["fixed"][str(rate)]
                check(cout[i]==selected["wire_bytes"][i] and compressed["wire_sha256"][i]==selected["wire_sha256"][i],
                      "hard-cap histogram identity")
            for writer,charges,stats,draws,fallbacks in (
                ("ordered 18-bit IDs",ordered_bytes,old,[x["estimated_contrasts"] for x in old],"n/a"),
                ("categorical histogram",cout,compressed_rows,[x["draws"] for x in compressed_rows],"n/a"),
                ("stochastic, else nearest",bought,round_rows,
                 [[ys[i] if yes else near for i,yes in enumerate(kept)] for ys,near in redraw],fallback_n)):
                check(len(charges)==128 and max(charges)<=cap,"hard cap exceeded")
                measured=[reproduce_metrics(xs,g,s) for xs,g,s in zip(draws,truths,stats)]
                pool=measured[:3] if source=="Qwen" else measured[:1]
                docs=[] if source=="Qwen" else measured[1:]
                # Qwen pooled slots follow target/naive, target-B/bartowski, target-U/unsloth.
                doc_mae=[mae for _,mae in docs]
                converted.append([source,label,cap,writer,f"{min(charges)}-{max(charges)}",fallbacks,
                                  " / ".join(str(f) for f,_ in pool)," / ".join(f"{e:.8f}" for _,e in pool),
                                  f"{sum(f for f,_ in docs)}/1280" if docs else "n/a",
                                  f"{min(doc_mae):.8f}-{max(doc_mae):.8f}" if docs else "n/a"])
    table("Two hard caps per source, realized choice and contrast error across 128 writes",
          ["Source","Requests","Cap B","Writer","Measured B, min-max","Nearest fallback / 128",
           "Pooled flips / 128 each","Pooled MAE nat (Qwen target / B / U)","Document flips / draws",
           "Document MAE range, nat"],converted)


def checked_status(interval,truth):
    lo,hi=rat(interval["lower"]),rat(interval["upper"])
    strict="B" if lo>0 else "A" if hi<0 else None
    eligible=({"A"} if hi<Fraction(1,10000) else set())|({"B"} if lo>-Fraction(1,10000) else set())
    choice=interval["gamma_choice"]
    check(strict==interval["strict_winner"] and ((choice in eligible) if eligible else choice is None),
          "strict winner or tolerance decision disagrees with endpoints")
    return int(strict is not None),int(choice is not None),int(lo<=truth<=hi)


def outward(record,rounding):
    x=rat(record)
    with localcontext() as ctx:
        ctx.prec=80
        return str((Decimal(x.numerator)/Decimal(x.denominator)).quantize(Decimal(".000000000000000001"),
                                                                        rounding=rounding))


def reader_decisions(table):
    primary,old=read(CONFIDENCE+"/intervals.json"),read(CONFIDENCE+"/validation.json")
    sup,review=read(CONFIDENCE+"/categorical-intervals.json"),read(CONFIDENCE+"/categorical-validation.json")
    for name,receipt in (("intervals.json",old),("categorical-intervals.json",review)):
        check(receipt["intervals_sha256"]==sha(CONFIDENCE+"/"+name),"reader output fingerprint")
    cases=list(primary["requests"])
    check(len(cases)==14 and set(cases)==set(sup["requests"])==set(old["post_issue_truth_checks"]),"reader requests")
    truth={"qwen/"+"-".join(p["pair"]):rat(p["machine"]) for p in read(RANDOM+"/results.json")["pairs"]}
    truth.update({"flash/"+k:rat(v["methods"]["count"]["native"]) for k,v in read(FLASH_TRANSFER+"/results.json")["scopes"].items()})
    for source,arc in primary["archives"].items():
        check(sha(CONFIDENCE+"/"+arc["file"])==arc["sha256"],"count message fingerprint")
        for rate,physical in sup["archives"][source].items():
            check(sha(f"{CONFIDENCE}/{source}-{rate}.catcert")==physical["sha256"] and
                  physical["bytes"]==physical["unaugmented_bytes"]+4,"categorical charged physical message")
    rows=[]
    for method,cap,family,label in (("vocabulary_mean","first",14,"coordinate rounding, vocabulary mean"),
                                    ("vocabulary_mean","first",28,"coordinate rounding, vocabulary mean"),
                                    ("midranges","first",28,"coordinate rounding, midranges"),
                                    ("hoeffding","310400",128,"histogram, stratified Hoeffding"),
                                    ("empirical_bernstein","310400",128,"histogram, empirical Bernstein"),
                                    ("hoeffding","155200",128,"histogram, stratified Hoeffding"),
                                    ("empirical_bernstein","155200",128,"histogram, empirical Bernstein")):
        outcomes=[]
        for k in cases:
            if cap=="first":
                s=primary["requests"][k]["methods"][method]["intervals"][str(family)]
            else:
                s=sup["requests"][k][cap]["intervals"][str(family)][method]
            check(float(truth[k])==old["post_issue_truth_checks"][k]["actual_native"],"native mean in panel")
            outcomes.append(checked_status(s,truth[k]))
        strict,released,covered=map(sum,zip(*outcomes))
        charged=[(primary["archives"][s] if cap=="first" else sup["archives"][s][cap])["bytes"] for s in ("qwen","flash")]
        rows.append(["3 Qwen + 11 Flash",label,cap,f"{charged[0]} / {charged[1]}",family,14,strict,released,covered,
                     "n/a","n/a","n/a","n/a"])
    paid,buyer,verified=map(read,(CONFIDENCE+"/live/write.json",CONFIDENCE+"/live/buyer.json",CONFIDENCE+"/live/verification.json"))
    check(sha(CONFIDENCE+"/live/first.qcert")==buyer["archive_sha256"]==paid["sha256"]==verified["message_sha256"] and
          sha(CONFIDENCE+"/live/buyer.json")==verified["buyer_sha256"] and buyer["family"]==14 and paid["rows"]==383,
          "prospective single-write identity")
    check(len(buyer["pairs"])==3 and set(buyer["pairs"])==set(verified["checks"]),"fresh menu coverage")
    means={}
    for tag,binding in buyer["candidate_bindings"].items():
        scores=read("cross-evaluator/scores/"+tag+".json")
        chunk=[x for x in scores["rows"] if x["chunk"]==binding["original_chunk"]]
        check(len(chunk)==383 and len({r["position"] for r in chunk})==383,"fresh score positions")
        means[tag]=sum(Fraction(r["kld"]) for r in chunk)/383
    for name,v in verified["checks"].items():
        a,b=name.split("/")
        gap=means[a]-means[b]
        m=buyer["pairs"][name]["methods"][buyer["center"]]
        s=m["intervals"][str(buyer["family"])]
        strict,released,covered=checked_status(s,gap)
        check(float(rat(s["lower"]))==v["lower"] and float(rat(s["upper"]))==v["upper"] and
              float(gap)==v["native_contrast"] and
              v["strict_reader"]==s["strict_winner"] and bool(covered)==v["covers"] and
              bool(released)==v["regret_below_tolerance"],"fresh physical interval")
        rows.append([name,"same new 383-row archive",paid["Q"],paid["bytes"],buyer["family"],1,strict,released,covered,
                     f"{float(gap):+.12f}",outward(s["lower"],ROUND_FLOOR),outward(s["upper"],ROUND_CEILING),s["strict_winner"]])
    table("Writer-coin 95% decisions on fixed requests and three menus from one new write (A minus B, nat)",
          ["Scope","Reader","Rate or first message","Charged B (Qwen / Flash for panel)","Family size","Requests",
           "Strict","Excess < 0.0001","Contain native G","Native G","Interval lower","Interval upper","Selected file"],rows)
