"""Common-input tables from 27 onward, generated from compact checked records with the standard library."""
from contextlib import redirect_stdout
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RANDOM = "native-sufficiency/random-workload"
BOUNDS = "native-sufficiency"
WHOLE = "native-holdout/whole-archive"
CROSSOVER = "cross-evaluator/ephemeral/crossover"

REQUIRED = {
    27: [f"{RANDOM}/{name}" for name in ("results.json","verification.json","archives.json","stochastic.rwc","nearest.rwc")],
    28: [f"{BOUNDS}/{name}" for name in ("bounded-machine.json","bounded-packing.json",
                                         "random-writer/certificate.json","random-writer/independent_check.py",
                                         "random-writer/random-lower/certificate.json","random-writer/random-lower/audit.py")],
    29: [f"{WHOLE}/{name}" for name in ("result.json","zstd.json","prediction.json","rows.csv.gz","chunks.json")]
        + ["native-holdout/demand-evidence.json.gz"],
    30: [f"{CROSSOVER}/{name}" for name in ("measured.json","summary.json","replay.py")]
        + ["cross-evaluator/ephemeral/measured.json","cross-evaluator/ephemeral/compare.py","cross-evaluator/benchmark.py"],
}
SAMPLES = "native-sufficiency/sample-workload"
FLASH_TRANSFER = "flash-next/count-transfer"
CONFIDENCE = "native-sufficiency/count-confidence"
CATALOGUE = CONFIDENCE+"/live/catalogue"
RATE = "native-sufficiency/random-writer/rate"
OCTOBER = CONFIDENCE+"/live/october"
REQUIRED.update({
    31:["buyer_tables.py"]+[f"{folder}/{name}" for folder,names in (
        (SAMPLES,("results.json","verification.json","count-fallback.json","count-size-audit.json")),
        (FLASH_TRANSFER,("results.json","verification.json")),(RANDOM,("results.json",)),
        (SAMPLES+"/multinomial",("results.json","verification.json")),
        (FLASH_TRANSFER+"/multinomial",("results.json","verification.json","control-sizes.json")))
        for name in names],
    32:["buyer_tables.py"]+[f"{CONFIDENCE}/{file}" for file in ("intervals.json","validation.json","categorical-intervals.json",
                                   "categorical-validation.json","qwen.qcert","flash.qcert","live/first.qcert",
                                   "live/buyer.json","live/write.json","live/verification.json")]
        +[f"{CONFIDENCE}/{s}-{rate}.catcert" for s in ("qwen","flash") for rate in (310400,155200,77600)]
        +[f"{CONFIDENCE}/flash-sample_{cap}_budget.catcert" for cap in ("count","nearest")]
        +[RANDOM+"/results.json",FLASH_TRANSFER+"/results.json"]
        +["cross-evaluator/scores/"+k+".json" for k in ("target","naive","target-B","bartowski","target-U","unsloth")],
    33:[f"{CATALOGUE}/{file}" for file in ("buyer.json","verification.json","verify.py")]
        +[f"{CONFIDENCE}/live/{file}" for file in ("first.qcert","write.json")]
        +[f"{RATE}/{file}" for file in ("catalogue_check.py","catalogue-native.json","dyadic/certificate.json")]
        +[f"cross-evaluator/{kind}/{k}.json" for kind in ("scores","forwards")
          for k in ("target","naive","target-B","bartowski","target-U","unsloth")],
    34:[f"{OCTOBER}/{file}" for file in ("verify.py","secondary.qcert","secondary-write.json","predictions.json",
                                          "weight.json","forward.json","native-rows.json","reveal.json")]
        +[CONFIDENCE+"/live/first.qcert","sources/maker-menus.json","sources/native-log-check.json"]
        +[f"sources/public/{run}_qwen3.5-4b--{name}--q4_k_m.kld.log.gz"
          for run,name in (("20261021T081756","bartowski"),("20261021T081235","unsloth"))],
})


GAME="finite-menu-game"
REACH="reachable-heads-dec"
REQUIRED.update({
    35:[GAME+"/game.py",GAME+"/certificate.json",REACH+"/finite.json",REACH+"/code.json",
        GAME+"/independent-audit/checked.json"],
    36:[GAME+"/native-cycles.json"],
})


BLOCK="block-holdout"
CONTROL=BLOCK+"/count-control"
REQUIRED.update({
    37:["heldout_tables.py"]+[BLOCK+"/"+s for s in ("verify_block.py","native-fields.f64.gz","predictions.json","results.json",
        "reveal.json","sealed.json","draw.json","weight.json","messages/82.qcert")]+[CONTROL+"/"+s for s in ("verify.py","scores.json","draws.json")],
    38:["heldout_tables.py"]+[BLOCK+"/"+s for s in ("block_tables.py","costs.json","speed/summarize_speed.py","speed/summary.json","timing.json","speed/timing.json")],
    39:["heldout_tables.py"]+[GAME+"/"+s for s in ("cross.json","transfer.py","transfer.json","cross_lower.py","cross-lower.json")],
    40:["heldout_tables.py",BLOCK+"/results.json",BLOCK+"/predictions.json"],
    41:["joint-release/"+k for k in ("replay.py","results.json","candidate-tops.json","messages/82.topid")],
    42:["pooled-transfer/"+k for k in ("results.json","verification.json","verify_pooled.py","mixture/transfer_lottery.py","mixture/frozen.json","mixture/transfer.json")],
    44:["joint-release/real-menus/"+k for k in ("verify.py","tops.json","results.json")] + [GAME+"/transfer.py",GAME+"/cross.json"],
    45:["joint-release/se-sensitivity/"+k for k in ("sensitivity.py","results.json")]+["sources/grouped-decisions/fle-measurements.json"],
    43:["native-holdout/paid-pilot/"+k for k in ("census.json","policy-results.json","decision.py","row-sizes.csv.gz",
        "raw-seal.json","devvexus-indexed-seal.json","ttindall-indexed-seal.json")],
})

NATURAL = 'natural-menu-audit/'
REQUIRED.update({
    46: [NATURAL+name for name in ('core_tables.py','replay.py','audit.json.gz','gemma/make_witness.py',
          'gemma/native-ledger.json','gemma/menu-results.json','gemma/doc08-witness.json','gemma/fresh-forwards.json',
          'gemma/independent-audit.json','gemma/all-cells.jsonl.gz','gemma/local-positive.jsonl.gz','gemma/material-certificates.jsonl.gz')]
        +[NATURAL+stem+ext for stem in ('gum',*(f'panel-{i:02d}' for i in range(1,9))) for ext in ('.json','.f64.gz')],
    47: [NATURAL+name for name in ('core_tables.py','gum.json','gum.f64.gz')]
        +[NATURAL+'gum-replica/'+name for name in ('check_decisions.py','gum-native.json','holdout-native.json','metadata-before-scores.json',
          'gum-decisions.json','holdout-decisions.json','gum-forwards.json','gum-score-check.json','verification.json')],
    48: [NATURAL+'core_tables.py']+[NATURAL+'pythia-choices/'+name for name in ('witness.py','witness.json','results.json',
          'known-teacher-results.json','count-check.json','losses.npz')],
    49: [NATURAL+'core_tables.py','sources/grouped-decisions/fle-measurements.json']
        +[NATURAL+'named-operator/'+name for name in ('independent.py','triangles.py','summary.json','verify.py')],
})

def read(path):
    return json.loads((HERE/path).read_bytes())


def digest(path):
    return hashlib.sha256((HERE/path).read_bytes()).hexdigest()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def module(name, relative):
    spec = importlib.util.spec_from_file_location(name,HERE/relative)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def fraction(record):
    return Fraction(int(record["numerator"]),int(record["denominator"]))


def integer_count_bits(n,k):
    # Robbins' upper and lower bounds on log(n!). Both enclose the same integer bit count.
    n,k,r = map(Decimal,(n,k,n-k))
    pi = Decimal("3.141592653589793238462643383279")
    core = sum(sign*(m+Decimal(".5"))*m.ln() for m,sign in ((n,1),(k,-1),(r,-1)))
    def correction(x):
        return Decimal(1)/x
    floor = core-(2*(pi+Decimal("1e-30"))).ln()/2+correction(12*n+1)-correction(12*k)-correction(12*r)
    ceil = core-(2*pi).ln()/2+correction(12*n)-correction(12*k+1)-correction(12*r+1)
    # Decimal.ln is correctly rounded; at precision 80 these expressions are below 10^8 in magnitude.
    lo = (floor/Decimal(2).ln()-Decimal("1e-50")).to_integral_value(rounding=ROUND_CEILING)
    hi = (ceil/Decimal(2).ln()+Decimal("1e-50")).to_integral_value(rounding=ROUND_CEILING)
    check(lo==hi,"binomial capacity integer is unresolved")
    return int(lo)


def random_accuracy(table):
    records = read(f"{RANDOM}/results.json")
    check(records["status"]=="complete" and records["rows"]==64 and records["draws"]==128, "random replay dimensions")
    verify = read(f"{RANDOM}/verification.json")
    check(digest(f"{RANDOM}/results.json")==verify["result_sha256"], "random workload result fingerprint")
    marks = {(r["archive"],tuple(r["pair"])):fraction(r) for r in verify["checked_exact_physical_contrasts"]}
    stored = read(f"{RANDOM}/archives.json")
    check(stored["archives"]==records["archives"] and len(marks)==6, "physical count receipts")
    for entry in records["archives"]:
        path = HERE/RANDOM/entry["file"]
        check(path.stat().st_size==entry["bytes"] and digest(path)==entry["sha256"], "physical count archive identity")
    groups = [g for g in read("cross-evaluator/encoded.json")["groups"] if g["frame"]=="sample"]
    exact_bytes = sum(g["effective_bytes"] for g in groups)
    check(exact_bytes==stored["effective_native_bytes"]==records["effective_bytes"], "exact packet charge")
    frame = read("cross-evaluator/ranges.json")
    sample = {(int(c),j) for c,jj in frame["sample"].items() for j in jj}
    menus = read("cross-evaluator/objects.json")["pairs"]
    check([x["pair"] for x in records["pairs"]]==menus and len(sample)==64, "registered candidate menus/sample")
    rows = []
    for x in records["pairs"]:
        pair = tuple(x["pair"])
        means = []
        for name in pair:
            scores = read(f"cross-evaluator/scores/{name}.json")["rows"]
            selected = [r for r in scores if (r["chunk"],r["position"]) in sample]
            check(len(selected)==len(sample), "sample score coverage")
            means.append(sum(Fraction(r["kld"]) for r in selected)/len(sample))
        truth = means[0]-means[1]
        check(truth==fraction(x["machine"]) and fraction(x["linear_expectation"])-truth==fraction(x["machine_bias"]),
              "mean scalar contrast or machine bias")
        check(math.isclose(math.sqrt(fraction(x["variance"])),x["std"],rel_tol=1e-14),"conditional standard deviation")
        draws = x["estimated_contrasts"]
        check(len(draws)==128 and all(map(math.isfinite,draws)), "incomplete count realizations")
        check(math.isclose(sum(abs(v-float(truth)) for v in draws)/128,x["mean_absolute_error"],rel_tol=1e-11),
              "realized absolute contrasts")
        stochastic,nearest = records["archives"]
        for method,wire,key in (("stochastic",stochastic,"physical_first"),("nearest",nearest,"physical_nearest")):
            actual = x[key]
            approx = fraction(actual["contrast"])
            check(approx==marks[wire["file"],pair], "independent physical reader contrast")
            randomized = method=="stochastic"
            metrics = (x["strict_flips"],x["ties"],x["regret_over_gamma"]) if randomized else (
                int(actual["strict_flip"]),int(actual["tie"]),int(actual["regret_over_gamma"]))
            rows.append([" / ".join(pair),method,wire["bytes"],f"{float(truth):+.9f}",f"{float(approx):+.9f}",
                         f"{x['std']:.3e}" if randomized else "n/a",
                         f"{x['mean_absolute_error']:.3e}" if randomized else f"{float(abs(approx-truth)):.3e}",
                         128 if randomized else 1," / ".join(map(str,metrics))])
        rows.append([" / ".join(pair),"exact native",exact_bytes,f"{float(truth):+.9f}",f"{float(truth):+.9f}",
                     "n/a","0",1,"0 / 0 / 0"])
    table("Count-cache accuracy on the 64 registered public positions",
          ["Matched files (A / B)","Writer","Archive B","Native A-B (nat)","Physical A-B (nat)",
           "Conditional SD (nat)","Mean absolute error (nat)","Realizations","Strict flips / ties / regret > 0.0001"],rows)


def capacity(table):
    physical = read(f"{BOUNDS}/bounded-machine.json")
    packing = read(f"{BOUNDS}/bounded-packing.json")["deterministic"]
    upper_cert = read(f"{BOUNDS}/random-writer/certificate.json")
    upper = upper_cert["rates"]["310400"]
    randomized = read(f"{BOUNDS}/random-writer/random-lower/certificate.json")
    n,v = randomized["N"],randomized["V"]
    check((n,v)==(physical["rows"],physical["vocab"])==(147838,248320), "capacity witness dimensions")
    check(physical["archive_fixed_bits_lower"]==packing["joint_archive_bits_lower"],"deterministic capacity")
    rate_check = module("core_count_certificate",f"{BOUNDS}/random-writer/independent_check.py")
    with localcontext() as ctx:
        ctx.prec = 80
        q = 310400
        cap = 101*q//100+v
        rank_bits = integer_count_bits(v+cap,v)
        sigma = (Decimal(71**2*v)/Decimal(4*q*q*n)).sqrt()
        expected = Decimal(upper_cert["two_action_machine_bias"])+sigma/2
        check((cap,rank_bits,rank_bits+64)==(upper["largest_sum"],upper["rank_bits"],upper["bits_per_row_with_mass64"])
              and abs(expected-Decimal(upper["cantelli_expected_regret"]))<Decimal("1e-65") and
              int(rate_check.packing_rate()*n*v)==packing["joint_archive_bits_lower"],"recomputed packing or integer code")
    lower_check = module("core_random_lower",f"{BOUNDS}/random-writer/random-lower/audit.py")
    delta = 2*lower_check.LAMBDA*Fraction(n+2,2**53-(n+2))
    check(lower_check.bound(delta)==randomized["rounded_average"],"recomputed randomized lower bound")
    width = read("cross-evaluator/ranges.json")["row_bytes"]*8
    check(width==16*(v+v%2)+64, "native word/header accounting")
    low = randomized["rounded_average"]["smoothed_entropy"]["bits_at_least"]
    high = upper["bits_per_row_with_mass64"]*n
    def row(style, direction, bits, evidence):
        side = ROUND_FLOOR if direction=="necessary" else ROUND_CEILING
        rate = (Decimal(bits)/Decimal(n*v)).quantize(Decimal("0.00000001"),rounding=side)
        return [style,direction,bits,rate,evidence]
    table("Fixed archive capacity for bounded future two-file menus at 0.0001 nat expected excess",
          ["Writer","Capacity","Bits, 147838 rows","Bits / vocabulary coordinate","Certificate"],[
              row("deterministic","necessary",packing["joint_archive_bits_lower"],"bounded native packing"),
              row("deterministic","sufficient",width*n,"literal rows including both FP32 header fields"),
              row("private randomized","necessary",low,"binary signs, rounded corpus means"),
              row("private randomized","sufficient",high,f"rounded integer weights, excess < {Decimal(upper['cantelli_expected_regret']).quantize(Decimal('0.000000001'),rounding=ROUND_CEILING)}"),
          ])


def whole_archive(table):
    result = read(f"{WHOLE}/result.json")
    pred = read(f"{WHOLE}/prediction.json")
    zstd = read(f"{WHOLE}/zstd.json")
    chunks = read(f"{WHOLE}/chunks.json")
    oid = result["source_sha256"]
    archive = result["archives"]
    check(pred["object_sha256"]==archive["lossless"]["restored_sha256"]==oid and pred["chunks"]==len(chunks)==100,
          "complete original object or chunk count")
    check(pred["rows"]==sum(r["rows"] for r in chunks)==25500 and pred["tool_sha256"]==result["tool_sha256"],
          "whole-archive row coverage and writer identity")
    check(digest(f"{WHOLE}/rows.csv.gz")==result["row_manifest_sha256"], "complete row receipt")
    with gzip.open(HERE/WHOLE/"rows.csv.gz","rt",encoding="ascii",newline="") as fp:
        rows = list(csv.DictReader(fp))
    check(len(rows)==len({(r["chunk"],r["position"]) for r in rows})==25500 and
          all(r["lossless_ok"]==r["effective_ok_all_three_arithmetics"]=="1" for r in rows),
          "physical score or byte restoration by row")
    base = result["all"]
    lossless,effective = base["full_bytes"],base["effective_bytes"]
    native = pred["source_bytes"]
    for key,total in (("lossless",lossless),("effective",effective)):
        check(sum(int(r[key+"_bytes"]) for r in rows)+pred["overhead"]==total==archive[key]["archive_bytes"],
              "whole-file sizes differ from row packets")
        check(all(x["inverse_sha256"]==archive[key]["restored_sha256"] for x in zstd["options"][key]["outputs"].values()),
              "Zstandard inverse did not match the corresponding complete archive")
    check(zstd["level"]==3 and zstd["frame_count_per_file"]==1 and base["native_bytes"]==native,
          "whole-file compression control")
    evidence = json.loads(gzip.decompress((HERE/"native-holdout/demand-evidence.json.gz").read_bytes()))
    runs = []
    for entry in evidence["halocline_runs"]:
        text = "\n".join(entry["evidence_lines"])
        check(oid in text,"historical run identity")
        for name in re.findall(r"^quality-(\S+): KLD mean [\d.]+.*?base PPL 7\.5257",text,re.M):
            check("exit 0 quality "+name in text,"incomplete published evaluation")
            runs.append((entry["url"],name))
    check(len(runs)==len(set(runs))==3 and sorted(name for _,name in runs)==["IQ4","Q6","Q6"],
          "historical counts of executions and candidate files")
    sizes = {"registered NKARCH1":(lossless,effective)}
    for mode in ("native","planes"):
        sizes["Zstd 3, "+mode] = tuple(zstd["options"][k]["outputs"][mode]["bytes"] for k in ("lossless","effective"))
    best = tuple(min(col)+1 for col in zip(*sizes.values()))
    check(best==tuple(zstd["best_by_class_with_one_byte"][k] for k in ("lossless","effective")),
          "paid compression-choice tag")
    sizes["smallest per class + one tag B"] = best
    rows = []
    for label,(full,eff) in sizes.items():
        diff = full-eff
        first = (full+eff)//diff+1 if diff>0 else "never"
        raw_first = (native+eff)//diff+1 if diff>0 else "never"
        if label in ("registered NKARCH1","smallest per class + one tag B"):
            rec = base if label=="registered NKARCH1" else zstd["best_by_class_accounting"]
            check(first==(rec["compressed_conversion_threshold"] or "never") and
                  raw_first==(rec["raw_conversion_threshold"] or "never"),"strict payback thresholds")
        k = len(runs)
        keep, convert, raw_convert = k*full, full+(k+1)*eff, native+(k+1)*eff
        rows.append([label,full,eff,f"{100*diff/full:.4f}",first,raw_first,
                     diff-full-eff,2*diff-full-eff,keep,convert,keep-convert,raw_convert,keep-raw_convert])
    table("Complete ttindall archive, three documented executions of two files and conditional scan costs",
          ["Representation","Lossless B","Effective B","Saved %","Payback scans (compressed input)",
           "Payback scans (raw input)","Net B at 1 shared scan","Net B at 2 scans","Keep and scan 3 times B",
           "Convert compressed, scan 3 times B","Net B at 3 scans","Convert raw, scan 3 times B",
           "Net B at 3 scans, raw input"],rows)


def crossover(table):
    replay = module("registered_crossover",f"{CROSSOVER}/replay.py")
    receipt = replay.reproduce()
    check(receipt==read(f"{CROSSOVER}/summary.json"), "crossed timing report differs from arm-level replay")
    def cell(x):
        return f"{x['median_saved_s']*1000:+.3f} ({x['positive_blocks']}/{len(x['block_s'])})"
    rows = []
    for frame,group in receipt["primary"].items():
        for reuse,pattern in (("shared","one_batch"),("separate","six_singletons")):
            for impl in ("legacy","new"):
                delta = cell(group[reuse]["new_minus_legacy"]) if impl=="new" else "n/a"
                reference = "raw reader" if impl=="legacy" else "direct view"
                rows.append([frame,impl+" vs "+reference,pattern,cell(group[reuse][impl]),delta,
                             "n/a","n/a","n/a","n/a"])
    for frame,group in receipt["secondary"].items():
        for pattern,horizons in group.items():
            def contrast(horizon,service):
                return cell(horizons[horizon]["comparisons"]["direct_minus_"+service])
            rows.append([frame,"new vs faster direct",pattern,contrast("first","purchase"),"n/a",
                         contrast("first","transient"),contrast("returning","transient"),
                         contrast("returning","paid"),contrast("two_batches","purchase")])
    table("Same-session crossover and three request groupings, median saved ms (positive blocks / 16)",
          ["Position frame","Implementation vs reference","Request grouping","First purchase","Paired new minus legacy",
           "First transient","Returning transient","Returning prepaid","Two batches, purchase"],rows)


def require_inputs(numbers):
    for number in numbers:
        if missing := [path for path in REQUIRED[number] if not (HERE/path).is_file()]:
            raise FileNotFoundError(f"Core table {number} requires " + ", ".join(missing))


def public_catalogue(table):
    ledger=read(CATALOGUE+"/verification.json")
    replay=module("all_submenus",CATALOGUE+"/verify.py")
    check(replay.check()==ledger,"reconstruction of the frozen simultaneous decisions")
    proof=module("catalogue_bounds",RATE+"/catalogue_check.py")
    witness=proof.check_receipt()
    boundaries=proof.check_range()
    buyer=read(CATALOGUE+"/buyer.json")
    nfiles=len(buyer["bindings"])
    pair_count=math.comb(nfiles,2)
    pairs=ledger["pair_results"]
    closest=min(pairs,key=lambda key:abs(fraction(pairs[key]["native"])))
    r=buyer["pairs"][closest]
    rows=[
        ["Theorem","bounded native operation","fixed hidden catalogue of M >= 2","n/a","n/a","n/a","n/a",
         "Worst-case public-coin bits Theta(min(NV, log2(M)/gamma^2)), V=248320, 1<=N<=300000000, 0<gamma<=1"],
        ["Theorem check","constructed 8-file catalogue",witness,"n/a","n/a","n/a",witness,
         "Sixteen native row scores over two real-width rows, all nonempty subsets"],
        ["Theorem check","finite parameter combinations",boundaries,"n/a","n/a","n/a","n/a",
         "Integer rounding and saturation checks across the stated finite range"],
        ["Single 383-row cache","15 pair intervals",pair_count,ledger["pair_coverage"],
         sum(z["strict_sign"] for z in pairs.values()),"n/a",sum(z["point_correct"] for z in pairs.values()),
         "One 95% family over every fixed pair of the six registered candidate files"],
        ["Closest pair",closest,1,int(pairs[closest]["covered"]),int(pairs[closest]["strict_sign"]),"n/a",
         int(pairs[closest]["point_correct"]),f"Native {float(fraction(pairs[closest]['native'])):+.12f} nat, "+
         f"interval [{r['lower']['value']:+.12f}, {r['upper']['value']:+.12f}] (rounded)"]]
    for key,data in [("all nontrivial",ledger["nontrivial"]),*[(f"size {k}",v) for k,v in ledger["by_size"].items()]]:
        rows.append(["Single 383-row cache",key,data["menus"],"n/a",data["strict"],data["gamma"],data["point_optimal"],
                     "Singleton, zero excess by definition" if key=="size 1" else
                     f"Maximum measured excess {data['max_native_excess']:.9f} nat"])
    table("A fixed six-file catalogue, all post-read submenus, and independent checks of bounded storage",
          ["Evidence","Scope","Cases","Intervals covering G","Strict","Excess <= 0.0001","Native-best",
           "Conditions and measurements"],rows)


def october_transfer(table):
    repro=module("october_standalone",OCTOBER+"/verify.py")
    with redirect_stdout(io.StringIO()):
        repro.main()
    pred=read(OCTOBER+"/predictions.json")
    truth=read(OCTOBER+"/reveal.json")
    weight=read(OCTOBER+"/weight.json")
    capture=read(OCTOBER+"/forward.json")
    check(truth["predictions_commit"]=="bd063547a777386982ee1c54ef4c46eabeab860f" and
          truth["predictions_sha256"]=="85ea3e7edeb81c71fc4a19dcbc67ab8f07c4b508457caaa4fd0f21bedf57867e",
          "candidate-only October predictions must match the pre-reveal Git record")
    check(capture["decode_calls"]==1 and capture["weight_sha256"]==weight["sha256"]==pred["candidate_bindings"]["A"]["weight_sha256"]
          and capture["arrays"][0]["sha256"]==pred["candidate_bindings"]["A"]["array_sha256"],"new GGUF forward binding")
    def endpoint(record,side):
        tick=10**18*fraction(record)
        integer=math.floor(tick) if side==ROUND_FLOOR else math.ceil(tick)
        return f"{Decimal(integer).scaleb(-18):.18f}"
    g=f"{float(fraction(truth['native_difference'])):+.12f}"
    rows=[]
    for role,r in pred["requests"].items():
        outcome=truth["outcomes"][role]
        b=r["bonferroni975"]
        v=outcome["intervals"]["bonferroni975"]
        condition=("Joint 95% requires menu independence from old coins after earlier answers were seen"
                   if role=="primary" else "97.5% conditional on pre-draw history under independent new coins")
        rows.append([role+" count message",r["bytes"],r["sha256"][:12],truth["predictions_commit"][:12],
                     f"{r['point']['value']:+.12f}",g,endpoint(b["lower"],ROUND_FLOOR),endpoint(b["upper"],ROUND_CEILING),
                     str(v["covers"]),v["strict"] or "abstain",v["released"] or "abstain",
                     float(fraction(v["actual_excess"])) if v["actual_excess"] else "n/a",condition])
    for name,explanation in (("public_full_corpus","October QuantDiff means on its own corpus"),
                             ("larger_weight","Fixed larger-GGUF rule")):
        out=truth["baselines"][name]
        score=pred["baselines"]["external_mean_difference"] if name=="public_full_corpus" else "n/a"
        rows.append([name,"n/a","n/a",truth["predictions_commit"][:12],score,g,"n/a","n/a","n/a",
                     "n/a",out["choice"],float(fraction(out["excess"])),explanation])
    table("One October file acquired after sealing, Bartowski minus Unsloth over 383 positions, 97.5% intervals",
          ["Decision rule","Archive B","Archive SHA prefix","Prediction commit","Point G, nat","Native G, nat",
           "Interval lower","Interval upper","Contains G","Strict winner","Released or baseline file",
           "Realized excess, nat","Probability scope or baseline"],rows)



def calibrated_native_game(table):
    game=module("fixed_menu_rational_certificate",GAME+"/game.py")
    g,unit=game.read_game()
    record=read(GAME+"/certificate.json")
    exact=read(REACH+"/finite.json")["all_nonself"]["by_messages"]
    second=read(GAME+"/independent-audit/checked.json")["check"]
    check(len(g.inputs)==second["pairs"]==399,"native non-self inputs")
    check(record["input_sha256"]==digest(REACH+"/finite.json"),"exact calibrated inputs")
    rows=[]
    for code,other in zip(record["bounds"],second["randomized"]):
        low,high=game.bounds(g,unit,code)
        k=code["messages"]
        check(Fraction(other["lower"])==low and Fraction(other["upper"])==high,"independent exact bounds")
        pure=Fraction(exact[str(k)]["deterministic"]["exact"])
        rows.append([k,f"{float(pure):.12g}",f"{float((low+high)/2):.12g}",f"{float(high-low):.3g}"])
    check(exact["4"]["deterministic"]["exact"]=="0","four messages recover exact winner")
    rows.append([4,"0","0","0"])
    table("Expected and deterministic regret on seven actual quantizations, fixed block 147",
          ["Possible messages","Deterministic minimax excess (nat)","Public-coin minimax interval midpoint (nat)","Interval width (nat)"],rows)


def native_menu_geometry(table):
    study=read(GAME+"/native-cycles.json")
    rows=[]
    tol=Fraction(1,10000)
    for case in study["cases"]:
        scores=[[Fraction(float.fromhex(x)) for x in v] for v in case["KLD_binary64_hex"]]
        h=len(scores)
        excess=[]
        for mask in range(1,1<<h):
            actions=[i for i in range(h) if mask>>i&1]
            minima=[min(v[i] for i in actions) for v in scores]
            excess.append(min(max(v[i]-m for v,m in zip(scores,minima)) for i in actions))
        check([i+1 for i,r in enumerate(excess) if r>tol]==case["failed_masks"]==[(1<<h)-1],
              "strictly above-tolerance only on full native menu")
        rows.append([h,case["vocabulary"],len(excess)-1,f"{float(max(excess[:-1])):.10f}",f"{float(excess[-1]):.10f}"])
    table("Proper menus pass and the complete menu fails on a shared two-dimensional output",
          ["Candidates","Native vocabulary","Passing proper nonempty menus","Worst proper-menu excess (nat)","Full-menu excess (nat)"],rows)

def show(table, numbers):
    methods = {27:random_accuracy,28:capacity,29:whole_archive,30:crossover,33:public_catalogue,34:october_transfer,
               35:calibrated_native_game,36:native_menu_geometry}
    if any(n in (37,38,39,40,41,42,43,44,45) for n in numbers):
        held=module("held_out_public_tables","heldout_tables.py")
        methods.update({37:held.local_choices,38:held.service,39:held.source_transfer,40:held.pooled,41:held.release_gates,42:held.prospective_single_file,43:held.paid_conversion,44:held.true_model_release_gates,45:held.published_error_gates})
    if any(n in (31,32) for n in numbers):
        buyer = module("public_buyer_tables","buyer_tables.py")
        methods.update({31:buyer.hard_caps,32:buyer.reader_decisions})
    if any(n in (46,47,48,49) for n in numbers):
        natural = module('natural_menu_core_tables',NATURAL+'core_tables.py')
        methods.update({46:natural.natural,47:natural.transfer,48:natural.pythia,49:natural.named_operator})
    for number in numbers:
        methods[number](table)

