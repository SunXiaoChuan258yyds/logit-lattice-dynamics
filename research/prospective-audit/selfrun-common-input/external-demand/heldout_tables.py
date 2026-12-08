"""Reconstruct public-choice, service, transfer and pooled tables from the signed records."""
from contextlib import redirect_stdout
from fractions import Fraction as F
from hashlib import sha256
import importlib.util
import io
import json
from math import sqrt
from pathlib import Path
from statistics import stdev
import subprocess
import sys

HERE=Path(__file__).resolve().parent
BLOCK=HERE/"block-holdout"
GAME=HERE/"finite-menu-game"


def read(p):
    return json.loads(p.read_bytes())


def module(tag,path):
    spec=importlib.util.spec_from_file_location(tag,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def local_choices(table):
    with redirect_stdout(io.StringIO()):
        module("certified_local_reveal",BLOCK/"verify_block.py").run()
    scores=read(BLOCK/"results.json")
    cat=module("checked_categorical_workload",BLOCK/"count-control/verify.py").run()
    methods=scores["results"]["all"]
    labels=[("public","Public corpus"),("old_block_pilot","Older 32-position pilot"),("large_file","Larger file"),
            ("literal_common_cap","One literal row"),("exact_same_bytes","Complete rows at actual cap"),
            ("native_16","Sixteen exact rows"),("operational","Certified coordinate counts"),("native_full","Complete local rows")]
    rows=[[name,methods[k]["correct"],f'{methods[k]["mean_excess"]:.9f}'] for k,name in labels]
    rows.append(["Certified categorical counts (secondary)",cat["correct"],f'{float(F(cat["mean_excess"])):.9f}'])
    table("Public model rankings and fixed-position decisions on sixteen unvisited blocks",
          ["Policy","Exact winners out of 64","Mean native excess (nat)"],rows)


def service(table):
    fee=module("local_stage_fees",BLOCK/"block_tables.py").accounting()
    checked=module("local_stage_speed",BLOCK/"speed/summarize_speed.py").summarize()
    assert read(BLOCK/"costs.json")==json.loads(json.dumps(fee))
    assert read(BLOCK/"speed/summary.json")==json.loads(json.dumps(checked))
    rows=[]
    for k,name in zip("ABC",("Certified count reader","Literal native KLD","Stored active native KLD")):
        x=checked["systems"][k]
        rows.append([name,x["serving_bytes"]["teacher_bytes"],x["serving_bytes"]["candidate_bytes"],
                     f'{x["median_wall"]:.3f}',f'{x["median_cpu"]:.3f}'])
    table("Two actual service sessions per run on four blocks, six counterbalanced orders",
          ["Scoring service","Teacher bytes read","Candidate bytes read","Median wall s","Median CPU s"],rows)


def source_transfer(table):
    # Older experiments also have a game.py. Replay these two sibling scripts
    # with an independent module namespace, including from an isolated checkout.
    launch = ("import runpy,sys;from pathlib import Path;p=Path(sys.argv[1]).resolve();"
              "sys.path.insert(0,str(p.parent));runpy.run_path(str(p),run_name='__main__')")
    for script in ("transfer.py", "cross_lower.py"):
        subprocess.run([sys.executable, "-I", "-S", "-B", "-X", "utf8", "-c", launch, str(GAME/script)],
                       stdout=subprocess.DEVNULL, check=True)
    x=read(GAME/"transfer.json");hard=read(GAME/"cross-lower.json")
    rows=[]
    for b in x["blocks"]:
        rows.append([b["block"],f'{b["old_decoder_excess"]["nat"]:.9f}',
                     f'{b["same_encoder_oracle"]["nat"]:.9f}',b["local_optimum"]["messages"],
                     b["local_head_known_messages"]])
    for env in ("sixteen","seventeen"):
        a=x["common_encoder"][env]
        rows.append(["All "+env,"—","—",a["overall"]["messages"],a["head_known_messages"]])
    assert F(hard["six_message_public_coin_lower"])>F(1,10000)
    table("One hidden model identity must serve all non-self menus on a new block",
          ["Block","Frozen decoder worst excess","Old cells with oracle decoder","Minimum local messages","Minimum with head known"],rows)


def pooled_rows():
    r=read(BLOCK/"results.json");p=read(BLOCK/"predictions.json")
    rows=[]
    for idx in range(4):
        policy=r["blocks"][0]["menus"][idx]["policies"]["public"]
        fs=[b["menus"][idx] for b in r["blocks"]]
        packed=[p["blocks"][str(b["chunk"])][str(idx)] for b in r["blocks"]]
        mean={name:sum(F(f["truth"][name]) for f in fs)/16 for name in fs[0]["truth"]}
        best=min(mean,key=mean.get)
        for pair in packed[0]["pairs"]:
            a,b=pair.split("/")
            v=[F(f["truth"][a])-F(f["truth"][b]) for f in fs]
            points={k:sum(F(z["pairs"][pair][k]) for z in packed)/16 for k in ("point","lo","hi")}
            rows.append(dict(menu=idx,pair=pair,public=policy,best=best,truth=sum(v)/16,**points,
                             source_se=stdev(map(float,v))*sqrt((1-16/370)/16),
                             loo=[(sum(v)-w)/15 for w in v]))
    return rows


def pooled(table):
    rows=[[r["pair"],r["public"],r["best"],f'{float(r["point"]):+.9f}',f'{float(r["truth"]):+.9f}',
           f'{float(r["lo"]):+.9f} … {float(r["hi"]):+.9f}',f'{r["source_se"]:.9f}'] for r in pooled_rows()]
    table("One fixed file chosen for the entire first sample, retrospective pooling",
          ["Contrast (first minus second)","Published choice","Pooled native winner","Signed cache mean","Native mean",
           "Averaged simultaneous bounds: positions fixed","Survey SE over blocks"],rows)

def release_gates(table):
    folder=HERE/"joint-release"
    case=module("joint_release_replay",folder/"replay.py").verify()
    assert case==read(folder/"results.json")
    rows=[]
    for k,v in case["pooled"].items():
        rows.append([k,f'{float(F(v["truth"])):+.7f}',
                     f'{float(F(v["top_degradation"]))*100:+.4f}',v["kl"],v["joint"],v["native"]])
    table("Two-metric release decisions on 512 recorded WikiText positions, retrospective external tolerances",
          ["Candidate / reference","Native KLD degradation (nat)","Top-1 degradation (percentage points)",
           "KL certificate","Joint certificate","Native joint truth"],rows)


def prospective_single_file(table):
    folder=HERE/"pooled-transfer"
    replay=module("committed_one_file_lottery",folder/"mixture/transfer_lottery.py").evaluate()
    assert replay==read(folder/"mixture/transfer.json")
    # The independent comparison reads 3,072 per-position records and checks the published survey calculations.
    launch=("import runpy,sys;from pathlib import Path;p=Path(sys.argv[1]).resolve();"
            "sys.path.insert(0,str(p.parent));runpy.run_path(str(p),run_name='__main__')")
    subprocess.run([sys.executable,"-I","-S","-B","-X","utf8","-c",launch,str(folder/"verify_pooled.py")],
                   check=True,stdout=subprocess.DEVNULL)
    rows=[[a["policy"],f'{float(F(a["mean_native"])):.9f}',f'{float(F(a["versus_best_fixed"])):.9f}',
           f'{float(F(a["mean_versus_local"])):.9f}',f'{float(F(a["worst_versus_local"])):.9f}'] for a in replay["policies"]]
    table("Frozen deployments on an independent thirty-two-block sample",
          ["One file for every block","Mean native KLD (nat)","Regret to best fixed","Mean regret to local best",
           "Worst expected local regret"],rows)

def paid_conversion(table):
    import csv
    import gzip
    folder=HERE/"native-holdout/paid-pilot"
    census=read(folder/"census.json")
    result=read(folder/"policy-results.json")
    raw=(folder/"row-sizes.csv.gz").read_bytes()
    assert sha256(raw).hexdigest()==census["row_sizes_sha256"]
    packets=list(csv.DictReader(io.StringIO(gzip.decompress(raw).decode("ascii"))))
    assert len(packets)==census["N"]==32640 and all(int(row["row"])==i for i,row in enumerate(packets))
    for kind,name in (("F","full"),("E","effective")):
        assert census[kind]==262164+113+sum(int(row[name]) for row in packets)
    assert census["full_verify"]["restored_sha256"]=="e5a83ad9a0eb98ae9d7341104faf274ff49133bfcc84b12e9c8a8d2212c66d2d"
    assert len(census["charged_scans"]["full"])==14 and len(census["charged_scans"]["effective"])==13
    ops=module("registered_paid_decision",folder/"decision.py")
    trials={}
    for name in ("raw-seal","devvexus-indexed-seal","ttindall-indexed-seal"):
        for tr in read(folder/(name+".json"))["trials"]:
            key=(tr["label"],tr["stock"],tr["K"],tr["method"])
            assert key not in trials
            trials[key]=tr
    rows=[]
    for v in result["cases"]:
        args=(v["source"],v["stock"],v["K"],v["method"])
        tr=trials.pop(args)
        n,head=(32640,262164) if v["source"]=="devvexus" else (25500,204820)
        replay=ops.choose(((x[2],x[1]) for x in tr["records"]),v["Q"],n,head+113,496653,
                          v["K"],tr["setup_bytes"],v["method"])
        assert replay==tr["decision"]
        actual=ops.outcomes(replay,v["Q"],v["E"],v["K"])
        assert all(v[k]==val for k,val in actual.items()) and replay["action"]==v["action"]
        rows.append([v["source"],v["stock"],v["K"],v["method"],v["action"],v["rows"],v["pilot_bill"],
                     v["net_over_wait"],v["oracle_regret"]])
    assert not trials
    table("Buying a paid probe before full reference scans, compared to observing the first required scan",
          ["Reference","Starting inventory","Scans","Probe","Action","Paid rows","Paid bytes","Gain over wait (B)",
           "Regret to informed oracle (B)"],rows)


def true_model_release_gates(table):
    folder = HERE / "joint-release/real-menus"
    subprocess.run([sys.executable,"-I","-S","-B","-X","utf8",str(folder/"verify.py")],
                   check=True,stdout=subprocess.DEVNULL)
    result = read(folder / "results.json")
    rows = []
    for kind, study in result["cases"].items():
        blocks = study["blocks"]
        for label, tasks in (("383 positions, block 147", blocks["147"]["tasks"]),
                             ("One code for all 17 passages", study["common"])):
            rows.append([kind, label, *(tasks[t]["messages"] for t in ("kl", "top", "joint"))])
    table("Minimum teacher messages for exact binary release gates on seven unmodified files",
          ["Allowed reference", "Calibrated texts", "KL tolerance only", "Agreement only", "Both criteria"], rows)


def published_error_gates(table):
    folder = HERE / "joint-release/se-sensitivity"
    mod = module("public_error_gates", folder / "sensitivity.py")
    result = mod.analyze(mod.SOURCE.read_bytes())
    assert result == read(folder / "results.json")
    rows = []
    for scope in ("full_table", "excluding_publisher_reported_over_ram"):
        for rule, texts in result[scope].items():
            cells = [" / ".join(str(texts[text][k]) for k in ("pass","fail","open")) for text in ("E","W","K")]
            rows.append([scope, rule, *cells])
    table("External neutral quality table under the printed marginal standard errors",
          ["File set", "KL allowance", "Python pass / fail / open", "German Wikipedia", "German Kubernetes"], rows)
