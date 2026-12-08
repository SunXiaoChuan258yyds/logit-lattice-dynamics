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
