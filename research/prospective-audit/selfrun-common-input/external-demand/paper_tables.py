"""Print the audited public tables with the repository's standard-library replay."""
import json
from pathlib import Path


def show(study, table, load_module, *, menu=True, timing=True):
    root=study/"external-demand"
    def read(path):
        return json.loads((root/path).read_bytes())
    r=load_module("public_native_byte_recompute","external-demand/cross-evaluator/recompute_bytes.py").table_bytes()
    keys=("original","lossless","canonical","service")
    table("Public Qwen3.5-4B actual packet bytes",["Corpus scope",*keys],[
        ["16 x 4 positions",*(r["sample_bytes"][k] for k in keys)],
        ["Chunk 147, 383 positions",*(r["full"][k] for k in keys)]])
    pilot=read("native-holdout/forecast.json")
    held=read("native-holdout/holdout.json")["panels"]
    result=[]
    for a,b in zip(pilot,held):
        assert a["object_sha"]==b["object_sha"]
        p,t=a["predicted"],b["stats"]
        def start(k):
            return (k["full"]+k["effective"])//(k["full"]-k["effective"])+1
        result.append([a["repo"],t["full"],t["effective"],p["positive_from"],t["positive_from"],start(p),start(t)])
    table("Pilot/held-out first positive scan count",["Public source","Held-out full B","Held-out compact B",
        "Raw pilot","Raw observed","Compressed pilot","Compressed observed"],result)
    flash=read("flash-next/reveal.json")
    table("External Flash-Next target scope",["Scope","Nats A minus B","Winner"],[
        ["40 selected",f'{flash["pooled_delta"]:.10f}',flash["pooled_winner"]],
        ["20,480 original",f'{flash["original_20480_delta"]:.10f}',flash["original_winner"]]])
    m=read("native-sufficiency/bounded-machine.json")
    u=read("native-sufficiency/machine-bound.json")
    table("Verified numerical bounds for future native two-file menus",
        ["Model","Capacity bits per coordinate","Lower separation (nat/position)"],[
            ["Two bounded logit levels",f'{m["packing_bits_per_coordinate_lower"]:.6f}',f'{m["machine_gap_lower"]:.8f}'],
            ["Unrestricted future pair",f'{u["lower_bits_per_token"]:.6f}',f'{u["full_archive_mean_gap_lower"]:.8f}']])
    phys=load_module("public_native_replay","external-demand/cross-evaluator/tables.py")
    if menu:
        comparisons=phys.results()
        table("Native real candidates and estimated differences at 64 positions",
            ["Target / control","KLD target","KLD control","Difference","Paired chunk 95%","Full-chunk target / control"],[
                [" / ".join(x["pair"]),f'{x["sample"][0][0]:.8f}',f'{x["sample"][1][0]:.8f}',
                 f'{x["difference"][0]:+.8f}'," / ".join(f"{v:+.8f}" for v in x["paired_chunk_95"][0]),
                 " / ".join(f"{v[0]:.8f}" for v in x["full"])] for x in comparisons])
    if timing:
        table("Local public workload timing with one writer and six candidates per batch",
              ["Reference access","Format","Net-positive chunks","Median net seconds","Paired 95%"],[
            [x["reuse"],x["layout"],f'{x["positives"]}/{x["n"]}',f'{x["median_net_s"]:+.6f}',
             " / ".join(f"{v:+.6f}" for v in x["paired_chunk_95"])] for x in phys.costs()])
