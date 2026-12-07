"""Evaluate the preregistered four-cell gates from two revealed family reports."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import predict


def combine(files,target):
    data=[json.loads(path.read_bytes()) for path in files]
    if len(data)!=2 or len({r["family"] for r in data})!=2 or any(len(r["cells"])!=2 for r in data):
        raise ValueError("Exactly two distinct family reports, each with two corpora, are required")
    if set(data[0]["cells"])!=set(data[1]["cells"]):
        raise ValueError("Unmatched corpus IDs")
    cells=[(r["family"],src,c) for r in data for src,c in sorted(r["cells"].items())]
    ae={m:float(np.mean([c["predictions"][m]["absolute_error"] for _,_,c in cells]))
        for m in cells[0][2]["predictions"]}
    comparison={}
    for method in ("uniform","grouped","midpoint","arithmetic","single_by_id"):
        corrected=[]
        introduced=[]
        for family,src,c in cells:
            before=c["point"][method]["material_winner_error"]
            after=c["point"]["geometric"]["material_winner_error"]
            if before and not after:
                corrected.append([family,src])
            if after and not before:
                introduced.append([family,src])
        comparison[method]={"corrected_material_errors":corrected,"introduced_material_errors":introduced,
                            "improved":bool(corrected and not introduced)}
    # Show both pairwise comparisons as well as comparison to a simple reader
    # correct whenever either of the two simple alternatives is correct.
    oracle_corrected=[]
    oracle_introduced=[]
    for family,src,c in cells:
        simple_bad=all(c["point"][m]["material_winner_error"] for m in ("uniform","grouped"))
        geometric_bad=c["point"]["geometric"]["material_winner_error"]
        if simple_bad and not geometric_bad:
            oracle_corrected.append([family,src])
        if not simple_bad and geometric_bad:
            oracle_introduced.append([family,src])
    accuracy={r["family"]:{"accepted":r["family_geometric_accuracy_gate"],
                 "paired":r["bootstrap"]["family"]["better_simple_minus_geometric"],
                 "per_corpus_best":r["bootstrap"]["family"]["per_corpus_best_minus_geometric"]}
              for r in data}
    result={"input_reports":[{"file":path.name,"family":r["family"],"sha256":predict.digest(path)} for path,r in zip(files,data)],
            "equally_weighted_four_cell_cost_mae":ae,
            "best_cost_comparators_to_midpoint":[m for m,v in ae.items() if m!="midpoint" and v==min(v for k,v in ae.items() if k!="midpoint")],
            "midpoint_within_protocol_tolerance_all_four":all(c["midpoint_accepted"] for _,_,c in cells),
            "midpoint_beats_half_panel_in_pooled_mae":ae["midpoint"]<ae["half_panel"],
            "family_accuracy_results":accuracy,"geometric_accuracy_both_families":all(v["accepted"] for v in accuracy.values()),
            "deployment_changes_versus_each_reader":comparison,
            "deployment_changes_versus_better_simple_in_each_cell":{"corrected":oracle_corrected,"introduced":oracle_introduced,
                    "supported":bool(oracle_corrected and not oracle_introduced)},
            "all_simple_winners_within_tolerance":all(not c["point"][m]["material_winner_error"] for _,_,c in cells for m in ("uniform","grouped","midpoint"))}
    result["primary_midpoint_gate"]=result["midpoint_within_protocol_tolerance_all_four"] and result["midpoint_beats_half_panel_in_pooled_mae"]
    target.mkdir(parents=True,exist_ok=True)
    predict.dump(target/"four-cell-gates.json",result)
    with (target/"four-cells.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["family","corpus","N","method","forecast","actual_fixed","actual_any","cost_error","point_choice","regret","pair_mae","material_reversals","material_pairs","paid_bytes"])
        for family,source,c in cells:
            for m,pr in c["predictions"].items():
                s=c["point"].get(m,{})
                w.writerow([family,source,c["N"],m,pr["predicted"],c["actual_fixed"],c["actual_any"],pr["absolute_error"],
                            s.get("winner",""),s.get("regret",""),s.get("mae",""),s.get("material_reversals",""),
                            s.get("material_pairs",""),c["paid_full_payload_bytes"]])
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reports",nargs=2,type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    combine(args.reports,args.output)
