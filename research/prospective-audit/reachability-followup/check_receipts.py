"""Recompute fixed-row decision bounds and check the physical evidence stored in Git."""
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

def read(name):
    return json.loads((HERE/name).read_bytes())

def digest(blob):
    return hashlib.sha256(blob).hexdigest()

def check():
    observed = (HERE/"observed.qeval").read_bytes()
    assert len(observed)==1540
    root_digest = digest(observed)
    exact=read("exact-check.json")
    left, right = exact["roots"]
    a,b = Q(left["contrast"][0]),-Q(right["contrast"][1])
    assert a>0 and b>0
    assert min(a,b)>=Q(exact["deterministic_lower"])>=Q("0.00435245")
    assert a*b/(a+b)>=Q(exact["randomized_lower"])>=Q("0.00271321")
    for root in (left,right):
        l,u=root["log_partition_minus_target"]
        assert Q(l[1])<0<Q(u[0]) and Q(root["ellipsoid_upper"])<576 and Q(root["top_separation_lower"])>0
    fp32=read("fp32_search.verified.json")
    for i, root in enumerate(fp32["roots"]):
        assert (HERE/f"fp32_search.calibrated.{i}.qeval").read_bytes()==observed
        assert digest((HERE/f"fp32_search.calibrated.{i}.f32").read_bytes())==root["operand_sha256"]
        assert root["archived_1540_equal"] and root["raw_top_equal"]==128
    assert fp32["roots"][0]["kl_difference_enclosure"][0]>.00644835
    assert fp32["roots"][1]["kl_difference_enclosure"][1]<-.00347187
    singleton=read("singleton.json")
    assert singleton["inputs_sha256"]==digest((HERE/"singleton-inputs.f64").read_bytes())
    assert len((HERE/"singleton-inputs.f64").read_bytes())==2*576*8 and singleton["all_tensor_count"]==272
    assert all(r["physical_sha256"]==root_digest and r["complete_record_equal"] for r in singleton["roots"])
    assert singleton["roots"][0]["contrast"]>.0053 and singleton["roots"][1]["contrast"]<-.00842
    assert singleton["token_embedding_l2_range"][1]<7.5 and min(r["input_l2"] for r in singleton["roots"])>5271
    for obj in read("archived-logits-wide.json")["roots"]:
        assert all(r["observation"]["same_full_bytes"] for r in obj[:2])
        assert not obj[2]["observation"]["same_full_bytes"]
    local=read("local/last-input.json")
    assert digest((HERE/"local/last-inputs.f64").read_bytes())==local["inputs_sha256"]
    other=digest((HERE/"local/local-baseline.qeval").read_bytes())
    assert other!=root_digest and all(r["packet_sha256"]==other for r in local["roots"])
    assert local["prefix_length"]==66 and all(r["nearest_vocabulary_id"]==260 for r in local["roots"])
    assert local["roots"][0]["contrast"]>.0001 and local["roots"][1]["contrast"]<-.0001
    assert all(r["fp64_teacher_and_both_rerun_ggml_candidates"]>0 for r in local["same_input_reruns"])
    cont=read("continued/replay.json")
    assert cont["complete_matches"]==4 and cont["reference_sha256"]==other
    assert cont["lottery_lower"]>.0002070 and cont["deterministic_lower"]>.0004038
    signed=HERE.parent/"reachability-holdout"
    outcomes=json.loads((signed/"results.json").read_bytes())
    trials=json.loads((signed/"trials.json").read_bytes())
    verified=json.loads((signed/"verified.json").read_bytes())
    assert verified["results_sha256"]==digest((signed/"results.json").read_bytes())
    assert outcomes["registration_commit"]=="70f8b268b543deefa6a835fdbd8cde33dd23f74a"
    assert outcomes["trial_table_sha256"]==digest((signed/"trials.json").read_bytes())
    found=0
    for key, rows in trials.items():
        assert len(rows)==56
        accepted=[r["contrast"] for r in rows if r.get("complete") and r["radius_squared"]<576]
        case=outcomes["cases"][key]
        assert min(accepted)==case["smallest_matching_contrast"] and max(accepted)==case["largest_matching_contrast"]
        found+=min(accepted)<-.0001 and max(accepted)>.0001
        print(f"{key}: original {case['original_contrast']:.8f}, matched [{min(accepted):.8f}, {max(accepted):.8f}], {len(accepted)}/56.")
    assert found==2 and len(trials)==4 and verified["checked_physical_extrema"]==8
    head_only=json.loads((signed/"head-only.json").read_bytes())
    assert Q(head_only["0.0001"][0])>Q(".00168")
    inp=read("input-checks.json")["checkpoints_on_known_prompts"]
    assert (inp["distinct_ordered_top_ids"],inp["prefix_count"],inp["pair_comparisons"])==(96,96,4560)
    print(f"Real-head gaps {left['contrast']} and {right['contrast']}; exact conservative randomized lower {exact['randomized_lower']}.")
    print(f"Binary32 terminal and binary64 30-layer evidence matched to {root_digest}; 96 discrete prompts distinguished.")
    print("Checked archived operands and decision tables. Physical forward replay is a separate command.")

if __name__ == "__main__":
    check()
