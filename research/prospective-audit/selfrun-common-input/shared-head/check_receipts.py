"""Offline consistency check of all compact receipts; the native replay is separate."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
HELD = HERE.parent / "heldout-layout"


def read(path):
    return json.loads(path.read_bytes())


def check():
    lin = read(HERE / "linear-results.json")
    gate = read(HERE / "gate-audit.json")
    shifts = read(HERE / "gate-calibration.json")
    ranks = read(HERE / "ranks.json")
    proof = read(HERE / "rank-check.json")
    obs = read(HELD / "real-menu-witness/verified.json")
    ref = read(HELD / "lfm350-packets.json")
    base = lin["results"]["source-native"]["panels"]["rfc"]
    assert all(lin["native"][k]["unequal_fp32_bits"] == 0 for k in ("ordinary","ordinary_with_tensor_observer","projected_states"))
    nfiles = len(base["files"])
    assert nfiles == 6 and sum(f["bytes"] for f in base["files"].values()) == 786792
    source = read(HELD / "lfm350-objects.json")["recipes"]
    assert all(source[n]["sha256"] == v["model_sha256"] for n,v in lin["candidates"].items())
    for w, count, gated_count in [("ddd-dug",7,1), ("ugd-udg",1,0)]:
        result = lin["results"][w + "-float64"]
        assert result["rfc_sha256"] == obs["world_sha256"][w] and result["versus_target"]["unequal_fp32_bits"] == 0
        assert result["rfc_certified_kl_intervals"] == obs["intersected_loss_enclosures"][w]
        rfc = result["panels"]["rfc"]
        for doc,f in rfc["files"].items():
            assert f["sha256"] == ref["files"][doc]["pure"]["sha256"] and f["differing_bytes"] == 0
        bounds = result["rfc_certified_kl_intervals"]
        changed = 0
        for menu, winner in rfc["menu_winners"].items():
            assert all(bounds[winner][1]+0.0001 < bounds[n][0] for n in menu.split("/") if n != winner)
            changed += winner != base["menu_winners"][menu]
        assert changed == count
        assert result["panels"]["python"]["exact_files"] == 0
        assert lin["results"][w+"-float32"]["panels"]["rfc"]["exact_files"] == 0
        assert gate["results"][w+"-gate-final"]["panels"]["rfc"]["exact_files"] == gated_count
        assert all(len(x["accepted"]) + x["rejected"] == 513 for x in shifts[w]["shift_trials"])
        assert ranks[w]["0"]["exact"] == ranks[w]["12"]["exact"] == 6
        assert all(x["exact"] == 0 for k,x in ranks[w].items() if k not in ("0","12"))
        assert len(set(proof[w]["token_ids"])) == proof[w]["rank"] == 12
        assert 12 * Fraction(proof[w]["rounding_bound_per_entry"]) * Fraction(proof[w]["norm_infinity_inverse_fraction"]) == Fraction(proof[w]["perturbation_product_upper_fraction"]) < 1
    print("Verified two shared-head results, 8 menus, 9 candidate identities, 2 precision and 9 rank controls.")


if __name__ == "__main__":
    check()
