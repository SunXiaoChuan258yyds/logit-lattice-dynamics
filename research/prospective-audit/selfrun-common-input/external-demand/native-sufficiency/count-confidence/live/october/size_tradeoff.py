"""Post-reveal sensitivity of the locked October contrast to a weight-storage charge."""
from fractions import Fraction as F
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def value(record):
    return F(int(record["numerator"]), int(record["denominator"]))


def main():
    locked = json.loads((HERE / "predictions.json").read_bytes())
    result = json.loads((HERE / "reveal.json").read_bytes())
    a = json.loads((HERE / "weight.json").read_bytes())
    published = json.loads((HERE.parents[3] / "cross-evaluator/objects.json").read_bytes())
    b = published["objects"]["unsloth"]
    assert a["sha256"] == locked["candidate_bindings"]["A"]["weight_sha256"]
    assert b["sha256"] == locked["candidate_bindings"]["B"]["weight_sha256"]
    premium_gb = F(a["size"]-b["size"], 10**9)
    assert premium_gb > 0
    interval = locked["requests"]["secondary"]["bonferroni975"]
    lo, hi = -value(interval["upper"])/premium_gb, -value(interval["lower"])/premium_gb
    truth = -value(result["native_difference"])/premium_gb
    public = -F(locked["baselines"]["external_mean_difference"])/premium_gb
    assert 0 < lo <= truth <= hi < public
    print(f"Weight premium {float(premium_gb):.8f} decimal GB")
    print(f"Native crossover {float(truth):.9f} nat/GB")
    print(f"New-write 97.5% crossover interval [{float(lo):.9f}, {float(hi):.9f}] nat/GB")
    print(f"Transferred public whole-corpus crossover {float(public):.9f} nat/GB")


if __name__ == "__main__":
    main()
