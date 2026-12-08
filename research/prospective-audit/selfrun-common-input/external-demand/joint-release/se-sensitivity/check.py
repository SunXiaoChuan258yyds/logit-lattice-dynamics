"""Independent endpoint replay for all 45 comparisons and exact boundary cases."""
import importlib.util
from itertools import product
from fractions import Fraction as F
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("sensitivity", HERE / "sensitivity.py")
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)


def envelope(s, high=None):
    # Count printed digits directly, including trailing zeroes.
    half = F(1, 2 * 10 ** len(s.split(".")[1]))
    ends = [max(0, F(s) - half), F(s) + half]
    if high is not None:
        ends[1] = min(ends[1], high)
    return ends


def possible_states(candidate, reference, text, rule):
    se_a = envelope(candidate["kl_standard_error"][text])
    se_b = envelope(reference["kl_standard_error"][text])
    # Besides rectangle corners, a=b can minimize the variance for rho=+1.
    points = set(product(se_a, se_b))
    for s in se_a + se_b:
        if se_a[0] <= s <= se_a[1] and se_b[0] <= s <= se_b[1]:
            points.add((s, s))
    correlations = [-1, 1] if rule == "unknown_correlation" else [0]
    squared = {4 * (a*a + b*b - 2*rho*a*b) for a, b in points for rho in correlations}
    if rule == "fixed_0.0078":
        squared = {F(78, 10000) ** 2}
    decision = set()
    for mean_a, mean_b, top_a, top_b, limit in product(
        envelope(candidate["kl_nat"][text]), envelope(reference["kl_nat"][text]),
        envelope(candidate["top1_percent"][text], 100),
        envelope(reference["top1_percent"][text], 100), squared,
    ):
        delta = mean_a - mean_b
        decision.add(top_b - top_a <= F(1, 2) and (delta <= 0 or delta*delta <= limit))
    return "open" if len(decision) == 2 else ("pass" if True in decision else "fail")


def check():
    assert model.printed_interval("0.00") == (0, F("0.005"))
    assert model.printed_interval("100.0", 100) == (F("99.95"), 100)
    assert model.printed_interval("0.0000")[1] == F("0.00005")
    assert model.squared_allowances((1, 3), (2, 4))["unknown_correlation"] == (0, 196)
    assert model.squared_allowances((0, 1), (3, 5))["unknown_correlation"] == (16, 144)
    assert model.squared_allowances((3, 3), (4, 4))["zero_correlation"] == (100, 100)
    half = F(1, 2)
    assert model.classify((10, 10), (half, half), (100, 100)) == "pass"
    assert model.classify((10, 11), (half, half), (100, 100)) == "open"
    assert model.classify((11, 11), (half, half), (100, 100)) == "fail"
    assert model.classify((-100, -100), (half, half), (0, 0)) == "pass"
    assert model.classify((-100, -100), (half, 1), (0, 0)) == "open"
    assert model.classify((-100, -100), (1, 1), (0, 0)) == "fail"
    records = json.loads(model.SOURCE.read_bytes())["records"]
    by_name = {(r["publisher"], r["candidate"]): r for r in records}
    baseline = by_name[model.BASELINE]
    result = json.loads(model.OUTPUT.read_bytes())
    expected_keys = {(pub, file, text) for pub, file in by_name if (pub, file) != model.BASELINE
                     for text in "EWK"}
    remaining = expected_keys.copy()
    for row in result["rows"]:
        identity = row["publisher"], row["candidate"]
        remaining.remove((*identity, row["text"]))
        for rule in ("unknown_correlation", "zero_correlation", "fixed_0.0078"):
            actual = possible_states(by_name[identity], baseline, row["text"], rule)
            assert actual == row["state"][rule], (identity, row["text"], rule)
    assert not remaining and len(expected_keys) == 45
    print("45 distinct comparisons x 3 rules agree with the endpoint replay; boundary checks passed")


if __name__ == "__main__":
    check()
