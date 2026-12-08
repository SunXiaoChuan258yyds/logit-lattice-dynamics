"""Check the frozen buyer output against archived native scores, with no third-party packages."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCORES = HERE.parents[2]/"cross-evaluator/scores"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def exact(value):
    return Fraction(int(value["numerator"]), int(value["denominator"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    write = json.loads((HERE/"write.json").read_bytes())
    data = (HERE/"first.qcert").read_bytes()
    assert len(data) == write["bytes"] and digest(data) == write["sha256"]
    assert data[:8] == b"QCERT001" and hashlib.sha256(data[:-32]).digest() == data[-32:]
    raw_buyer = (HERE/"buyer.json").read_bytes()
    buyer = json.loads(raw_buyer)
    assert buyer["archive_sha256"] == write["sha256"]
    reads = buyer["audited_study_inputs"]
    assert len(reads) == 13 and not any("/scores/" in p or "/packets/" in p for p in reads)
    truths = {}
    targets = None
    for name in buyer["candidate_bindings"]:
        source = json.loads((SCORES/(name+".json")).read_bytes())
        data = sorted((r for r in source["rows"] if r["chunk"] == 147), key=lambda r:r["position"])
        assert [r["position"] for r in data] == list(range(384, 767))
        ids = [r["target"] for r in data]
        if targets is not None:
            assert targets == ids
        targets = ids
        truths[name] = sum(Fraction.from_float(r["kld"]) for r in data) / len(data)
    checks = {}
    for pair, result in buyer["pairs"].items():
        first, second = pair.split("/")
        gap = truths[first] - truths[second]
        interval = result["methods"]["vocabulary_mean"]["intervals"]["14"]
        lo, hi = exact(interval["lower"]), exact(interval["upper"])
        winner = "B" if gap > 0 else "A"
        checks[pair] = dict(rows=result["rows"], native_contrast=float(gap),
                            estimate=result["methods"]["vocabulary_mean"]["estimate"]["value"],
                            lower=float(lo), upper=float(hi), covers=lo <= gap <= hi,
                            strict_reader=interval["strict_winner"], actual_winner=winner,
                            regret_below_tolerance=interval["gamma_choice"] == winner or abs(gap) < Fraction(1,10000))
    out = {"message_sha256": write["sha256"], "buyer_sha256": digest(raw_buyer),
           "statement": "Three fixed requests, conservative 14-way 95 percent writer-coin guarantee.",
           "checks": checks}
    encoded = (json.dumps(out, indent=2)+"\n").encode()
    path = HERE/"verification.json"
    if args.record and not path.exists():
        path.write_bytes(encoded)
    if not path.exists() or path.read_bytes() != encoded:
        raise SystemExit("Verification receipt differs")
    for name, item in checks.items():
        print(f"{name}: {item['native_contrast']:+.9f}, interval [{item['lower']:+.9f}, {item['upper']:+.9f}], covered={item['covers']}")


if __name__ == "__main__":
    main()
