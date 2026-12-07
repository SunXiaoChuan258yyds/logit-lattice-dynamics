"""Read the compact records, rederive seven-token outcomes and check all released panel gaps."""
import hashlib
import json
import math
from pathlib import Path

from seven import run
from native_intervals import WIDTHS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return json.loads(path.read_bytes())


def verify():
    recorded = read(HERE / "evidence/seven.json")
    assert json.loads(json.dumps(run())) == recorded and recorded["certified"] == 96
    cases = recorded["cases"]
    assert sorted(c["minimum_added_bytes"] for c in cases if c["minimum_added_bytes"] is not None) == (
        [8]*24 + [16]*24 + [32]*24 + [48]*24)
    counts = {w: [0, 0] for w in WIDTHS}
    checked = 0
    for family, vocab in (("pythia-160m", 50304), ("granite-4.0-350m", 100352)):
        report = read(ROOT / "results" / family / "report.json")
        post = read(HERE / "evidence" / (family+".json"))
        config = family + "-" + str(vocab)
        receipts = read(HERE.parent / "predictions" / "packet-only-receipts.json")["evidence_sha256"][config]
        names = report["names"]
        for corpus, stages in post["cells"].items():
            truth = report["cells"][corpus]
            assert len(truth["per_doc_dense_kl"]) == 24
            for w in WIDTHS:
                q = stages[str(w)]
                path = HERE.parent / "predictions" / config / f"prefix-{w}.json"
                assert hashlib.sha256(path.read_bytes()).hexdigest() == q["frozen_comparator_sha256"] == receipts[path.name]
                original = read(path)["cells"][corpus]
                assert q["bytes"] == original["bytes_read"] and len(q["eligible_peaks_per_row"]) == 96
                decisions = [0, 0]
                old_width = new_width = 0.
                upper = dict.fromkeys(names, 0.)
                assert set(original["pair_intervals"]) == set(q["physical_pair_intervals"])
                for pair, (lo, hi) in q["physical_pair_intervals"].items():
                    a, b = pair.split("/")
                    i, j = names.index(a), names.index(b)
                    true_gap = math.fsum(row[i]-row[j] for row in truth["per_doc_dense_kl"])/24
                    oldlo, oldhi = original["pair_intervals"][pair]
                    assert oldlo <= lo <= true_gap <= hi <= oldhi
                    upper[a] = max(upper[a], hi)
                    upper[b] = max(upper[b], -lo)
                    new_width += hi-lo
                    old_width += oldhi-oldlo
                    decisions[0] += int(oldlo > 0 or oldhi < 0)
                    decisions[1] += int(lo > 0 or hi < 0)
                    checked += 1
                assert q["upper_regret"] == upper
                assert sorted(q["gamma_actions"]) == sorted(n for n,u in upper.items() if u <= 1e-4)
                assert q["gamma_actions"] == original["certified_gamma_actions"]
                assert abs(new_width-q["sum_new_widths"]) < 1e-14 and abs(old_width-q["sum_old_widths"]) < 1e-14
                assert abs(q["relative_summed_width_reduction"] - (1-new_width/old_width)) < 1e-12
                assert decisions == [q["frozen_strict_pairs"], q["strict_pairs"]]
                counts[w] = [a+b for a, b in zip(counts[w], decisions)]
    assert checked == 90 and counts == {4:[0,0],6:[4,7],8:[15,15],12:[18,18],16:[18,18]}
    print("97 witness panels, 90 nested and truth-containing intervals, strict old/new pairs", counts)


if __name__ == "__main__":
    verify()
