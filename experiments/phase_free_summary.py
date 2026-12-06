"""Recompute the phase-free diagnostics from the saved decisions and packet IDs."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def summarize():
    grouped = defaultdict(dict)
    with gzip.open(ROOT / "results/phase-free/rows.csv.gz", "rt", encoding="utf8", newline="") as src:
        for row in csv.DictReader(src):
            key = (row["model"], int(row["head"]), int(row["draws"]))
            ident = (row["essay"], row["position"], row["rep"])
            if ident in grouped[key]:
                raise ValueError(f"Repeated packet {key} {ident}")
            grouped[key][ident] = row
    expected_models = {"distilgpt2", "opt-125m", "pythia-1b"}
    if set(grouped) != {(m,h,n) for m in expected_models for h in (0,16,64,104,256,418) for n in (2,16,64,256)}:
        raise ValueError("Incomplete strategy grid")
    report = {}
    for (model, head, draws), samples in sorted(grouped.items()):
        with (ROOT / f"results/advice/{model}-records.csv").open(encoding="utf8", newline="") as f:
            truth = {(r["essay"],r["position"],r["rep"]):r for r in csv.DictReader(f) if r["case"]=="primary"}
        if samples.keys() != truth.keys() or len(truth) != 384:
            raise ValueError("Wrong packet population")
        decisions = errors = 0
        for ident,row in samples.items():
            actual = truth[ident]
            if row["packet_sha256"] != actual["sha256"] or abs(float(row["true_kl"]) - float(actual["kl"])) > 1e-10:
                raise ValueError("Truth mismatch")
            if row["decision"] not in {"abstain","0","1"}:
                raise ValueError("Invalid decision")
            if row["decision"] != "abstain":
                decisions += 1
                errors += int(int(row["decision"]) != (float(actual["kl"]) > .01))
        report.setdefault(model, {})[f"{head}+{draws}"] = dict(
            total=len(samples), decisions=decisions, incorrect=errors,
            head_decisions=sum(int(r["head_decides"]) for r in samples.values()),
            mean_reads=mean(int(r["staged_reads"]) for r in samples.values()),
            advice_bytes=48 + 11*head + 7*draws)
    return report


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
