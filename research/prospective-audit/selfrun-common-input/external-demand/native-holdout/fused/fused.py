"""Compare emitting a compact archive during a scheduled cold full-packet read."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cost import RAW, pipeline
from demand import census


class MeasuredInput:
    def __init__(self, path):
        self.path = path
        self.reads = 0
        self.bytes = 0

    def read_bytes(self):
        data = self.path.read_bytes()
        self.reads += 1
        self.bytes += len(data)
        return data


def measure():
    holdout = json.loads((HERE.parent / "holdout.json").read_bytes())["panels"]
    pilots = {x["repo"]: x["predicted"] for x in json.loads((HERE.parent / "forecast.json").read_bytes())}
    menus = {x["repo"]: x["counts"] for x in census()}
    results = []
    for panel in holdout:
        repo = panel["repo"]
        source = RAW / panel["object_sha"] / "holdout-full.nhp"
        full, effective = (panel["stats"][k] for k in ("full", "effective"))
        source_digest = hashlib.sha256(source.read_bytes()).hexdigest()
        assert source_digest == panel["panel_sha256"]["full"]
        served = []
        def serve(chunk, index, target, row):
            served.append((chunk, index, target, hashlib.sha256(row).hexdigest()))
        counted = MeasuredInput(source)
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "new.nhp"
            pipeline(counted, "full", "effective", output, visit_row=serve)
            output_digest = hashlib.sha256(output.read_bytes()).hexdigest()
            assert (counted.reads, counted.bytes, output.stat().st_size) == (1, full, effective)
            assert output_digest == panel["panel_sha256"]["effective"]
        # Independent visit to the original using the ordinary read-only path.
        direct = pipeline(source, "full", "read")
        assert [x[-1] for x in served] == [hashlib.sha256(row).hexdigest() for row in direct]
        assert len(served) == 8
        first = full // (full-effective) + 1
        pilot = pilots[repo]
        pilot_first = pilot["full"] // (pilot["full"] - pilot["effective"]) + 1
        uses = []
        for n in [1, *menus[repo]]:
            keep = n * full
            fused = full + effective + (n-1)*effective
            retrofit = full + effective + n*effective
            assert keep-fused == n*(full-effective)-full and retrofit-fused == effective
            uses.append(dict(scans=n, keep_bytes=keep, fused_bytes=fused,
                             fused_saving=keep-fused, separate_saving=keep-retrofit))
        results.append(dict(repo=repo, original=source_digest, effective=output_digest,
                            full_bytes=full,effective_bytes=effective,reads=counted.reads,
                            served=served, pilot_first_positive=pilot_first,
                            observed_first_positive=first, uses=uses))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    data = measure()
    receipt = HERE / "measurements.json"
    if args.save and not receipt.exists():
        receipt.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    assert json.loads(receipt.read_bytes()) == json.loads(json.dumps(data))
    for item in data:
        use = item["uses"][1]
        print(item["repo"], use["scans"], use["separate_saving"], use["fused_saving"],
              item["pilot_first_positive"], item["observed_first_positive"])
