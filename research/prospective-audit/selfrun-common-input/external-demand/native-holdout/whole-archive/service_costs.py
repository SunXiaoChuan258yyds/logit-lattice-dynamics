"""Three full scans of one object: compare policies at two different starting inventories."""
import argparse
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def compare(raw, full, effective, scans):
    if min(raw, full, effective, scans) <= 0:
        raise ValueError("The sizes and scan count must be positive")
    # A compact reader is integrated into the service. Reads and writes each
    # count one byte. CPU, filesystem cache and per-client seeks are unpriced.
    start_raw = {
        "serve_raw": scans * raw,
        "keep_full_after_first_raw_read": raw + scans * full,
        "keep_effective_after_first_raw_read": raw + scans * effective,
    }
    start_full = {
        "serve_existing_full": scans * full,
        "convert_full_in_separate_job_then_serve": full + (scans+1) * effective,
        "serve_first_full_and_convert": full + scans * effective,
    }
    assert (start_full["serve_existing_full"] - start_full["serve_first_full_and_convert"]
            == scans*(full-effective)-full)
    assert (start_raw["keep_full_after_first_raw_read"] - start_raw["keep_effective_after_first_raw_read"]
            == scans*(full-effective))
    return {"starting_raw": start_raw, "starting_precompressed": start_full}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--predicted", action="store_true")
    cli.add_argument("--save", action="store_true")
    args = cli.parse_args()
    pred = json.loads((HERE/"prediction.json").read_bytes())
    raw = pred["source_bytes"]
    if args.predicted:
        f = pred["pooled"]["all16"]
        sizes = {"forecast_NKARCH1": (f["full_bytes"], f["effective_bytes"])}
    else:
        end = json.loads((HERE/"result.json").read_bytes())
        control = json.loads((HERE/"zstd.json").read_bytes())
        assert end["all"]["native_bytes"] == raw
        a = end["archives"]
        best = control["best_by_class_with_one_byte"]
        sizes = {"row_addressable": (a["lossless"]["archive_bytes"],a["effective"]["archive_bytes"]),
                 "best_whole_scan": (best["lossless"],best["effective"])}
    entry = {k:compare(raw,f,e,3) for k,(f,e) in sizes.items()}
    out = {"observed_completed_sessions": 3, "raw_bytes": raw, "cost_units": "logical bytes read plus written",
           "physical_storage_trace": None, "costs": entry}
    encoded = (json.dumps(out, indent=2)+"\n").encode()
    if args.save:
        if args.predicted:
            raise ValueError("The result receipt records measured sizes only")
        path = HERE/"service-costs.json"
        if path.exists() and path.read_bytes() != encoded:
            raise ValueError("Service receipt differs")
        path.write_bytes(encoded)
    print(encoded.decode(), end="")


if __name__ == "__main__":
    main()
