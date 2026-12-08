"""Replay the 26 common-input tables from the repository's compact receipts."""
import argparse
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import struct
import sys

STUDY = Path(__file__).resolve().parent / "research/prospective-audit/selfrun-common-input"
CROSS = STUDY / "external-demand/cross-evaluator"
LEGACY = "fafd73c43c65d9ef77ab6202e0daed5b645ae8f8aa1d7a5bad4562a39a81f3f5"
FIRST_24 = "9ca735da49d2355fa8340b468906f3a773ea580944fad9aa661a9e8ed45402d5"
FIELDS = ("kld", "kld_history", "nll", "nll_base", "p_diff", "same_top",
          "nll2", "nll_base2", "nll_nll_base", "kld2", "p_diff2", "p_diff4")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    return json.loads((CROSS / name).read_bytes())


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, STUDY / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_candidates(models):
    frame, objects, audit = read("ranges.json"), read("objects.json")["objects"], read("tensor-audit.json")
    positions = {c: (list(range(frame["context"] // 2, frame["context"] - 1))
                     if c == frame["entire_chunk"] else frame["sample"][str(c)]) for c in frame["chunks"]}
    keys = {(c, j) for c, group in positions.items() for j in group}
    check(len(keys) == 443 and set(models) == set(objects) - {"native"} == set(audit), "unregistered candidate frame")
    shared_targets = None
    for name in models:
        forward, score = read(f"forwards/{name}.json"), read(f"scores/{name}.json")
        check(forward["model"] == score["candidate"] == name and forward["weight"] == objects[name]
              and audit[name]["weight_sha256"] == objects[name]["sha256"], name + " source identity")
        arrays = forward["arrays"]
        check([a["chunk"] for a in arrays] == frame["chunks"], name + " capture chunks")
        for a in arrays:
            c = a["chunk"]
            check(a["file"] == f"{c}.npy" and a["positions"] == positions[c]
                  and a["shape"] == [len(positions[c]), frame["vocabulary"]]
                  and re.fullmatch(r"[0-9a-f]{64}", a["sha256"]), name + " array receipt")
        rows = score["rows"]
        targets = {(r["chunk"], r["position"]): r["target"] for r in rows}
        check(len(rows) == len(targets) == len(keys) and set(targets) == keys, name + " score coordinates")
        if shared_targets is None:
            shared_targets = targets
        check(targets == shared_targets and all(0 <= t < frame["vocabulary"] for t in targets.values()),
              name + " targets")
        stream = hashlib.sha256()
        for row in rows:
            values = [row[k] for k in FIELDS]
            check(all(map(math.isfinite, values)) and row["same_top"] in (0, 1), name + " nonfinite or invalid score")
            stream.update(struct.pack("<12d", *values))
        check(stream.hexdigest() == score["native_fields_sha256"] and
              score["independently_checked_wires"] == ["native", "effective", "service"], name + " native score receipt")
    return {"candidates": len(models), "signed_array_receipts": len(models) * len(positions),
            "score_rows": len(models) * len(keys), "binary64_fields_per_row": len(FIELDS)}


def check_times():
    runs = read("timing/actual-menu.json")["runs"]
    chunks = read("ranges.json")["chunks"]
    expected = {(r, c, m, u) for r in range(3) for c in chunks for m in ("raw", "native", "effective", "service")
                for u in ("separate", "shared")}
    keys = {(x["repeat"], x["chunk"], x["mode"], x["reuse"]) for x in runs}
    check(len(runs) == len(keys) == 384 and keys == expected, "incomplete or duplicate timing panels")
    check(all(math.isfinite(x["wall_s"]) and x["wall_s"] >= 0 for x in runs), "invalid timing")
    return {"measured_cells": len(runs), "chunks": len(chunks), "repeats": 3}


def verify():
    check(__debug__, "Python assertions must be enabled")
    models = read("environment.json")["model_order"]
    check(len(models) == len(set(models)) == 6, "candidate registration")
    requirements = {"six_candidate_scores": [f"{kind}/{n}.json" for n in models for kind in ("forwards", "scores")],
                    "six_candidate_timings": ["timing/actual-menu.json"]}
    pending = {k: missing for k, files in requirements.items()
               if (missing := [x for x in files if not (CROSS / x).is_file()])}
    menu = "six_candidate_scores" not in pending
    timing = "six_candidate_timings" not in pending
    auxiliary = {}
    with redirect_stdout(io.StringIO()):
        held = load("core_holdout", "external-demand/native-holdout/replay.py").run()
        check(len(held) == 6, "native holdout archive count")
        load("core_flash", "external-demand/flash-next/replay.py").main()
    if menu:
        auxiliary["six_candidate_scores"] = check_candidates(models)
    if timing:
        auxiliary["six_candidate_timings"] = check_times()
    output = io.StringIO()
    with redirect_stdout(output):
        load("common_input_tables", "tables.py").main(public_menu=menu, public_timing=timing)
    data = output.getvalue().encode("utf8")
    sections = [b"## " + x for x in re.split(rb"(?m)^## ", data)[1:]]
    check(data == b"".join(sections) and len(sections) == 24 + menu + timing, "unexpected table count or format")
    check(digest(b"".join(sections[:20])) == LEGACY, "first 20 tables differ from the earlier clean replay")
    check(digest(b"".join(sections[:24])) == FIRST_24, "a registered table differs in the first 24")
    details = []
    for block in sections:
        title, *lines = block.decode("utf8").splitlines()
        rows = [line for line in lines if line.startswith("| ")]
        check(len(rows) >= 3 and all(line.endswith(" |") and line.count("|") == rows[0].count("|") for line in rows),
              "invalid table: " + title)
        details.append({"title": title[3:], "data_rows": len(rows) - 2, "sha256": digest(block)})
    return data, {"planned_tables": 26, "replayed_tables": len(details), "utf8_lf_bytes": len(data),
                  "utf8_lf_sha256": digest(data), "tables": details, "pending_inputs": pending,
                  "holdout_archives": len(held), "flash_positions": 40, "tail_checks": auxiliary}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--available", action="store_true", help="allow an incomplete six-candidate tail with explicit missing inputs")
    p.add_argument("--tables", action="store_true", help="print the reproduced Markdown, submission status goes to stderr")
    args = p.parse_args()
    data, receipt = verify()
    if args.tables:
        sys.stdout.buffer.write(data)
        print(json.dumps({k: v for k, v in receipt.items() if k != "tables"}), file=sys.stderr)
    else:
        print(json.dumps(receipt, indent=2, ensure_ascii=False))
    return int(not args.available and bool(receipt["pending_inputs"]))


if __name__ == "__main__":
    sys.exit(main())
