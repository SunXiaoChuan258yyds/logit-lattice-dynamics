"""Replay versioned common-input tables from the repository's compact receipts."""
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
FIRST_26 = "e0bdfbd942107ae8952f8a856710efc29856606871cc3e754c6876e25402a9d8"
FIRST_28 = "963b4c5ffd68f2069d2947fb7b1cf56bce18d40fd69faa4568973fdb3289b61e"
FIRST_30 = "40f45997c1bcc6b16742b098bf6d7fee7e35ae92b104ce6f82817e9d90d16ccb"
FIRST_32 = "76015948ca2ac406845df93441beaa64ad2951d72cc3eb562c8c5941eca822ea"
FIRST_36 = "d47dce97a7eabe7a3f631ac9f93bc845caba4b6d2de4de7ce63c4e08dc87b4da"
FIRST_45 = "25d34476925413732a810a61933ec72f0832b1e18c5fa0b19ec390c6cebe89c4"
FIRST_46 = "9cdfbd54ca5aac8e8c07543f47291b2072e2fdadf4138ad00d49ac9db84a5904"
FIRST_47 = "220f2d66b20c26cd03746ed0205079fdc5725b7c4e2ad4f205407dcead5ade69"
FIRST_48 = "93b0a4d9f9c86930011f7f8b55e6d42bb44610d5d3ca431bcbc3cd5bf1cf65fc"
FIRST_49 = "804f9a1afe6335954518de761a7c6dd357e6eceed44b20271c124e652f1d23f0"
NATURAL_TABLES = {
    46: "7fe753ac292e6745cfe10a05866741cf8297037b0ef1e8396ae975f5ad3b95ab",
    47: "77110086e4e5bae7f4388505cfab307ec7f37243b6762b387475f4d3e377cdc3",
    48: "c424e93d5afb357eb9f6bad9092f5c6a1e5c219f8d36eda223e4743466ba7029",
    49: "6b73b54197a9319625c225bac0f10eb1e287a599fb64fb08ecccbb50847d2850",
}
VERSIONS = (26,28,30,32,34,36,40,41,42,43,44,45,46,47,48,49)
FIRST_44 = "c481dfde81861be869b72bd6f0ea1c2d286b6c52ea6b30802a4d21db42262a0a"
FIRST_43 = "f9e161ac653efa321247397a3f14511f1138d35d48b4e2aa473f3573ef9c074c"
FIRST_42 = "7741fba3c822acb93b0536ee4b33001b7c584029516c5724cf8be96134486949"
FIRST_41 = "e37f7e5bf324fffa20ae510b9266b4b03fd08e79be88abd54bea29af0cd0ba4e"
FIRST_40 = "5b906561d12960d4aff22b5ec6b649e1586e3104cfb7e3b0588778ae788b46f0"
FULL_34 = "64e1878a3f29080d3ab267da8a788dd3e2ed5440c05b0e8bfc98265717277307"
WHOLE_TABLE = "fb46d29c0338b3661dda44606ebf14a5251072e58c80303e8c6972a5ee85c97e"
CROSSOVER_TABLE = "7e7ff72aa57847774113de77f442f6606fda463a913a8ef3870687bcb41001f6"
HARD_CAP_TABLE = "3c929b0b3679201128a04085c1a3201cb1b2523bca0eb48bab760dca29356aa5"
READER_TABLE = "4ec3e73c81c7cb528801834482c4263ea569c188b564f3221da5c8d605c7221c"
CATALOGUE_TABLE = "b3845a047f951a78c30533084cfa51abb0873de9675eec5df632f2df6765637c"
OCTOBER_TABLE = "f03a1f926aeee28e49b09902c4167d046db85bc5f6c9a3209731460103047f59"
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


def verify(through=VERSIONS[-1]):
    check(__debug__, "Python assertions must be enabled")
    check(through in VERSIONS, "unsupported table version")
    models = read("environment.json")["model_order"]
    check(len(models) == len(set(models)) == 6, "candidate registration")
    requirements = {"six_candidate_scores": [f"{kind}/{n}.json" for n in models for kind in ("forwards", "scores")],
                    "six_candidate_timings": ["timing/actual-menu.json"]}
    pending = {k: missing for k, files in requirements.items()
               if (missing := [x for x in files if not (CROSS / x).is_file()])}
    menu = "six_candidate_scores" not in pending
    timing = "six_candidate_timings" not in pending
    late = load("late_core_receipts","external-demand/late_tables.py") if through>26 else None
    selected = []
    for number in range(27,through+1):
        missing = [f"external-demand/{path}" for path in late.REQUIRED[number] if not (late.HERE/path).is_file()]
        if number in (27,30) and not menu:
            missing += ["external-demand/cross-evaluator/"+path for path in pending["six_candidate_scores"]]
        if missing:
            pending[f"table_{number}"] = missing
        else:
            selected.append(number)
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
        load("common_input_tables", "tables.py").main(public_menu=menu, public_timing=timing,late_numbers=selected)
    data = output.getvalue().encode("utf8")
    sections = [b"## " + x for x in re.split(rb"(?m)^## ", data)[1:]]
    numbers = [*range(1,25),*([25] if menu else []),*([26] if timing else []),*selected]
    check(data == b"".join(sections) and len(sections) == len(numbers), "unexpected table count or format")
    check(digest(b"".join(sections[:20])) == LEGACY, "first 20 tables differ from the earlier clean replay")
    check(digest(b"".join(sections[:24])) == FIRST_24, "a registered table differs in the first 24")
    if menu and timing:
        check(digest(b"".join(sections[:26]))==FIRST_26, "the original 26-table output changed")
        for n,expected in ((28,FIRST_28),(30,FIRST_30),(32,FIRST_32),(34,FULL_34),(36,FIRST_36),(40,FIRST_40),(41,FIRST_41),(42,FIRST_42),(43,FIRST_43),(44,FIRST_44),(45,FIRST_45),(46,FIRST_46),(47,FIRST_47),(48,FIRST_48),(49,FIRST_49)):
            if numbers[:n]==list(range(1,n+1)):
                check(digest(b"".join(sections[:n]))==expected,f"the {n}-table output changed")
    details = []
    for number,block in zip(numbers,sections):
        snapshot = {29:WHOLE_TABLE,30:CROSSOVER_TABLE,31:HARD_CAP_TABLE,32:READER_TABLE,
                    33:CATALOGUE_TABLE,34:OCTOBER_TABLE,**NATURAL_TABLES}.get(number)
        if snapshot:
            check(digest(block)==snapshot,f"registered table {number} output changed")
        title, *lines = block.decode("utf8").splitlines()
        rows = [line for line in lines if line.startswith("| ")]
        check(len(rows) >= 3 and all(line.endswith(" |") and line.count("|") == rows[0].count("|") for line in rows),
              "invalid table: " + title)
        details.append({"number":number,"title": title[3:], "data_rows": len(rows) - 2, "sha256": digest(block)})
    return data, {"planned_tables": through, "replayed_tables": len(details), "utf8_lf_bytes": len(data),
                  "utf8_lf_sha256": digest(data), "tables": details, "pending_inputs": pending,
                  "holdout_archives": len(held), "flash_positions": 40, "tail_checks": auxiliary}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--through", type=int, choices=VERSIONS, default=VERSIONS[-1], help="target table version (default: all available versions)")
    p.add_argument("--available", action="store_true", help="verify ready tables and identify missing inputs by table")
    p.add_argument("--tables", action="store_true", help="print the reproduced Markdown, submission status goes to stderr")
    args = p.parse_args()
    data, receipt = verify(args.through)
    if args.tables:
        if args.available or not receipt["pending_inputs"]:
            sys.stdout.buffer.write(data)
        print(json.dumps({k: v for k, v in receipt.items() if k != "tables"}), file=sys.stderr)
    else:
        print(json.dumps(receipt, indent=2, ensure_ascii=False))
    return int(not args.available and bool(receipt["pending_inputs"]))


if __name__ == "__main__":
    sys.exit(main())
