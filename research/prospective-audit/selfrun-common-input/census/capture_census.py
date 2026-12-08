"""Capture every registered four-block deployment candidate on the same causal rows."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY))
from capture import BASE, REPO, REFERENCES, VOCAB, Runtime, capture_model, digest_file, read, save_json

REGISTRATION = "e71aea52468ca5da01c16a133e65a9ead1cf739f"
STRATA = ("early", "middle", "late")
LENGTHS = {"smol135": 30, "qwen05": 24}


def registered(path):
    relative = path.relative_to(REPO).as_posix()
    data = subprocess.check_output(["git", "show", f"{REGISTRATION}:{relative}"], cwd=REPO)
    if data.replace(b"\r\n", b"\n") != path.read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError(f"{path.name} differs from the registered object")


def link(source, dest):
    if not dest.exists():
        os.link(source, dest)
    if digest_file(dest) != digest_file(source):
        raise ValueError(f"Link mismatch {dest.name}")


def verify_output(record, path, rows_hash, shape):
    if record["sha256"] != digest_file(path) or record["rows_sha256"] != rows_hash:
        raise ValueError(f"Capture binding mismatch: {path.name}")
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    if list(matrix.shape) != shape or record["shape"] != shape or matrix.dtype.str != "<f4":
        raise ValueError(f"Invalid shape or dtype: {path.name}")


def reuse(original, dest, alias, name, model_hash, doc_hash, rows_hash, family):
    src = original / (alias + "-capture.json")
    old = read(src)
    if old["alias"] != alias or old["family"] != family or old["model_sha256"] != model_hash:
        raise ValueError(f"Overlap model mismatch {alias}")
    if old["documents_sha256"] != doc_hash:
        raise ValueError(f"Overlap documents mismatch {alias}")
    source = original / old["file"]
    verify_output(old, source, rows_hash, [24, VOCAB[family]])
    path = dest / (name + ".npy")
    link(source, path)
    record = dict(old, alias=name, file=path.name, array_sha256={name: old["sha256"]},
                  original_alias=alias, original_registration=old["registration"],
                  registration=REGISTRATION, source_receipt_sha256=digest_file(src),
                  capture_mode="reused; byte-identical to initial draw")
    save_json(dest / (name + "-capture.json"), record)
    return record


def run(args):
    from quantize import QuantizationFamily
    family = args.family
    work = args.work.resolve()
    root = work / "census"
    out = root / family
    out.mkdir(parents=True, exist_ok=True)
    old = work / family
    doc_path = STUDY / "documents.json"
    menu_path = STUDY / "records/menus.json"
    for path in (doc_path, menu_path, HERE/"PROTOCOL.md"):
        registered(path)
    docs, doc_hash = read(doc_path), digest_file(doc_path)
    previous = read(menu_path)["families"][family]["files"]
    by_start = {entry["promoted_blocks"][0]: alias for alias, entry in previous.items()}
    if len(by_start) != 3:
        raise ValueError("Original draw lacks three distinct starts")
    link(old/"rows.json", out/"rows.json")
    rows_hash = digest_file(out/"rows.json")
    if rows_hash != read(old/"candidates-capture.json")["rows_sha256"]:
        raise ValueError("Frozen input rows differ from the original study")
    dll_hash = digest_file(args.dll/"llama.dll")
    if dll_hash != read(REFERENCES)["dll"]:
        raise ValueError("Unexpected native runtime")
    rt = Runtime(args.dll)
    options = SimpleNamespace(family=family, threads=4, registration=REGISTRATION)
    entries = {}
    stratum_size = LENGTHS[family]//3
    with QuantizationFamily(family, work=work, census_work=root) as generator:
        for group, stratum in enumerate(STRATA):
            for start in range(group*stratum_size, (group+1)*stratum_size-3):
                name = f"block-{start:02d}"
                alias = by_start.get(start)
                model_info = out / (name+"-model.json")
                native_info = out / (name+"-capture.json")
                rec_file = out / (name+".npy")
                entry = {"start": start, "stratum": stratum, "overlap_alias": alias}
                try:
                    if native_info.exists() and model_info.exists() and rec_file.exists():
                        cap, identity = read(native_info), read(model_info)
                    else:
                        with generator.model(start) as (weight, identity):
                            identity = dict(identity)
                            sha = identity["model_sha256"]
                            if identity["model_bytes"] != previous[stratum]["bytes"]:
                                raise ValueError(f"Different deployment bytes for {name}")
                            if alias:
                                if sha != previous[alias]["sha256"]:
                                    raise ValueError(f"Prior menu file mismatch {alias}")
                                cap = reuse(old, out, alias, name, sha, doc_hash, rows_hash, family)
                            else:
                                cap = capture_model(options, rt, out, name, Path(weight), sha, docs, doc_hash, dll_hash)
                            save_json(model_info, identity)
                    if cap["model_sha256"] != identity["model_sha256"] or cap["registration"] != REGISTRATION:
                        raise ValueError(f"Capture and model identity disagree for {name}")
                    verify_output(cap, rec_file, rows_hash, [24, VOCAB[family]])
                    entry.update(status="ok", file=rec_file.name, sha256=cap["sha256"],
                                 model_sha256=identity["model_sha256"], model_bytes=identity["model_bytes"],
                                 model_receipt=model_info.name, model_receipt_sha256=digest_file(model_info),
                                 capture_receipt=native_info.name, capture_receipt_sha256=digest_file(native_info))
                except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
                    entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                entries[name] = entry
                print(f"{family} {name} {entry['status']}", flush=True)
    manifest = {
        "family": family, "registration": REGISTRATION, "rows_sha256": rows_hash,
        "documents_sha256": doc_hash, "rows": "rows.json", "shape": [24, VOCAB[family]],
        "census_script_sha256": digest_file(Path(__file__)), "llama_dll_sha256": dll_hash,
        "array_sha256": {name: entry["sha256"] for name, entry in entries.items() if entry["status"] == "ok"},
        "candidates": entries,
    }
    save_json(out/"manifest.json", manifest)
    print(f"{family} completed {len(manifest['array_sha256'])}/{len(entries)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=VOCAB)
    parser.add_argument("--work", type=Path, default=BASE/"selfrun-common-input")
    parser.add_argument("--dll", type=Path, default=BASE/"native-cache/bin")
    run(parser.parse_args())
