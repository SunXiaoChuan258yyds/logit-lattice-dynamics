"""Open the registered dense teacher after the forecast lock and audit its fixed menus."""
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from functools import lru_cache


def decode_rank(names, payload):
    """The receiver only has the public file IDs and the rank index."""
    names = sorted(names)
    if len(names) not in (2, 3) or len(set(names)) != len(names):
        raise ValueError("Expected a distinct file pair or triple")
    orders = list(itertools.permutations(names))
    index = int.from_bytes(payload, "big")
    if len(payload) != ((len(orders) - 1).bit_length() + 7) // 8 or index >= len(orders):
        raise ValueError("Invalid permutation index")
    order = orders[index]
    return [{"names": list(s), "pick": min(s, key=order.index)}
            for k in range(1, len(names) + 1) for s in itertools.combinations(names, k)]


if __name__ == "__main__":
    if sys.argv[1:2] != ["--decode-rank"]:
        raise SystemExit("Use the post-lock reveal entry point")
    print(json.dumps(decode_rank(sys.argv[2:], sys.stdin.buffer.read())))
    raise SystemExit(0)


import numpy as np

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent
ROOT = AUDIT.parents[1]
sys.path.insert(0, str(AUDIT / "external-tasks"))
from reader import mean_bounds
from market_score import certified_softmax, opened_bounds


def _verified(path, expected, length=None):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected or (length is not None and len(raw) != length):
        raise ValueError(f"File hash or byte count mismatch: {path}")
    return raw


def _registration(name):
    activation = json.loads((HERE / "activation.json").read_bytes())
    raw = (HERE / name).read_bytes()
    git_object = b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw
    if hashlib.sha1(git_object).hexdigest() != activation["registered_blobs"][name]:
        raise ValueError(f"{name} differs from the publicly activated registration")
    return json.loads(raw)


def _array(raw, shape):
    with io.BytesIO(raw) as stream:
        value = np.load(stream, allow_pickle=False)
        if (value.dtype.str != "<f4" or value.shape != shape or stream.tell() != len(raw)
                or not np.isfinite(value).all()):
            raise ValueError(f"Invalid finite FP32 capture, expected shape {shape}")
    return value


def _registered_documents(family, base_dir):
    reg = json.loads(_verified(AUDIT / "chronological-release/rows.json",
                               _registration("baseline.json")["teacher_rows_sha256"]))
    if family == "gpt2":
        r = reg["gpt2"]
        return [("onnx", r["tokens"], r["positions0"])]
    if family != "qwen":
        raise ValueError("Unknown registered checkpoint")
    paths = [base_dir / "corpus/all-cases.json", ROOT.parent.parent / "q35-market/metadata/corpus/all-cases.json"]
    path = next((p for p in paths if p.is_file()), None)
    if path is None:
        raise FileNotFoundError("The registered Qwen source corpus is required to derive the next-token labels")
    corpus = json.loads(_verified(path, reg["qwen_casefile_sha256"]))
    tokens = {d["id"]: d["token_ids"] for d in corpus["cases"]}
    documents = []
    for spec in reg["qwen"]:
        ids = tokens[spec["case"]]
        packed = json.dumps(ids, separators=(",", ":")).encode()
        if len(ids) != spec["n_tokens"] or hashlib.sha256(packed).hexdigest() != spec["token_ids_sha256"]:
            raise ValueError("Qwen token IDs disagree with the registered panel")
        documents.append((spec["case"], ids, spec["positions0"]))
    return documents


@lru_cache(maxsize=2)
def _incumbent(family):
    alias = {"gpt2": "al", "qwen": "vultr"}[family]
    old = AUDIT / "chronological-release"
    source = json.loads((old / "sources.json").read_bytes())["candidates"][family][alias]
    raw = json.loads((old / "raw-index.json").read_bytes())["files"]
    key = f"{source['repo']}@{source['first_commit']}/{source['path']}"
    capture_hash = raw[f"capture/{family}-{alias}/complete.json"]["sha256"]
    return key, source["sha256"], capture_hash


def _capture(family, name, entry, base_dir, documents, v):
    path = base_dir / entry["capture_path"]
    raw = _verified(path, entry["capture_sha256"])
    receipt = json.loads(raw)
    metadata_bytes = len(raw)
    modern = "status" in receipt
    if modern:
        if (receipt["status"] != "complete" or receipt["file_sha256"] != entry["file_sha256"]
                or receipt["event_key"] != name or receipt["family"] != family or receipt["threads"] != 4):
            raise ValueError(f"Capture identity or runtime mismatch for {name}")
    else:
        if path.name != "complete.json" or (name, entry["file_sha256"], entry["capture_sha256"]) != _incumbent(family):
            raise ValueError("Unregistered legacy capture")
        preflight_raw = _verified(path.with_name("preflight.json"), receipt["preflight"])
        pre = json.loads(preflight_raw)
        if (pre["file_sha256"] != entry["file_sha256"] or pre["valid"] != v or pre["vocab_differences"] != 0
                or pre["catalogue_token_sha256"] != pre["official_token_sha256"]):
            raise ValueError("Incumbent vocabulary or candidate identity mismatch")
        metadata_bytes += len(preflight_raw)
    docs = receipt["documents"]
    if len(docs) != len(documents):
        raise ValueError(f"Capture document count mismatch for {name}")
    for actual, (case, ids, positions) in zip(docs, documents):
        token_hash = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        if (actual["case"] != case or actual["n_tokens"] != len(ids)
                or actual["n_positions"] != len(positions)
                or (modern and (actual["positions0"] != positions or actual["token_ids_sha256"] != token_hash))
                or actual.get("file_sha256", receipt.get("file_sha256")) != entry["file_sha256"]):
            raise ValueError(f"Candidate document or positions mismatch at {name}: {case}")
    return path.parent, receipt, metadata_bytes


def _normalized(row):
    values = row.astype(np.float64)
    values -= values.max()
    return values - math.log(float(np.exp(values).sum()))


def _read_document(folder, spec, positions, v):
    raw = _verified(folder / (spec["case"] + ".npy"), spec["sha256"], spec["bytes"])
    return _array(raw, (len(positions), v))


def _dense_pass(family, teacher_path, budget, entries, base_dir, docs, pairs, audit):
    start = time.perf_counter()
    cpu = time.process_time()
    tick = time.perf_counter()
    n, v = budget["n"], budget["v"]
    raw = _verified(teacher_path, budget["teacher_sha256"])
    teacher_bytes = len(raw)
    teacher = _array(raw, (n, v))
    del raw
    teacher_seconds = time.perf_counter() - tick
    if sum(len(p) for _, _, p in docs) != n:
        raise ValueError("Registered positions disagree with the teacher shape")
    tick = time.perf_counter()
    entries_by_name = {k: _capture(family, k, e, base_dir, docs, v) for k, e in entries.items()}
    metadata_seconds = time.perf_counter() - tick
    manifest_bytes = sum(size for _, _, size in entries_by_name.values())
    capture_seconds = {k: rec["native_seconds"] if "native_seconds" in rec else rec["seconds"]
                       for k, (_, rec, _) in entries_by_name.items()}
    file_bytes = {k: 0 for k in entries}
    metrics = {k: {"kl": [], "cross_entropy": [], "nll": [], "hits": 0} for k in entries}
    gap_rows = {pair: [] for pair in pairs}
    candidate_seconds = 0.0
    offset = 0
    for d, (_, ids, positions) in enumerate(docs):
        tick = time.perf_counter()
        arrays = {}
        for name, (folder, receipt, _) in entries_by_name.items():
            spec = receipt["documents"][d]
            arrays[name] = _read_document(folder, spec, positions, v)
            file_bytes[name] += spec["bytes"]
        candidate_seconds += time.perf_counter() - tick
        for j, pos in enumerate(positions):
            t = teacher[offset + j]
            lp = _normalized(t)
            p = np.exp(lp)
            norms = {}
            if audit:
                certified = certified_softmax(t)
            for name, rows in arrays.items():
                row = rows[j]
                lq = _normalized(row)
                stats = metrics[name]
                if audit:
                    norms[name] = certified_softmax(row)[2]
                    stats["kl"].append(float(np.sum(p * (lp - lq))))
                    if pos + 1 < len(ids):
                        target = ids[pos + 1]
                        if not 0 <= target < v:
                            raise ValueError("Registered next token outside the valid vocabulary")
                        stats["nll"].append(float(-lq[target]))
                        stats["hits"] += int(np.argmax(row) == target)
                else:
                    stats["cross_entropy"].append(float(-np.sum(p * lq)))
            if audit:
                for a, b in pairs:
                    interval = opened_bounds(certified, arrays[a][j].astype(float), arrays[b][j].astype(float),
                                             norms[a], norms[b])
                    gap_rows[a, b].append(interval)
        offset += len(positions)
    costs = {"teacher_array_bytes": teacher_bytes, "teacher_sha256": budget["teacher_sha256"],
             "teacher_read_hash_load_wall_seconds": teacher_seconds,
             "candidate_array_bytes": sum(file_bytes.values()), "candidate_array_bytes_by_file": file_bytes,
             "candidate_capture_metadata_bytes": manifest_bytes, "candidate_metadata_wall_seconds": metadata_seconds,
             "candidate_read_hash_load_wall_seconds": candidate_seconds,
             "candidate_forward_receipt_seconds": capture_seconds,
             "candidate_forward_reused": True, "fresh_candidate_forward_seconds": 0,
             "wall_seconds": time.perf_counter() - start, "cpu_seconds": time.process_time() - cpu}
    if not audit:
        return {k: math.fsum(s["cross_entropy"]) / n for k, s in metrics.items()}, costs
    scores = {k: {"mean_kl": math.fsum(s["kl"]) / n,
                  "mean_nll": math.fsum(s["nll"]) / len(s["nll"]) if s["nll"] else None,
                  "hits": s["hits"], "n_labels": len(s["nll"])} for k, s in metrics.items()}
    # The two outward-rounded additions in mean_bounds widen exact zero;
    # exact equality of all row pairs already proves a tie for the panel.
    gaps = {pair: ([0.0, 0.0] if all(lo == hi == 0 for lo, hi in rows) else mean_bounds(rows))
            for pair, rows in gap_rows.items()}
    return scores, gaps, costs


def _oriented(gaps, a, b):
    if a == b:
        return 0., 0.
    if a < b:
        return gaps[a, b]
    lo, hi = gaps[b, a]
    return -hi, -lo


def _sender(family, teacher, budget, entries, base, docs, names, gaps):
    start = time.perf_counter()
    cpu = time.process_time()
    estimates, costs = _dense_pass(family, teacher, budget, {k: entries[k] for k in names},
                                   base, docs, (), False)
    order = tuple(sorted(names, key=lambda k: (estimates[k], k)))
    orders = list(itertools.permutations(sorted(names)))
    bits = (len(orders) - 1).bit_length()
    payload = orders.index(order).to_bytes((bits + 7) // 8, "big")
    costs.update(wall_seconds=time.perf_counter() - start, cpu_seconds=time.process_time() - cpu)
    start = time.perf_counter()
    result = subprocess.run([sys.executable, "-I", "-S", str(Path(__file__).resolve()),
                             "--decode-rank", *sorted(names)], input=payload, capture_output=True, check=True)
    decode_wall = time.perf_counter() - start
    decoded = json.loads(result.stdout)
    if [row["names"] for row in decoded] != [list(s) for k in range(1, len(names) + 1)
                                             for s in itertools.combinations(sorted(names), k)]:
        raise ArithmeticError("Rank decoder missed one or more nonempty menus")
    for row in decoded:
        chosen = row["pick"]
        if chosen not in row["names"]:
            raise ArithmeticError("Decoded choice lies outside its menu")
        others = [k for k in row["names"] if k != chosen]
        bounds = [(k, _oriented(gaps, chosen, k)) for k in others]
        if any(lo > 0 or (lo == 0 and k < chosen) for k, (lo, hi) in bounds):
            row["verification"] = "incorrect"
        elif all(hi < 0 or (hi == 0 and chosen < k) for k, (lo, hi) in bounds):
            row["verification"] = "verified"
        else:
            row["verification"] = "unresolved"
    return {"order": list(order), "rank_bits": bits, "wire_bytes": len(payload), "payload_hex": payload.hex(),
            "sender": costs, "receiver_wall_seconds": decode_wall, "decoded": decoded,
            "all_submenus_verified": all(r["verification"] == "verified" for r in decoded)}


def family_truth(family, teacher_path, candidates, base_dir, menus):
    """Score one locked family. Each menu is a name list or a mapping containing 'names'."""
    base = Path(base_dir)
    budgets = _registration("budgets.json")["families"]
    budget = budgets[family]
    teacher = base / teacher_path
    documents = _registered_documents(family, base)
    if any(e.get("status", "complete") not in ("complete", "ok", "failed", "capture_failed")
           for e in candidates.values()):
        raise ValueError("Unrecognized locked capture status")
    active = {k: e for k, e in candidates.items() if e.get("status", "complete") in ("complete", "ok")}
    failed = set(candidates) - set(active)
    names_by_menu = {}
    result = {}
    for key, spec in menus.items():
        names = spec["names"] if isinstance(spec, dict) else spec
        if not isinstance(names, (tuple, list)) or len(names) not in (2, 3) or len(set(names)) != len(names):
            raise ValueError(f"Invalid prospective menu {key}")
        if set(names) - set(candidates):
            raise ValueError(f"Menu refers to an unregistered event: {key}")
        if failed.intersection(names) or (isinstance(spec, dict) and spec.get("status", "ok") != "ok"):
            result[key] = {"status": "capture_failed", "names": list(names)}
        else:
            names_by_menu[key] = sorted(names)
    pairs = sorted({p for names in names_by_menu.values() for p in itertools.combinations(names, 2)})
    scores, gaps, costs = _dense_pass(family, teacher, budget, active, base, documents, pairs, True)
    for key, names in names_by_menu.items():
        regrets = {}
        for a in names:
            bounds = [_oriented(gaps, a, b) for b in names]
            regrets[a] = [max(row[0] for row in bounds), max(row[1] for row in bounds)]
        result[key] = {"status": "ok", "names": names, "regret_intervals": regrets,
                       "pair_intervals": [{"left": a, "right": b, "interval": gaps[a, b]}
                                          for a, b in itertools.combinations(names, 2)],
                       "rank_only_sender": _sender(family, teacher, budget, active, base, documents, names, gaps)}
    return {"family": family, "n_positions": budget["n"], "vocabulary": budget["v"],
            "candidates": scores, "menus": result, "dense_audit": costs}
