"""Draw the registered block runs once, then build and audit their deployable GGUF menus."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BASE = REPO.parent
sys.path.insert(0, str(REPO / "experiments"))
from rank_native_gguf import digest_file, inspect

BLOCKS = {"smol135": 30, "qwen05": 24}
LABELS = ("early", "middle", "late")
PROJECTIONS = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_down", "ffn_gate", "ffn_up")
EXECUTABLES = {
    "llama-quantize.exe": "83d3375aba61ec5b13f957e59fe94ea7ee4177a39a4a3b619a00e810eb1834e2",
    "llama-quantize-impl.dll": "4a7c0e56f1c9a2d47d5c9efd891995d4801a0c507eef44c2094357717a98c389",
    "llama.dll": "003d86c9d40d9fb344d46de8265fd2ad64dbe2dd9e3661e1a0970e4c72675171",
}


def runs(seed_hex):
    seed = bytes.fromhex(seed_hex)
    if len(seed) != 32:
        raise ValueError("Expected a 32-byte seed")
    result = {}
    for family, blocks in BLOCKS.items():
        result[family] = {}
        for index, label in enumerate(LABELS):
            lo, hi = blocks * index // 3, blocks * (index + 1) // 3
            options = hi - lo - 3
            prefix = b"postcache-menu-v1\0" + seed + b"\0" + family.encode() + b"\0" + label.encode() + b"\0"
            for counter in itertools.count():
                u = int.from_bytes(hashlib.sha256(prefix + counter.to_bytes(4, "big")).digest(), "big")
                if u < 2**256 - 2**256 % options:
                    start = lo + u % options
                    result[family][label] = list(range(start, start + 4))
                    break
    return result


def publish(path, data):
    raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Existing receipt differs: {path}")
        return
    with path.open("xb") as stream:
        stream.write(raw)


def draw(args):
    if digest_file(args.packet_lock) != args.packet_sha256:
        raise ValueError("Packet-lock SHA-256 differs")
    local = git_frozen(args.packet_lock, args.packet_commit)
    git_frozen(Path(__file__), args.packet_commit)
    if args.menu_lock.exists():
        lock = json.loads(args.menu_lock.read_bytes())
        if (lock["packet_sha256"] != args.packet_sha256 or lock["packet_commit"] != local
                or lock["runs"] != runs(lock["seed_hex"])):
            raise ValueError("Existing draw conflicts with the frozen preconditions")
        return
    # Reserve the unique receipt before requesting entropy, so concurrent launches cannot draw again.
    with args.menu_lock.open("x", encoding="utf8", newline="\n") as stream:
        seed_hex = secrets.token_bytes(32).hex()
        lock = {"packet_commit": local, "packet_sha256": args.packet_sha256,
                "mapping_sha256": digest_file(Path(__file__)), "seed_hex": seed_hex, "runs": runs(seed_hex)}
        json.dump(lock, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def git_frozen(path, rev):
    relative = path.resolve().relative_to(REPO).as_posix()
    commit = subprocess.check_output(["git", "rev-parse", "--verify", rev + "^{commit}"], cwd=REPO, text=True).strip()
    frozen = subprocess.check_output(["git", "show", f"{commit}:{relative}"], cwd=REPO)
    if frozen.replace(b"\r\n", b"\n") != path.read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError(f"File differs from its commit: {path}")
    return commit


def names_for(layers):
    return [f"blk.{block}.{projection}.weight" for block in layers for projection in PROJECTIONS]


def verify_candidate(path, reference, names):
    table = inspect(path, tensor_table=True)
    if set(table) != set(reference) or not set(names) <= set(table):
        raise ValueError(f"Tensor inventory mismatch: {path}")
    for name, original in reference.items():
        tensor = table[name]
        matrix = len(original["shape"]) == 2
        required = "Q8_0" if name in names else "Q4_0" if matrix else original["type"]
        if tensor["shape"] != original["shape"] or tensor["type"] != required:
            raise ValueError(f"{path.name}: {name}, expected {required}, saw {tensor}")
        if not matrix and tensor["sha256"] != original["sha256"]:
            raise ValueError(f"{path.name}: changed nonmatrix weight {name}")
    return table


def build(args):
    lock = json.loads(args.menu_lock.read_bytes())
    menus = runs(lock["seed_hex"])
    if menus != lock["runs"] or digest_file(Path(__file__)) != lock["mapping_sha256"]:
        raise ValueError("Menu lock differs from its seed or generator")
    for name, expected in EXECUTABLES.items():
        if digest_file(args.bin / name) != expected:
            raise ValueError(f"Quantization runtime mismatch: {name}")
    sources = json.loads((HERE.parent / "publisher-transfer/preflight.json").read_bytes())["files"]
    weights = args.work / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    receipt = {"menu_lock_sha256": digest_file(args.menu_lock), "software_sha256": EXECUTABLES, "families": {}}
    for family, menu in menus.items():
        src = args.references / f"{family}-teacher.gguf"
        source_hash = digest_file(src)
        if source_hash != sources[family + "-teacher"]["sha256"]:
            raise ValueError("Wrong reference file: " + family)
        reference = inspect(src, tensor_table=True)
        tables, chosen, files = {}, {}, {}
        for label, layers in menu.items():
            names = names_for(layers)
            if any(len(reference[n]["shape"]) != 2 for n in names):
                raise ValueError("Promoted tensor is not a projection matrix")
            chosen[label] = set(names)
            path = weights / f"{family}-{label}.gguf"
            if not path.exists():
                staging = path.with_suffix(".partial.gguf")
                if staging.exists():
                    raise ValueError(f"Unfinished earlier quantization: {staging}")
                options = ["--token-embedding-type", "q4_0", "--output-tensor-type", "q4_0"]
                for name in names:
                    options.extend(["--tensor-type", name + "=q8_0"])
                cmd = [args.bin / "llama-quantize.exe", *options, src, staging, "Q4_0", "4"]
                with (args.work / f"{family}-{label}.log").open("wb") as log:
                    subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
                tables[label] = verify_candidate(staging, reference, chosen[label])
                staging.rename(path)
            else:
                tables[label] = verify_candidate(path, reference, chosen[label])
            table = tables[label]
            files[label] = {"name": path.name, "bytes": path.stat().st_size, "sha256": digest_file(path),
                            "promoted_blocks": layers, "promoted_matrices": len(names),
                            "promoted_elements": sum(table[n]["bytes"] // 34 * 32 for n in names),
                            "tensor_types": dict(sorted(Counter(t["type"] for t in table.values()).items())),
                            "tensor_payload_bytes": sum(t["bytes"] for t in table.values())}
        for key in ("bytes", "tensor_payload_bytes", "promoted_elements"):
            if len({row[key] for row in files.values()}) != 1:
                raise ValueError(f"Unequal {key} in {family}")
        checks = {}
        for first, second in itertools.combinations(menu, 2):
            diff = {n for n in reference if tables[first][n]["sha256"] != tables[second][n]["sha256"]}
            if diff != chosen[first] | chosen[second] or len(diff) != 56:
                raise ValueError(f"Unexpected changed tensors: {family} {first} {second}")
            checks[f"{first}-{second}"] = len(diff)
        receipt["families"][family] = {"reference_sha256": source_hash, "files": files,
                                       "pairwise_changed_named_payloads": checks}
        publish(args.work / (family + "-candidate-sources.json"), {
            label: {"path": "weights/" + row["name"], "sha256": row["sha256"]}
            for label, row in files.items()
        })
        print(f"{family}: three GGUFs validated, {files['early']['bytes']} bytes each", flush=True)
    publish(args.receipt, receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    sample = cmd.add_parser("draw")
    sample.add_argument("--packet-lock", type=Path, required=True)
    sample.add_argument("--packet-sha256", required=True)
    sample.add_argument("--packet-commit", required=True)
    sample.add_argument("--menu-lock", type=Path, default=HERE / "menu-lock.json")
    make = cmd.add_parser("build")
    make.add_argument("--bin", type=Path, default=BASE / "native-cache/bin")
    make.add_argument("--references", type=Path, default=BASE / "publisher-transfer/weights")
    make.add_argument("--work", type=Path, default=BASE / "selfrun-common-input")
    make.add_argument("--menu-lock", type=Path, default=HERE / "menu-lock.json")
    make.add_argument("--receipt", type=Path, default=HERE / "menus.json")
    options = parser.parse_args()
    if options.command == "draw":
        draw(options)
    else:
        build(options)
