"""One trusted, candidate-aware writer scores the original Qwen panel without a teacher cache."""
import argparse
import ast
from contextlib import ExitStack
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import platform
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2] / "experiments")]
from wire import NAMES, encode, all_winners
from market_score import certified_softmax
from verified_storage import pair_sum


class Input:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.count = 0
        prefix = self.read(10)
        assert prefix[:8] == b"\x93NUMPY\x01\x00"
        desc = ast.literal_eval(self.read(struct.unpack("<H", prefix[8:])[0]).decode("ascii").strip())
        assert desc == {"descr": "<f4", "fortran_order": False, "shape": (96, 248320)}

    def read(self, size):
        data = self.stream.read(size)
        assert len(data) == size
        self.digest.update(data)
        self.count += size
        return data

    def row(self):
        return np.frombuffer(self.read(248320*4), dtype="<f4")


def score(capture):
    wall, cpu = time.perf_counter(), time.process_time()
    totals = {name: [Fraction(), Fraction()] for name in NAMES}
    with ExitStack() as stack:
        readers = {k: Input(stack.enter_context((capture / (k + ".npy")).open("rb")))
                   for k in ("teacher", *NAMES)}
        for _ in range(96):
            p, err, _ = certified_softmax(readers["teacher"].row())
            for name in NAMES:
                a = readers[name].row().astype(np.float64)
                norm = float(np.abs(a).max())
                assert norm < 512
                _, _, (lo, hi) = certified_softmax(a)
                mean = float(pair_sum(p * a))
                guard = 2*err*norm + 2**-35
                totals[name][0] += Fraction(math.nextafter(lo - mean - guard, -math.inf))
                totals[name][1] += Fraction(math.nextafter(hi - mean + guard, math.inf))
        assert all(r.stream.read(1) == b"" for r in readers.values())
        inputs = {k: {"bytes": r.count, "sha256": r.digest.hexdigest()} for k, r in readers.items()}
    order = sorted(NAMES, key=lambda k: totals[k][0])
    adjacent = [(totals[b][0] - totals[a][1]) / 96 for a, b in zip(order, order[1:])]
    assert min(adjacent) > 0
    payload = encode(order)
    return order, payload, {"inputs": inputs, "candidate_file_bytes": sum(inputs[k]["bytes"] for k in NAMES),
        "teacher_file_bytes": inputs["teacher"]["bytes"], "native_teacher_bytes": 0,
        "candidate_softmax_rows": 480, "teacher_softmax_rows": 96, "candidate_weighted_sums": 480,
        "mean_adjacent_gaps_lower": [math.nextafter(float(q), -math.inf) for q in adjacent],
        "wall_seconds": time.perf_counter()-wall, "cpu_seconds": time.process_time()-cpu}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", required=True, type=Path)
    ap.add_argument("--receipt", required=True, type=Path)
    args = ap.parse_args()
    order, payload, receipt = score(args.capture)
    with tempfile.TemporaryDirectory() as clean:
        result = subprocess.run([sys.executable, "-I", "-B", str(HERE / "wire.py")], input=payload,
                                stdout=subprocess.PIPE, check=True, cwd=clean)
    decoded = json.loads(result.stdout)
    assert decoded["order"] == order and decoded["answers"] == all_winners(order) and len(decoded["answers"]) == 31
    physical = json.loads((HERE.parent / "library-information/physical-independent-summary.json").read_bytes())["inputs"]
    historical = json.loads((HERE.parent / "qwen-stress/results/run-costs.json").read_bytes())["capture"]
    for name, row in receipt["inputs"].items():
        expected = physical["teacher_npy"] if name == "teacher" else physical["candidate_npy"][name]
        assert row["sha256"] == historical[name]["array_sha256"] == expected
    receipt.update(order=order, packet_hex=payload.hex(), payload_bytes=len(payload), useful_bits=7,
                   menus_verified=len(decoded["answers"]), decoder_candidate_bytes=0, decoder_teacher_bytes=0,
                   historical_capture_seconds={k: historical[k]["seconds"] for k in receipt["inputs"]},
                   historical_input_tokens_per_model=3072, historical_queried_positions_per_model=96,
                   platform=platform.platform(), numpy=np.__version__, python=platform.python_version())
    assert all(historical[k]["queried_positions"] == 96 and historical[k]["input_tokens"] == 3072 for k in receipt["inputs"])
    args.receipt.write_bytes((json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    print(order, payload.hex(), receipt["candidate_file_bytes"], receipt["wall_seconds"])
