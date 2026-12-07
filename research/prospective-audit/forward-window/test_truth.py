"""Synthetic numerical checks and an optional replay of one already-open GPT-2 triple."""
from decimal import Decimal, localcontext
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import truth


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put_capture(base, name, arrays, documents, seconds=0.0):
    folder = base / ("file-" + str(len(list(base.glob("file-*")))))
    folder.mkdir()
    sha = hashlib.sha256(name.encode()).hexdigest()
    specs = []
    for (case, ids, positions), array in zip(documents, arrays):
        dest = folder / (case + ".npy")
        if isinstance(array, Path):
            try:
                os.link(array, dest)
            except OSError:
                shutil.copyfile(array, dest)
        else:
            np.save(dest, np.asarray(array, dtype="<f4"), allow_pickle=False)
        token_hash = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        specs.append({"case": case, "sha256": digest(dest), "bytes": dest.stat().st_size,
                      "n_positions": len(positions), "n_tokens": len(ids), "positions0": positions,
                      "token_ids_sha256": token_hash})
    manifest = folder / "capture.json"
    manifest.write_text(json.dumps({"family": "gpt2", "event_key": name, "status": "complete",
                                    "file_sha256": sha, "threads": 4, "documents": specs,
                                    "native_seconds": seconds}), encoding="utf-8")
    return {"capture_path": str(manifest.relative_to(base)), "capture_sha256": digest(manifest),
            "file_sha256": sha}


class TruthTest(unittest.TestCase):
    def test_dense_intervals_and_rank_bytes(self):
        docs = [("first", [1, 0, 2], [0, 2]), ("second", [1, 2], [0])]
        teacher = np.array([[0., .25, -.5], [1., 2., 3.], [.25, -.125, 1.]], dtype="<f4")
        arrays = {"b": teacher.copy(), "c@/+": np.zeros_like(teacher), "a+b": -teacher}
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            teacher_path = base / "teacher.npy"
            np.save(teacher_path, teacher)
            budget = {"teacher_sha256": digest(teacher_path), "n": 3, "v": 3}
            def register_budget():
                raw = json.dumps({"families": {"gpt2": budget}}).encode()
                (base / "budgets.json").write_bytes(raw)
                obj = b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw
                blob = hashlib.sha1(obj).hexdigest()
                (base / "activation.json").write_text(json.dumps({"registered_blobs": {"budgets.json": blob}}))
            register_budget()
            entries = {k: put_capture(base, k, [a[:2], a[2:]], docs) for k, a in arrays.items()}
            entries["failed"] = {"status": "failed"}
            menus = {"triple": list(arrays), "missing": ["failed", "b"]}
            with patch.object(truth, "HERE", base), patch.object(truth, "_registered_documents", return_value=docs):
                obj = truth.family_truth("gpt2", "teacher.npy", entries, base, menus)
                self.assertEqual(obj["menus"]["missing"]["status"], "capture_failed")
                tr = obj["menus"]["triple"]
                self.assertTrue(tr["rank_only_sender"]["all_submenus_verified"])
                self.assertEqual(len(tr["rank_only_sender"]["decoded"]), 7)
                self.assertEqual(tr["rank_only_sender"]["wire_bytes"], 1)
                self.assertEqual(tr["rank_only_sender"]["rank_bits"], 3)
                self.assertEqual(obj["candidates"]["b"]["mean_kl"], 0.)
                self.assertEqual(obj["candidates"]["b"]["n_labels"], 2)
                self.assertEqual(obj["candidates"]["b"]["hits"], 1)
                data_bytes = sum(p.stat().st_size for p in base.glob("file-*/*.npy"))
                for bill in (tr["rank_only_sender"]["sender"], obj["dense_audit"]):
                    self.assertEqual(bill["candidate_array_bytes"], data_bytes)
                    self.assertEqual(bill["teacher_array_bytes"], teacher_path.stat().st_size)
                with localcontext() as ctx:
                    ctx.prec = 80
                    def log_probs(row):
                        x = [Decimal.from_float(float(a)) for a in row]
                        z = sum(a.exp() for a in x).ln()
                        return [a - z for a in x]
                    true = {k: Decimal(0) for k in arrays}
                    for i, row in enumerate(teacher):
                        lp = log_probs(row)
                        for k, a in arrays.items():
                            true[k] += sum(x.exp() * (x-y) for x,y in zip(lp, log_probs(a[i]))) / len(teacher)
                    for line in tr["pair_intervals"]:
                        value = true[line["left"]] - true[line["right"]]
                        lo, hi = map(Decimal.from_float, line["interval"])
                        self.assertLessEqual(lo, value)
                        self.assertLessEqual(value, hi)
                    for k, value in true.items():
                        lo, hi = map(Decimal.from_float, tr["regret_intervals"][k])
                        self.assertLessEqual(lo, value - min(true.values()))
                        self.assertLessEqual(value - min(true.values()), hi)
                manifest = base / entries["b"]["capture_path"]
                modified = json.loads(manifest.read_bytes())
                modified["documents"].reverse()
                manifest.write_text(json.dumps(modified), encoding="utf8")
                entries["b"]["capture_sha256"] = digest(manifest)
                with self.assertRaisesRegex(ValueError, "positions mismatch"):
                    truth.family_truth("gpt2", teacher_path, entries, base, menus)
                budget["teacher_sha256"] = "0" * 64
                register_budget()
                with self.assertRaisesRegex(ValueError, "hash"):
                    truth.family_truth("gpt2", teacher_path, entries, base, menus)

    def test_exact_tie_and_invalid_rank(self):
        names = ["zz", "z", "z+z"]
        gaps = {p: [0., 0.] for p in itertools.combinations(sorted(names), 2)}
        with patch.object(truth, "_dense_pass", return_value=({k: 0. for k in names}, {})):
            r = truth._sender("gpt2", None, {}, dict.fromkeys(names), None, [], names, gaps)
        self.assertTrue(r["all_submenus_verified"])
        self.assertEqual(r["order"], sorted(names))
        with self.assertRaisesRegex(ValueError, "permutation"):
            truth.decode_rank(names, bytes([6]))
        with self.assertRaisesRegex(ValueError, "permutation"):
            truth.decode_rank(names, b"")

    def test_historical_gpt2_only(self):
        archive = truth.ROOT.parent / "chronological-release"
        teacher_path = archive / "escrow/gpt2.npy"
        names = ["al", "bat", "mr"]
        paths = {k: archive / "capture" / ("gpt2-" + k) for k in names}
        if not teacher_path.is_file() or any(not (p / "onnx.npy").is_file() for p in paths.values()):
            self.skipTest("Optional previously opened GPT-2 arrays are absent")
        old = json.loads((truth.AUDIT / "chronological-release/results.json").read_bytes())["scopes"]["gpt2/all"]["truth"]
        docs = truth._registered_documents("gpt2", archive)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            entries = {}
            for k, p in paths.items():
                cap = json.loads((p / "complete.json").read_bytes())
                self.assertEqual(digest(p / "onnx.npy"), cap["documents"][0]["sha256"])
                entries[k] = put_capture(base, k, [p / "onnx.npy"], docs, cap["seconds"])
                manifest = base / entries[k]["capture_path"]
                r = json.loads(manifest.read_bytes())
                entries[k]["file_sha256"] = r["file_sha256"] = cap["documents"][0]["file_sha256"]
                manifest.write_text(json.dumps(r), encoding="utf8")
                entries[k]["capture_sha256"] = digest(manifest)
            event, file_sha, capture_sha = truth._incumbent("gpt2")
            del entries["al"]
            entries[event] = {"file_sha256": file_sha, "capture_sha256": capture_sha,
                              "capture_path": str(paths["al"] / "complete.json")}
            result = truth.family_truth("gpt2", teacher_path, entries, base, {"old-triple": list(entries)})
        triple = result["menus"]["old-triple"]
        alias = {event: "al", "bat": "bat", "mr": "mr"}
        for key, stats in result["candidates"].items():
            k = alias[key]
            self.assertAlmostEqual(stats["mean_kl"], old["means"][k], places=13)
            nll = [x for x in old["row_next_nll"][k] if x is not None]
            self.assertEqual(stats["n_labels"], 7)
            self.assertEqual(stats["hits"], sum(x for x in old["row_top1"][k] if x is not None))
            self.assertAlmostEqual(stats["mean_nll"], math.fsum(nll) / len(nll), places=13)
        for item in triple["pair_intervals"]:
            a, b = alias[item["left"]], alias[item["right"]]
            if a < b:
                expected = old["intervals"][a + "+" + b]
            else:
                lo, hi = old["intervals"][b + "+" + a]
                expected = [-hi, -lo]
            self.assertEqual(item["interval"], expected)
        self.assertEqual(triple["rank_only_sender"]["order"], [event, "mr", "bat"])
        self.assertTrue(triple["rank_only_sender"]["all_submenus_verified"])
        self.assertEqual(len(triple["rank_only_sender"]["decoded"]), 7)


if __name__ == "__main__":
    unittest.main()
