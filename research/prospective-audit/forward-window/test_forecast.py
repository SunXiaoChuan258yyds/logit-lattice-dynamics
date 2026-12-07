"""Synthetic boundary tests and opt-in real replay of published historical materials."""
from itertools import combinations
import json
import math
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

import forecast as f


class Boundaries(unittest.TestCase):
    def test_metadata_uses_instant_then_public_event_id(self):
        items = {"z": dict(published_utc="2024-01-01T00:00:00Z", file_bytes=12, producer="p"),
                 "a": dict(published_utc="2023-12-31T19:00:00-05:00", file_bytes=12, producer="p")}
        self.assertEqual(f.metadata(["z", "a"], items, {"p", "q"}),
                         dict(earliest="a", smallest="a", largest="a", **{"fixed/p": "a", "fixed/q": None}))

    def test_prefix_stopping_abstention_and_hard_cap(self):
        scores = dict.fromkeys(("qeval128", "matched_qeval", "midpoint", "full_point"), {"x": 1., "y": 2.})
        r = f.classify_tier(["x", "y"], scores, 10, 79, 100, 70, 80, {"pick": None}, (8, 70), 8, 7)
        self.assertEqual(r["bytes"], dict(qeval128=10, matched_qeval=79, midpoint=70, full_point=0,
                                           certified=80, fallback=80))
        self.assertEqual((r["actions"]["full_point"], r["actions"]["certified"], r["actions"]["fallback"]),
                         (None, None, "x"))
        r = f.classify_tier(["x", "y"], scores, 10, 109, 100, 100, 110, {"pick": "y"}, (4, 25), 16, 10)
        self.assertEqual((r["bytes"]["certified"], r["bytes"]["full_point"]), (35, 100))
        self.assertEqual((r["actions"]["certified"], r["actions"]["fallback"]), ("y", "y"))

    def test_no_substitute_when_one_capture_fails(self):
        m = {"a": ["u", "v", "w"], "b": ["u", "w"]}
        items = {n: dict(file_bytes=80, producer=n, published_utc="2020-01-01T00:00:00Z") for n in "uvw"}
        plan = {"tiers": {str(w): {"cap_bytes": 10} for w in f.WIDTHS}}
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            for name in ("meta.json", "manifest.json", "prefix.bin"):
                (tmp/name).write_bytes(b"")
            with patch.object(f, "read_inputs", return_value=(plan, tmp, {"v": 3}, [])), \
                 patch.object(f, "load_capture", side_effect=lambda n, *a: (None, {"status": "failed"}) if n=="u"
                              else ([np.zeros(3)], {"status": "ok"})), patch.object(f, "qeval", side_effect=AssertionError):
                out = f.forecast(dict(family="gpt2", candidates=items, menus=m), tmp)
            self.assertEqual(out["packet_score_pass_bytes"], 0)
            for r in out["menus"].values():
                self.assertEqual(r["status"], "failed")
                self.assertEqual(r["failures"], ["u"])
                for tier in r["tiers"].values():
                    self.assertTrue(all(x is None for x in tier["actions"].values()))
                    self.assertEqual(set(tier["actions"]), set(f.ACTIONS))
                    self.assertTrue(all(x == 0 for x in tier["bytes"].values()))

    def test_strict_packet_bytes_and_standalone_creation(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"receipt.json"
            f.fresh_json(path, {"a": 1})
            with self.assertRaises(FileExistsError):
                f.fresh_json(path, {"a": 2})
            with self.assertRaises(ValueError):
                f.checked_json(path, "0"*64)
            self.assertEqual(json.loads(path.read_bytes()), {"a": 1})
            with self.assertRaises(ValueError):
                f.score_qeval(path, 3, "0"*64, 0, {}, 1, (None, None))

    def test_unusable_packet_spec_leaves_only_failure_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            spec, out = root/"spec.json", root/"forecast.json"
            spec.write_text('{"family":"synthetic-not-registered"}', encoding="utf-8")
            with self.assertRaises(KeyError):
                f.main(["--input", str(spec), "--out", str(out)])
            self.assertFalse(out.exists())
            first, = root.glob("forecast.json.failure-*.json")
            record = json.loads(first.read_bytes())
            self.assertEqual((record["kind"], record["input_sha256"], record["error_type"]),
                             ("failed_forecast_attempt", f.digest(spec), "KeyError"))

    def test_three_way_requires_every_contrast(self):
        s = f.selection(["a", "b", "c"], {("a", "b"): (-.01, -.001), ("a", "c"): (-.01, .01),
                                          ("b", "c"): (-.01, .01)}, "a")
        self.assertIsNone(s["pick"])

    def test_modern_capture_success_failure_and_positions(self):
        import enrollment
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            name = "synthetic/event"
            h = dict(schema="forward-native-capture-v1", family="gpt2", event_key=name, file_sha256="a"*64,
                     file_bytes=300, signature="b"*64, roster_commit="c"*40, roster_sha256="d"*64, threads=4,
                     registered_rows_sha256=f.registered("baseline.json")["teacher_rows_sha256"])
            (root/"started.json").write_bytes(f.encode(h))
            pre = dict(signature=h["signature"], status="compatible", file_sha256=h["file_sha256"])
            (root/"preflight.json").write_bytes(f.encode(pre))
            case = enrollment.expected_cases("gpt2")[0]
            arr = root/"onnx.npy"
            np.save(arr, np.zeros((8, 3), dtype="<f4"))
            doc = dict(case, n_positions=8, sha256=f.digest(arr), bytes=arr.stat().st_size, seconds=0.1)
            (root/"onnx.receipt.json").write_bytes(f.encode(doc))
            cap = dict(h, status="complete", started_sha256=f.digest(root/"started.json"),
                       preflight_sha256=f.digest(root/"preflight.json"), runtime_sha256=enrollment.DLL_LLAMA_SHA,
                       runtime_files_sha256={"ggml-base.dll":enrollment.DLL_BASE_SHA}, documents=[doc])
            path = root/"capture.json"
            item = dict(file_sha256=h["file_sha256"], file_bytes=300, capture_path="capture.json")
            def load():
                path.write_bytes(f.encode(cap))
                item["capture_sha256"] = f.digest(path)
                return f.load_capture(name, item, root, "gpt2", [("onnx", 8, list(range(8)))], 3)
            rows, receipt = load()
            self.assertEqual((len(rows), receipt["status"]), (8, "ok"))
            del rows
            doc["positions0"] = list(reversed(range(8)))
            with self.assertRaises(ValueError):
                load()
            cap.update(status="failed", error="interrupted independently recorded attempt")
            rows, receipt = load()
            self.assertIsNone(rows)
            self.assertEqual(receipt["reason"], cap["error"])


@unittest.skipUnless(os.environ.get("FORWARD_HISTORICAL_REPLAY"), "Set FORWARD_HISTORICAL_REPLAY to the chronological-release raw root")
class HistoricalReplay(unittest.TestCase):
    def test_published_gpt2_triple_and_pairs(self):
        start = time.perf_counter()
        work = Path(os.environ["FORWARD_HISTORICAL_REPLAY"]).resolve()
        names = ["al", "bat", "mr"]
        table = json.loads((f.AUDIT/"chronological-release/predictions.json").read_bytes())
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            matched = tmp/"standalone"
            # Setting this variable reuses previously verified, independently stored packets.
            if os.environ.get("FORWARD_MATCHED_REUSE"):
                matched = Path(os.environ["FORWARD_MATCHED_REUSE"])
            first = f.prepare_matched("gpt2", work/"escrow/gpt2.npy", matched)
            second = f.prepare_matched("gpt2", work/"escrow/gpt2.npy", matched)
            self.assertEqual(first, second)
            self.assertEqual(first["standalone_archive_bytes"], sum((matched/r["file"]).stat().st_size for r in first["packets"].values()))
            items = {}
            sources = json.loads((f.AUDIT/"chronological-release/sources.json").read_bytes())["candidates"]["gpt2"]
            for name in names:
                ref = table["capture"]["gpt2-"+name]
                origin = sources[name]
                self.assertEqual(ref["public_sha256"], origin["sha256"])
                items[name] = dict(file_sha256=ref["public_sha256"], capture_sha256=ref["capture_sha256"],
                                   capture_path=str(work/"capture"/("gpt2-"+name)/"complete.json"),
                                   file_bytes=ref["file_bytes"], producer=origin["repo"].split("/")[0],
                                   published_utc=origin["utc"])
            menus = {"example-triple": names}
            menus.update({"+".join(pair): list(pair) for pair in combinations(names, 2)})
            spec = dict(family="gpt2", packet_dir=str(work/"packets/gpt2/all"), candidates=items, menus=menus,
                        matched_packets={b: str(matched/r["file"]) for b, r in first["packets"].items()})
            # Deny every read below the dense teacher directory throughout the scoring CLI.
            from unittest.mock import patch
            normal_open = Path.open
            def no_escrow(path, *args, **kwargs):
                if (work/"escrow").resolve() in path.resolve().parents:
                    raise AssertionError("Packet-only mode opened the teacher")
                return normal_open(path, *args, **kwargs)
            input_path = tmp/"packet-input.json"
            input_path.write_bytes(f.encode(spec))
            output_path = tmp/"packet-forecast.json"
            with patch.object(Path, "open", no_escrow):
                f.main(["--input", str(input_path), "--out", str(output_path)])
            out = json.loads(output_path.read_bytes())
            historic = table["scopes"]["gpt2/all"]
            self.assertEqual(out["input_sha256"], f.digest(input_path))
            self.assertEqual(set(out["menus"]), set(menus))
            self.assertEqual(out["qeval128"]["scores"], {n: historic["qeval"]["means"][n] for n in names})
            checked = 0
            for menu, ns in menus.items():
                r = out["menus"][menu]
                self.assertEqual(r["status"], "ok")
                for tier in r["tiers"].values():
                    self.assertTrue(all(b <= tier["cap_bytes"] for b in tier["bytes"].values()))
                    self.assertEqual(set(tier["actions"]), set(f.ACTIONS))
                if len(ns) == 2:
                    historical = historic["menus"]["pair-"+"+".join(sorted(ns))]
                    end = r["tiers"]["16"]
                    self.assertEqual(end["actions"]["certified"], historical["progressive"]["pick"])
                    self.assertEqual(end["bytes"]["certified"], historical["total_progressive_bytes"])
                    self.assertEqual(end["actions"]["full_point"], historical["native_point"])
                    checked += 1
            self.assertEqual(checked, 3)
            for trace in out["pair_traces"]:
                a, b = trace["names"]
                prior = historic["pairs"][a+"/"+b]["curve"]
                self.assertEqual({k: x["interval"] for k, x in trace["stages"].items()},
                                 {k: x["interval"] for k, x in prior.items()})
            # Compare every matched score to the earlier independent multi-document reader.
            from released_readers import read_packet
            packet_dir = work/"packets/gpt2/all"
            meta = json.loads((packet_dir/"meta.json").read_bytes())
            population = dict(meta, family="gpt2", names=names)
            logs = {}
            for name in names:
                array = work/"capture"/("gpt2-"+name)/"onnx.npy"
                os.link(array, tmp/(name+".npy"))
                logs[name] = f.normalized(np.load(array, allow_pickle=False))
            manifest = json.loads((packet_dir/"manifest.json").read_bytes())
            for bits, heads, codes, size in f.prefix(packet_dir/"prefix.bin", manifest):
                key = str(bits)
                stage = out["stages"][key]
                self.assertEqual(stage["prefix_bytes"], size)
                self.assertEqual(stage["midpoint_scores"], f.midpoint(heads, codes, bits, logs))
                prior = read_packet(tmp, population, "qeval", stage["matched_k"],
                                    matched/first["packets"][key]["file"], f.QEV)
                docs = prior["per_doc_scores"]["gpt2"]
                expected = {n: math.fsum(row[n] for row in docs.values())/len(docs) for n in names}
                self.assertEqual(stage["matched_scores"], expected)
            if "FORWARD_HISTORICAL_RECEIPT" in os.environ:
                receipt = Path(os.environ["FORWARD_HISTORICAL_RECEIPT"])
                receipt.parent.mkdir(parents=True, exist_ok=True)
                triple = out["menus"]["example-triple"]
                checked_files = {name: {"file_sha256": items[name]["file_sha256"],
                                        "file_bytes": items[name]["file_bytes"],
                                        "capture_sha256": items[name]["capture_sha256"],
                                        "origin": sources[name]["repo"], "revision": sources[name]["first_commit"],
                                        "public_file": sources[name]["path"],
                                        "row_array_sha256": f.digest(work/"capture"/("gpt2-"+name)/"onnx.npy")}
                                 for name in names}
                curves = {b: {"matched_k": x["matched_k"], "cap_bytes": x["cap_bytes"], "actions": x["actions"],
                              "bytes": x["bytes"], "action_status": x["action_status"],
                              "certificate_final_stage": x["certificate_stage"]}
                          for b, x in triple["tiers"].items()}
                f.fresh_json(receipt, dict(
                    kind="published-historical-gpt2-reader-rehearsal", prospective_events=0,
                    family="gpt2", documents=1, positions=8, valid_vocabulary=50257, names=names,
                    captures=checked_files, budgets_sha256=f.PINS["budgets.json"], baseline_sha256=f.PINS["baseline.json"],
                    historical_predictions_sha256=f.digest(f.AUDIT/"chronological-release/predictions.json"),
                    manifest_sha256=f.digest(packet_dir/"manifest.json"), teacher_sha256=first["teacher_sha256"],
                    writer_source_sha256=first["writer_source_sha256"],
                    matched_packets={k: {field: value for field, value in v.items() if field != "production_seconds"}
                                     for k, v in first["packets"].items()},
                    reader_sha256=f.digest(f.HERE/"forecast.py"), test_sha256=f.digest(Path(__file__)),
                    fixed_width_files_total_bytes=first["standalone_archive_bytes"], tiers=curves,
                    metadata=triple["metadata"], operational_triple=triple["operational"],
                    equal_to_released_implementations=dict(
                        chronological_default_scores=3, chronological_pair_intervals=15,
                        chronological_pair_final_choices=3, chronological_pair_stop_bills=3,
                        chronological_pair_native_point_choices=3, upstream_matched_width_scores=15,
                        frozen_midpoint_scores=15, independently_stopped_vs_diagnostic_menu_caps=20),
                    timings_seconds=dict(forecast_wall=out["wall_seconds"], forecast_process_cpu=out["cpu_seconds"],
                                         complete_historical_regression_wall=time.perf_counter()-start),
                    shared_reads_bytes=dict(score_passes=out["packet_score_pass_bytes"],
                                            stopped_menus=out["operational_pass_bytes"],
                                            diagnostic=out["diagnostic_pass_bytes"],
                                            whole_prefix_authentication=out["prefix_authentication_bytes"]),
                    reproduce_powershell_from_worktree=[
                        "$env:FORWARD_HISTORICAL_REPLAY = (Resolve-Path ../chronological-release).Path",
                        "$env:FORWARD_MATCHED_REUSE = (Resolve-Path ../forward-window-matched/gpt2).Path",
                        "$env:FORWARD_HISTORICAL_RECEIPT = 'gpt2-reader-replay.json'",
                        "../qeval-env/Scripts/python.exe -B -m unittest discover -s research/prospective-audit/forward-window -p test_forecast.py -v"],
                    replay_note="Use a fresh receipt path. File identities, actions, scores, certified intervals and charges reproduce; elapsed time depends on local runtime and cache state."))


if __name__ == "__main__":
    unittest.main()
