"""Decision and chronology regressions independent of public arrivals."""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import procurement
import publication
import watch
from settle import WIDTHS, classify, gates, score_menu


def fixture(family, index, *, wrong=True, abstain=False, strong=True):
    suffix = family + str(index)
    best, bad, other = (s + suffix for s in ("a", "b", "c"))
    names = [best, bad, other]
    cert = None if abstain else best
    guess = bad if wrong else best
    methods = {"certified": cert, "fallback": cert or guess, "qeval128": guess,
               "matched_qeval": guess if strong else best, "full_point": guess, "midpoint": guess}
    tiers = {w: {"actions": methods.copy(), "bytes": {k: 20 for k in methods}, "cap_bytes": 25,
                 "action_status": {k: "selected" for k in methods}} for w in WIDTHS}
    labels = {n: {"mean_nll": v, "mean_kl": v/10, "hits": h, "n_labels": 7}
              for n, v, h in ((best, 2, 4), (bad, 3, 3), (other, 2.5, 2))}
    truth = {"regret_intervals": {best: [0., 0.], bad: [.0002, .0003], other: [0., .00005]}}
    return score_menu({"status": "ok", "names": names, "tiers": tiers,
                       "metadata": {"earliest": guess, "smallest": guess}}, truth, labels), labels


class Settlement(unittest.TestCase):
    def setUp(self):
        self.keys = [(f, f"primary-{i}") for f in ("qwen", "gpt2") for i in (1, 2)]
        self.rows = {f: {} for f in ("qwen", "gpt2")}
        self.labels = {f: {} for f in self.rows}
        for f, m in self.keys:
            self.change(f, m)

    def change(self, f, m, **kw):
        row, labels = fixture(f, m[-1], **kw)
        self.rows[f][m] = row
        self.labels[f].update(labels)

    def test_material_boundary_and_identical_triples(self):
        below = math.nextafter(.0001, -math.inf)
        self.assertEqual(classify([0., below]), "within_tolerance")
        self.assertEqual(classify([below, .00011]), "unresolved_at_threshold")
        self.assertTrue(gates(self.rows, self.keys, self.labels)["repeated_correction_vs_all"])
        self.change("gpt2", "primary-1", strong=False)
        self.change("gpt2", "primary-2", wrong=False)
        s = gates(self.rows, self.keys, self.labels)
        self.assertTrue(s["repeated_correction_vs_qeval128"])
        self.assertFalse(s["repeated_correction_vs_all"])
        self.assertEqual(s["denominator"], 4)

    def test_abstentions_and_failed_menu_never_become_errors_corrected(self):
        self.change("qwen", "primary-2", abstain=True)
        k = self.keys[-1]
        self.rows[k[0]][k[1]]["status"] = "capture_failed"
        s = gates(self.rows, self.keys, self.labels)
        self.assertEqual(s["certified_releases"], 2)
        self.assertFalse(s["repeated_correction_vs_qeval128"])
        self.assertEqual(s["downstream"]["certified"]["matched_choices"], 2)
        self.assertEqual(s["downstream"]["fallback"]["matched_choices"], 3)
        self.assertEqual(s["paired_teacher_bytes"]["16"]["certified_vs_qeval128"]["matched_choices"], 2)

    def test_metadata_tie_must_not_cherry_pick_competitor(self):
        for family, name in self.keys:
            r = self.rows[family][name]
            r["metadata_outcomes"]["smallest"] = ("within_tolerance" if name.endswith("1") else "material_error")
            r["metadata_outcomes"]["earliest"] = ("within_tolerance" if name.endswith("2") else "material_error")
        s = gates(self.rows, self.keys, self.labels)
        self.assertEqual(set(s["best_metadata_for_kl"]), {"smallest", "earliest"})
        self.assertFalse(s["repeated_correction_vs_all"])

    def test_membership(self):
        s = procurement.incidence(list("abcdef"), "old")
        self.assertEqual(len(s), 14)
        self.assertEqual(s["primary-2"], list("def"))
        self.assertEqual(s["incumbent-6"], ["f", "old"])
        with self.assertRaises(ValueError):
            procurement.incidence(list("aabcde"), "old")

    def test_enclosures_have_signed_orientation_and_keep_exceptions(self):
        observed = {"menu": {"pair_intervals": [{"left": "a", "right": "b", "interval": [1., 2.]}]}}
        trace = {"names": ["b", "a"], "stages": {w: {"interval": [-3., 0.]} for w in WIDTHS}}
        self.assertEqual(procurement.check_intervals([trace], observed), {"comparisons": 5, "exceptions": []})
        trace["stages"]["4"]["interval"] = [1., 2.]
        trace["stages"]["6"]["interval"] = [-1.5, 0.]
        self.assertEqual([e["status"] for e in procurement.check_intervals([trace], observed)["exceptions"]],
                         ["disjoint", "partial_overlap"])
        with self.assertRaises(ValueError):
            procurement.check_intervals([], observed)

    def test_real_budget_cannot_be_overridden_by_failed_forecast(self):
        plan = watch.read(watch.HERE/"budgets.json")["families"]["gpt2"]
        methods = ("certified", "fallback", "qeval128", "matched_qeval", "midpoint", "full_point")
        tiers = {w: {"cap_bytes": plan["tiers"][w]["cap_bytes"], "actions": dict.fromkeys(methods),
                  "bytes": dict.fromkeys(methods, 0), "action_status": dict.fromkeys(methods, "capture_failed")}
                 for w in WIDTHS}
        p = {"status": "failed", "names": ["a", "b"], "failures": ["b"], "tiers": tiers}
        procurement.check_locked_menu(plan, p, {"b"})
        tiers["4"]["cap_bytes"] = 10**9
        with self.assertRaises(ValueError):
            procurement.check_locked_menu(plan, p, {"b"})

    def test_published_old_menu_charges_and_signed_intervals(self):
        # Replay a fully opened historical menu without reading teacher, weight or candidate arrays.
        rec = watch.read(watch.HERE / "rehearsal/gpt2-reader.json")
        plan = watch.read(watch.HERE / "budgets.json")["families"]["gpt2"]
        src = watch.read(watch.OLD / "predictions.json")["scopes"]["gpt2/all"]["pairs"]
        obs = watch.read(watch.OLD / "results.json")["scopes"]["gpt2/all"]["truth"]["intervals"]
        names = rec["names"]
        operational = rec["operational_triple"]
        stages = {}
        for w, row in rec["tiers"].items():
            final = row["certificate_final_stage"]
            stages[w] = dict(row, certificate_stage=final, direct_required_bytes=plan["full_code_bytes"],
                             matched_unused_bytes=row["cap_bytes"]-row["bytes"]["matched_qeval"],
                             decision=operational["stages"][str(final)]["decision"])
        menu = dict(status="ok", failures=[], names=names, operational=operational, tiers=stages)
        procurement.check_locked_menu(plan, menu, set())
        pairs = [(a,b) for i,a in enumerate(names) for b in names[i+1:]]
        traces = [{"names": [a,b], "stages": src[a+"/"+b]["curve"]} for a,b in pairs]
        dense = {"triple": {"pair_intervals": [{"left": a, "right": b, "interval": obs[a+"+"+b]}
                                               for a,b in pairs]}}
        self.assertEqual(procurement.check_intervals(traces, dense), {"comparisons": 15, "exceptions": []})
        stages["16"]["bytes"]["certified"] += 1
        with self.assertRaises(ValueError):
            procurement.check_locked_menu(plan, menu, set())

    def test_dirty_execution_rejected_before_reopening_roster(self):
        locked = {"kind": "forward-window-locked-predictions", "activation": procurement.ACTIVATION}
        args = Mock(prediction_commit="a"*40, prediction_file="records/predictions.json", proxy=None)
        with patch.object(procurement, "published_json", return_value=(locked, {})), \
                patch.object(procurement, "source_revision", side_effect=ValueError("dirty")), \
                patch.object(procurement, "get_roster") as reopen:
            with self.assertRaisesRegex(ValueError, "dirty"):
                procurement.reveal(args)
            reopen.assert_not_called()


class Publication(unittest.TestCase):
    def test_remote_blob_checked_and_never_clobbers(self):
        import base64
        body = b'{"x":1}\n'
        sha = watch.gitblob(body)
        path = watch.STUDY+"/records/test.json"
        data = {"type": "file", "path": path, "encoding": "base64", "sha": sha,
                "size": len(body), "content": base64.b64encode(body).decode()}
        reply = Mock(headers={"Date": "Tue, 08 Dec 2026 08:00:00 GMT"})
        reply.json.return_value = data
        with patch.object(watch, "get", return_value=reply):
            result, receipt = publication.published_json("a"*40, "records/test.json")
            self.assertEqual(result, {"x": 1})
            self.assertEqual(receipt["sha256"], hashlib.sha256(body).hexdigest())
            data["sha"] = "b"*40
            with self.assertRaises(ValueError):
                publication.published_json("a"*40, "records/test.json")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"atomic.json"
            publication.write_new(p, {"original": True})
            with self.assertRaises(FileExistsError):
                publication.write_new(p, {"original": False})
            self.assertEqual(json.loads(p.read_bytes()), {"original": True})
            self.assertEqual(list(p.parent.iterdir()), [p])

    def test_new_reveal_requires_archived_polls_before_opening_captures(self):
        import enrollment
        rev = "a" * 40
        receipt = {"commit": "b" * 40, "path": watch.STUDY + "/records/roster.json",
                   "blob_sha": "c" * 40, "sha256": "d" * 64}
        locked = {"kind": "forward-window-locked-predictions", "activation": procurement.ACTIVATION,
                  "source_commit": rev, "roster": receipt}
        earlier = {"scan": 1}
        later = {"scan": 2}
        roster = {"evidence": {"polls": [earlier]}}
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "observation-000.json").write_text(json.dumps(earlier), encoding="utf8")
            (d / "observation-001.json").write_text(json.dumps(later), encoding="utf8")
            check = d / "check.json"
            check.write_text(json.dumps({"evidence": {"polls": [earlier, later]}}), encoding="utf8")
            args = Mock(prediction_commit=rev, prediction_file="records/predictions.json",
                        proxy=None, reconciliation=None)
            with patch.object(enrollment, "HERE", d), \
                    patch.object(procurement, "published_json", return_value=(locked, {})), \
                    patch.object(procurement, "source_revision", return_value=rev), \
                    patch.object(procurement, "require_ancestor"), patch.object(procurement, "subprocess"), \
                    patch.object(procurement, "get_roster", return_value=(roster, receipt)), \
                    patch.object(procurement, "prepare_family", side_effect=RuntimeError("capture stage reached")) as read_capture, \
                    patch.object(enrollment, "validate_reconciliation", side_effect=lambda check, *_: check) as replay:
                with self.assertRaisesRegex(ValueError, "archiv"):
                    procurement.reveal(args)
                read_capture.assert_not_called()
                args.reconciliation = check
                with self.assertRaisesRegex(RuntimeError, "capture stage reached"):
                    procurement.reveal(args)
                replay.assert_called_once()
                read_capture.assert_called_once()

    def test_unpublished_or_unrelated_forecast_never_opens_dense(self):
        args = Mock(prediction_commit="a"*40, prediction_file="records/predictions.json", proxy=None)
        with patch.object(procurement, "published_json", side_effect=ValueError("no such public forecast")), \
                patch.object(procurement, "prepare_family") as touch:
            with self.assertRaises(ValueError):
                procurement.reveal(args)
            touch.assert_not_called()
        with patch.object(procurement, "published_json", return_value=({"kind": "historical rehearsal"}, {})), \
                patch.object(procurement, "prepare_family") as touch:
            with self.assertRaises(ValueError):
                procurement.reveal(args)
            touch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
