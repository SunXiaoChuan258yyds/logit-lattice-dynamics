"""Regression checks for uncertain metadata competitors, exact tolerances and acquisition bills."""
from fractions import Fraction
import math
import unittest

from settle import METHODS, WIDTHS, all_attempt_costs, classify, gates, metadata_competition, score_menu


KEYS = [(family, f"primary-{i}") for family in ("qwen", "gpt2") for i in (1, 2)]


def fixture():
    g = float(Fraction(1, 10000))
    results = {family: {} for family, _ in KEYS}
    labels = {family: {n: {"mean_kl": 0., "mean_nll": 1., "hits": 1, "n_labels": 1}
                       for n in ("good", "bad", "edge")} for family in results}
    bounds = {"good": [0., 0.], "bad": [.001, .001], "edge": [math.nextafter(g, 0.), g]}
    for i, (f, menu) in enumerate(KEYS):
        acts = dict.fromkeys(METHODS, "bad")
        acts.update(certified="good", fallback="good", qeval128="bad" if i in (0, 2) else "good")
        stage = {"actions": acts, "action_status": dict.fromkeys(acts, "released"),
                 "bytes": dict.fromkeys(acts, 1), "cap_bytes": 100, "certificate_stage": 4}
        pred = {"names": list(bounds), "status": "ok", "metadata": {
                    "earliest": "edge" if i == 1 else "good", "largest": "bad",
                    "fixed/once": "bad" if i == 0 else None},
                "tiers": {w: stage for w in WIDTHS},
                "operational": {"stages": {"4": {"cpu_seconds": .25, "wall_seconds": .5}}}}
        results[f][menu] = score_menu(pred, {"regret_intervals": bounds}, labels[f])
    return results, labels


class SettlementAuditTest(unittest.TestCase):
    def test_rational_tolerance_at_binary64_boundary(self):
        g = Fraction(1, 10000)
        above = float(g)
        below = math.nextafter(above, 0.)
        self.assertGreater(Fraction.from_float(above), g)
        self.assertLess(Fraction.from_float(below), g)
        self.assertEqual(classify([above, above]), "material_error")
        self.assertEqual(classify([below, above]), "unresolved_at_threshold")
        self.assertEqual(classify([below, below]), "within_tolerance")
        self.assertEqual(classify([g, g]), "within_tolerance")

    def test_covered_competitor_survives_unresolved_threshold(self):
        results, labels = fixture()
        stats = gates(results, KEYS, labels)
        self.assertEqual(stats["fully_covered_metadata_error_ranges"], {"earliest": [0, 1], "largest": [4, 4]})
        self.assertIsNone(stats["fully_covered_metadata_errors"]["earliest"])
        self.assertEqual(stats["possible_best_metadata_for_kl"], ["earliest"])
        self.assertEqual(stats["best_metadata_for_kl"], ["earliest"])
        self.assertTrue(stats["repeated_correction_vs_qeval128"])
        self.assertFalse(stats["repeated_correction_vs_all"])

    def test_all_attempts_include_abstentions_and_failed_slots(self):
        results, _ = fixture()
        rows = [results[f][m] for f, m in KEYS]
        for width in WIDTHS:
            st = rows[-1]["tiers"][width]
            st["actions"]["certified"] = None
            st["action_status"]["certified"] = "abstained"
            st["bytes"]["certified"] = 100
        bill = all_attempt_costs(rows)["16"]
        c = bill["methods"]["certified"]
        self.assertEqual((c["all_slots"], c["released_choices"], c["abstentions"]), (4, 3, 1))
        self.assertEqual(c["all_attempt_teacher_bytes"], 103)
        self.assertEqual(c["teacher_bytes_per_released_choice"], 103 / 3)
        self.assertEqual(bill["certificate_reader_time"]["wall_seconds"], 2.)
        rows[0] = {"status": "capture_failed", "tiers": {}}
        rows[1]["tiers"]["16"]["certificate_reader_time"] = None
        bill = all_attempt_costs(rows)["16"]
        self.assertEqual(bill["methods"]["certified"]["capture_failed"], 1)
        self.assertEqual(bill["methods"]["certified"]["teacher_bytes_per_released_choice"], 102 / 2)
        self.assertIsNone(bill["certificate_reader_time"]["wall_seconds"])
        c = all_attempt_costs([rows[-1]])["16"]["methods"]["certified"]
        self.assertEqual(c["all_attempt_teacher_bytes"], 100)
        self.assertIsNone(c["teacher_bytes_per_released_choice"])

    def test_failed_capture_keeps_uncertain_policy_in_competition(self):
        results, _ = fixture()
        rows = [results[f][m] for f, m in KEYS]
        rows[1] = {"status": "capture_failed", "metadata": {"earliest": "edge", "largest": "bad"}}
        for row in [rows[2], rows[3]]:
            row["metadata"]["largest"] = "good"
            row["metadata_outcomes"]["largest"] = "within_tolerance"
        bounds, possible, certain = metadata_competition(rows)
        self.assertEqual(bounds, {"earliest": [0, 1], "largest": [1, 2]})
        self.assertEqual(possible, ["earliest", "largest"])
        self.assertEqual(certain, ["earliest"])


if __name__ == "__main__":
    unittest.main()
