import unittest

import numpy as np

from utils.prepare_hourly_salary_study import convert, hours_bounds, linked_scenarios, merge_groups, text_for_model


class HourlySalaryStudyTests(unittest.TestCase):
    def test_hours_preserve_range_and_refuse_alternatives(self):
        self.assertEqual(hours_bounds("11–12 часов"), (11, 12))
        self.assertIsNone(hours_bounds("4–5, 6–7, 8, 11–12"))
        self.assertIsNone(hours_bounds("от 8"))

    def test_salary_period_is_required(self):
        proposals, status = convert("unspecified", "net", "exact", 400, 400, "8", "Обучение", False)
        self.assertEqual(proposals, [])
        self.assertEqual(status, "period_unknown")
        proposals, _ = convert("unspecified", "net", "exact", 400, 400, "8", "400 ₽ в час.", False)
        self.assertEqual(proposals[0]["target_value"], 400)

    def test_linked_cashier_scenarios_override_ambiguous_card_hours(self):
        text = "8 часов — 2\u202f320 ₽; 12 часов — 3\u202f480 ₽."
        rows, status = convert("shift", "net", "range", 2320, 3480, "4–5, 8, 9–10, 11–12", text, False)
        self.assertEqual(status, "accepted")
        self.assertEqual([x["hours"] for x in rows], [8, 12])
        self.assertEqual([x["target_value"] for x in rows], [290, 290])
        self.assertFalse(linked_scenarios(text, [10_000, 15_000]))

    def test_conflict_and_rotation_are_eligible_only_for_review(self):
        values = convert("shift", "net", "range", 80300, 94900, "11–12", "3 400–3 650 ₽ за смену", False)
        self.assertEqual(values, ([], "conflicting_shift_quote_in_text"))
        values = convert("shift", "net", "from", 30000, np.nan, "12", "Работа вахтой", True)
        self.assertEqual(values, ([], "rotation_shift_period_requires_review"))

    def test_interval_coherent_and_text_has_no_amount(self):
        rows, _ = convert("shift", "net", "range", 3300, 3900, "11–12", "", False)
        self.assertEqual(rows[0]["hourly_low"], 275)
        self.assertAlmostEqual(rows[0]["hourly_high"], 3900 / 11)
        self.assertEqual(text_for_model("Кассир. Оклад 120 000 рублей. 400 ₽ в час.", ""), "Кассир.")

    def test_transitive_group_merges(self):
        self.assertEqual(merge_groups(["a", "b", "c"], [("x", ""), ("x", "y"), ("y", "")]), ["a"] * 3)


if __name__ == "__main__":
    unittest.main()
