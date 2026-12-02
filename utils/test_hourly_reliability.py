import unittest
from types import SimpleNamespace

from utils.audit_hourly_quote_units import label_decision, quoted_amounts
from utils.prepare_hourly_reliability import clean_text


class HourlyReliabilityTests(unittest.TestCase):
    def test_uppercase_shift_quote_is_not_hourly(self):
        statements = tuple(quoted_amounts("", "6 000 ₽ ЗА СМЕНУ — ВЫПЛАТЫ КАЖДЫЙ ДЕНЬ"))
        row = SimpleNamespace(origin="hour_recovered_from_text", hourly_low=6000, hourly_high=6000,
                              hours_low=1, hours_high=1)
        self.assertIn(("shift", 6000.0, 6000.0), statements)
        self.assertEqual(label_decision(row, "unspecified", statements), "period_unknown_after_quote_recheck")

    def test_both_quote_endpoints_need_support(self):
        row = SimpleNamespace(origin="card_shift_exact", hourly_low=400, hourly_high=2500,
                              hours_low=10, hours_high=10)
        statements = tuple(quoted_amounts("", "4 000 руб/смена."))
        self.assertEqual(label_decision(row, "shift", statements), "high_shift_amount_without_textual_confirmation")
        statements = tuple(quoted_amounts("", "За одну смену от 4 000 до 25 000 рублей."))
        self.assertEqual(label_decision(row, "shift", statements), "")

    def test_conflicting_period_in_long_form(self):
        row = SimpleNamespace(origin="card_shift_exact", hourly_low=4500, hourly_high=4500,
                              hours_low=10, hours_high=10)
        statements = tuple(quoted_amounts("", "Средний заработок 45 000 ₽ за 15 смен."))
        self.assertEqual(label_decision(row, "shift", statements), "contradictory_amount_for_same_period")

    def test_salary_threshold_does_not_change_features(self):
        for original, alternate in (
            ("49 за смену", "50 за смену"),
            ("за смену 999", "за смену 1\u202f000"),
            ("399/час", "1400/час"),
            ("восемьсот за смену", "одна тысяча двести за смену"),
            ("999", "10 000"),
        ):
            self.assertEqual(clean_text(f"Ночная работа, {original}.\nПредоставляем питание."),
                             clean_text(f"Ночная работа, {alternate}.\nПредоставляем питание."))


if __name__ == "__main__":
    unittest.main()
