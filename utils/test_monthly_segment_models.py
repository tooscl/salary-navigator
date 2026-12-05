"""Regression checks for the two packaged monthly salary segment models."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ML.normalized_salary import regular_monthly, rotation_monthly


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "ML" / "models"


def card(schedule, work_format):
    return pd.DataFrame([{
        "source": "avito", "id": "test", "График": schedule, "Формат работы": work_format,
        "city_resolved": "Екатеринбург", "profession_resolved": "Комплектовщик",
        "title": "Комплектовщик", "description": "Опыт работы и питание. Вахта 30/30.",
        "Длительность вахты": "30", "Количество рабочих часов в день": "11–12",
    }])


class MonthlySegmentModelTests(unittest.TestCase):
    def test_packaged_models_predict_without_salary(self):
        cases = (
            (regular_monthly, "2026-12-05_regular_monthly_dedup", card("Сменный", "На месте")),
            (rotation_monthly, "2026-12-05_rotation_monthly_net", card("Вахта", "На месте")),
        )
        for module, folder, vacancy in cases:
            with self.subTest(model=folder):
                path = MODELS / folder
                result = module.predict_cards(path, vacancy)
                with_salary = module.predict_cards(path, vacancy.assign(salary_raw="9999999"))
                pd.testing.assert_frame_equal(result, with_salary)
                values = result[["p25", "p50", "p75"]].to_numpy()
                self.assertTrue(np.isfinite(values).all())
                self.assertTrue((values > 0).all())
                self.assertTrue((np.diff(values, axis=1) >= 0).all())

    def test_wrong_segments_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "outside rotation and remote"):
            regular_monthly.predict_cards(MODELS, card("Вахта", "На месте"))
        with self.assertRaisesRegex(ValueError, "outside rotation and remote"):
            regular_monthly.predict_cards(MODELS, card("Гибкий", "Удалённо"))
        with self.assertRaisesRegex(ValueError, "only rotation"):
            rotation_monthly.predict_cards(MODELS, card("Сменный", "На месте"))

    def test_rotation_training_weight_reference_uses_fit_labels(self):
        labels = pd.DataFrame({"target_value": [100., 200., 300., 400., 500.],
                               "weight": 1., "confirmed": False})
        package = pd.Series(False, index=labels.index)
        fit = pd.Index([0, 1])
        previous = rotation_monthly.evidence_weights(labels, package, fit)
        changed = labels.copy()
        changed.loc[2:, "target_value"] = 999_999.
        actual = rotation_monthly.evidence_weights(changed, package, fit)
        pd.testing.assert_series_equal(previous.loc[fit], actual.loc[fit])

    def test_ambiguous_cycles_do_not_produce_a_unique_hours_estimate(self):
        certain = rotation_monthly.workload_row(
            "", "Вахта 30/30. Оплачивается 11 часов.", "30", "11–12")
        self.assertAlmostEqual(certain["rotation_calendar_paid_hours"], 167.40625)
        ambiguous = rotation_monthly.workload_row(
            "", "Вахта 30/30. Вахта 45/15. Оплачивается 11 часов.", "", "")
        self.assertEqual(ambiguous["rotation_cycle_options"], 2)
        self.assertTrue(np.isnan(ambiguous["rotation_calendar_paid_hours"]))


if __name__ == "__main__":
    unittest.main()
