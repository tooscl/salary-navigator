import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from ML.hourly_baseline import COLUMNS, input_blocks, workload
from utils.prepare_hourly_salary_study import HOURS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ML"))
from run_salary_hourly import MODELS, predict_hourly  # noqa: E402


class HourlyBaselineTests(unittest.TestCase):
    def test_only_independent_hours_control_the_shift_path(self):
        frame = pd.DataFrame({
            HOURS: ["8", "8–12", "8, 12", "", "до 8"],
            "description": ["Зарплата за 12 часов 6000 ₽"] * 5,
        })
        both = workload(frame, "single_range")
        exact = workload(frame, "exact")
        self.assertEqual(both.hours.tolist()[:2], [8, 10])
        self.assertEqual(both.loc[1, ["hours_low", "hours_high"]].tolist(), [8, 12])
        self.assertTrue(both.hours.iloc[2:].isna().all())
        self.assertTrue(exact.hours.iloc[1:].isna().all())

    def test_salary_substitution_keeps_inference_inputs(self):
        common = {"profession_resolved": "Кассир", "График": "Ночной", "city_resolved": "Санкт-Петербург"}
        first = pd.DataFrame([dict(common, title="Кассир. 999 ₽ за смену", salary_raw="999", unit="shift",
                                   tax="net", description="Питание. 999 за смену", **{HOURS: "8"})])
        second = pd.DataFrame([dict(common, title="Кассир. 1 200 ₽ за смену", salary_raw="1200", unit="hour",
                                    tax="gross", description="Питание. 1 200 за смену", **{HOURS: "8"})])
        for original, changed in zip(input_blocks(first), input_blocks(second)):
            self.assertTrue(original.equals(changed))

    def test_default_and_archived_api(self):
        frame = pd.DataFrame({
            "mode": ["ordinary"] * 5, "unit": ["shift", "shift", "hour", "shift", "unknown"],
            "tax": ["net", "net", "net", "gross", "net"], HOURS: ["8–12", "8, 12", "", "8", "8"],
        }, index=[20, 7, 5, 2, 1])
        with patch("ML.hourly_baseline.HourlyBaseline") as baseline:
            baseline.return_value.predict.return_value = pd.DataFrame(
                [[90, 100, 110], [80, 90, 100], [100, 110, 120]], columns=COLUMNS
            )
            result = predict_hourly(frame)
            self.assertEqual(baseline.return_value.predict.call_args.kwargs["hours_policy"], "single_range")
            self.assertEqual(result.approach.tolist(), ["direct_and_shift", "direct_hour", "direct_hour",
                                                       "abstain", "abstain"])
            self.assertEqual(result.p50_hour.iloc[:3].tolist(), [100, 90, 110])
            self.assertTrue(result[COLUMNS].iloc[3:].isna().all().all())
        with patch("run_salary_hourly.predict_hourly_legacy") as archived:
            self.assertIs(predict_hourly(frame, folder=MODELS), archived.return_value)
            archived.assert_called_once_with(frame, "exact", None, MODELS)


if __name__ == "__main__":
    unittest.main()
