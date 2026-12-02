"""Critical target and leakage checks; run with unittest, no pytest needed."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from utils.prepare_salary_experiments import (CLASS_NAMES, FEATURES, Policy,
                                             label_class, parse_salary, prepare,
                                             write_outputs)
from utils.run_salary_experiments import run_experiments


def sample():
    return pd.DataFrame([{
        "source": "avito", "id": str(i), "salary_raw": f"{1000 + i * 20} ₽ за смену на руки",
        "city": "Москва", "profession": "Курьер", "График": "Гибкий",
        "analysis_status": "validated", "export_eligibility": "included",
        "employer_name_observed": f"Employer {i // 3}", "title": f"Offer {i}",
        "description": f"Unique duties {i}", "Количество рабочих часов в день": "8",
    } for i in range(150)])


class SalaryParserTests(unittest.TestCase):
    def test_closed_with_nbsp_and_literal_newline(self):
        p = parse_salary("4\u00a0000 — 6\u00a0000 ₽\\r\\nза\u00a0смену на\u00a0руки")
        self.assertEqual((p["salary_lower"], p["salary_upper"], p["salary_target"]), (4000, 6000, 5000))
        self.assertEqual((p["pay_unit"], p["tax_basis"]), ("shift", "net"))

    def test_one_sided_not_midpoint(self):
        for text, form in [("от 4 500 ₽ за смену на руки", "lower_only"),
                           ("до 8 000 ₽ за смену на руки", "upper_only")]:
            p = parse_salary(text)
            self.assertEqual(p["salary_form"], form)
            self.assertTrue(np.isnan(p["salary_target"]))

    def test_no_inferred_month_or_tax(self):
        p = parse_salary("80 000 — 100 000 ₽")
        self.assertEqual(p["pay_unit"], "unknown")
        self.assertEqual(p["tax_basis"], "unknown")
        self.assertEqual(parse_salary("100 ₽ в час до вычета налогов")["tax_basis"], "gross")

    def test_reject_ambiguous_invalid_and_foreign_currency(self):
        for text in ["5 000 — 4 000 ₽ за смену", "0 ₽", "100 USD", "4 500 ₽ + бонус 1000 ₽",
                     "от 4 000 — 5 000 ₽", "4 50 ₽", "500 ₽ в час за смену", "9" * 400 + " ₽"]:
            self.assertNotEqual(parse_salary(text)["salary_parse_status"], "parsed", text)

    def test_closed_boundary_classes(self):
        self.assertEqual(label_class(np.array([99, 100, 150, 200, 201]), 100, 200).tolist(),
                         [CLASS_NAMES[0], CLASS_NAMES[1], CLASS_NAMES[1], CLASS_NAMES[1], CLASS_NAMES[2]])


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.data = sample()
        self.result = prepare(self.data)

    def test_groups_and_shuffle_are_stable(self):
        reg = self.result["regression"]
        self.assertEqual(reg.groupby("split_group").split.nunique().max(), 1)
        pd.testing.assert_frame_equal(reg, prepare(self.data.sample(frac=1, random_state=9))["regression"])
        self.assertFalse(any("salary" in c for c in FEATURES))

    def test_holdout_salary_cannot_change_any_threshold(self):
        changed = self.data.copy()
        heldout_ids = set(self.result["regression"].query("split != 'train'").id)
        changed.loc[changed.id.isin(heldout_ids), "salary_raw"] = "999999 ₽ за смену на руки"
        new = prepare(changed)["three_class"].set_index("id").sort_index()
        old = self.result["three_class"].set_index("id").sort_index()
        pd.testing.assert_frame_equal(old[["reference_p25", "reference_p50", "reference_p75"]],
                                      new[["reference_p25", "reference_p50", "reference_p75"]])

    def test_training_reference_excludes_whole_own_group(self):
        reg = self.result["regression"]
        for row in self.result["three_class"].query("split == 'train'").itertuples():
            ref = reg[(reg.split == "train") & (reg.split_group != row.split_group)].salary_target
            self.assertEqual(row.reference_n, len(ref))
            self.assertEqual(row.reference_p25, ref.quantile(.25))
            self.assertEqual(row.reference_p75, ref.quantile(.75))

    def test_duplicate_text_links_employers(self):
        data = self.data.copy()
        data.loc[3, ["title", "description"]] = data.loc[0, ["title", "description"]].values
        reg = prepare(data)["regression"].set_index("id")
        self.assertEqual(reg.loc["0", "split_group"], reg.loc["5", "split_group"])

    def test_duplicate_key_fails(self):
        with self.assertRaises(ValueError):
            prepare(pd.concat([self.data, self.data.iloc[:1]]))

    def test_exclusions_are_a_complete_waterfall(self):
        data = self.data.copy()
        data.loc[0, "salary_raw"] = "4000 ₽ на руки"  # unknown period
        data.loc[1, "salary_raw"] = "от 4000 ₽ за смену на руки"
        data.loc[2, "salary_raw"] = "1000 — 9000 ₽ за смену на руки"
        data.loc[3, "График"] = "Вахта"
        result = prepare(data)
        reasons = result["audit"].set_index("id").exclusion_reason
        self.assertEqual(reasons.loc["0"], "not_explicit_shift")
        self.assertEqual(reasons.loc["1"], "one_sided_offer")
        self.assertEqual(reasons.loc["2"], "wide_range")
        self.assertEqual(reasons.loc["3"], "rotation_schedule")
        self.assertEqual(sum(result["summary"]["exclusions"].values()), len(data))

    def test_existing_outputs_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "new"
            write_outputs(self.result, output)
            with self.assertRaises(FileExistsError):
                write_outputs(self.result, output)

    def test_all_mandatory_and_optional_models_run(self):
        metrics, predictions = run_experiments(self.result["regression"], self.result["three_class"], optional=True)
        self.assertEqual(set(metrics["mandatory"]), {"validation", "test"})
        self.assertTrue(np.isfinite(metrics["mandatory"]["test"]["quantile_model"]["p50_mae"]))
        self.assertIn("below_p25_binary", metrics["optional"]["test"])
        self.assertFalse(predictions.empty)


if __name__ == "__main__":
    unittest.main()
