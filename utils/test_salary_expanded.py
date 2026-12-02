"""Checks for broad coverage, target semantics and experiment isolation."""
import unittest

import numpy as np
import pandas as pd

from utils.salary_expanded import (FEATURES, LABELS, make_labels, parse_offer,
    prepare, recommend_estimators, run_task, select_variants, set_seed, training_mask)


def sample():
    rows = []
    for unit, suffix in [("shift", "за смену на руки"), ("unknown", ""), ("lower", "")]:
        for i in range(150):
            rows.append({"source": "avito", "id": f"{unit}-{i}",
                "salary_raw": f"{'от ' if unit == 'lower' else ''}{3000+i*40} ₽ {suffix}",
                "city": "Москва" if i % 5 else "", "profession": "Курьер" if i % 4 else "",
                "График": "Гибкий", "analysis_status": "validated", "export_eligibility": "included",
                "employer_name_observed": f"Employer {i//3}",
                "description": f"Duties {unit} {i}", "title": f"Offer {unit} {i}", "Оклад": "100000 ₽"})
    return pd.DataFrame(rows)


class ExpandedTests(unittest.TestCase):
    def setUp(self):
        self.raw = sample()
        self.offers, self.audit = prepare(self.raw)

    def test_week_day_and_conflicting_units(self):
        self.assertEqual(parse_offer("20 000 — 30 000 ₽ в неделю на руки")["pay_unit"], "week")
        self.assertEqual(parse_offer("500 ₽ за день")["pay_unit"], "day")
        self.assertEqual(parse_offer("500 ₽ за смену в неделю")["salary_parse_status"], "unparsed")

    def test_unknown_is_not_month(self):
        parsed = parse_offer("80 000 — 100 000 ₽")
        self.assertEqual(parsed["pay_unit"], "unknown")
        self.assertEqual(parsed["tax_basis"], "unknown")
        self.assertEqual(parsed["salary_target"], 90000)

    def test_endpoints_are_different_targets(self):
        parsed = parse_offer("от 5 000 ₽ за смену на руки")
        self.assertTrue(np.isnan(parsed["salary_target"]))
        lower = self.offers[self.offers.target_kind.eq("lower_endpoint")]
        self.assertEqual(len(lower), 150)
        self.assertTrue(lower.target_value.eq(lower.salary_lower).all())
        self.assertTrue(lower.salary_upper.isna().all())
        self.assertEqual(set(lower.task), {"lower_endpoint__unknown"})

    def test_missing_city_profession_kept_and_wage_features_excluded(self):
        self.assertEqual(len(self.offers), len(self.raw))
        self.assertTrue(self.offers.city.eq("__MISSING__").any())
        self.assertTrue(self.offers.profession.eq("__MISSING__").any())
        self.assertTrue(set(FEATURES).isdisjoint({"salary_raw", "salary_lower", "salary_upper", "target_value", "Оклад", "title", "description", "employer_name_observed"}))

    def test_split_fixed_before_policy_and_across_tasks(self):
        self.assertEqual(self.offers.groupby("split_group").split.nunique().max(), 1)
        narrow = self.offers[training_mask(self.offers, "narrow_raw")]
        self.assertTrue(narrow.split.eq("train").all())
        pd.testing.assert_frame_equal(self.offers, prepare(self.raw.sample(frac=1,random_state=4))[0])
        self.assertEqual(set_seed(self.offers,17).groupby("split_group").split.nunique().max(),1)

    def test_anonymous_names_do_not_merge_unrelated_people(self):
        raw = self.raw.copy()
        raw.employer_name_observed = "Пользователь"
        offers, _ = prepare(raw)
        self.assertEqual(offers.split_group.nunique(), len(offers))

    def test_review_and_invalid_stay_in_audit(self):
        raw = self.raw.copy()
        raw.loc[0,"export_eligibility"] = "fit_review_required"
        raw.loc[1,"salary_raw"] = "Зарплата не указана"
        raw.loc[2,"salary_raw"] = "0 — 100 ₽"
        offers,audit = prepare(raw)
        self.assertEqual(len(offers),len(raw)-3)
        self.assertEqual(len(audit),len(raw))
        self.assertEqual(set(audit.disposition),{"included_numeric","review_required","salary_missing","salary_invalid_bounds"})

    def test_no_holdout_in_reference_labels(self):
        labels = make_labels(self.offers).set_index("id").sort_index()
        raw = self.raw.copy()
        heldout = set(self.offers.loc[self.offers.split.ne("train"),"id"])
        for i in raw.index[raw.id.isin(heldout)]:
            raw.loc[i,"salary_raw"] = "999999 ₽ за смену на руки" if raw.loc[i,"id"].startswith("shift") else "999999 ₽"
        changed = make_labels(prepare(raw)[0]).set_index("id").sort_index()
        # lower endpoints turned into point offers above; compare original point IDs only.
        changed = changed.loc[labels.index]
        pd.testing.assert_frame_equal(labels[["reference_p25","reference_p50","reference_p75"]],
                                      changed[["reference_p25","reference_p50","reference_p75"]])

    def test_training_reference_excludes_own_group(self):
        labeled = make_labels(self.offers)
        joined = self.offers.merge(labeled,on=["source","id","task","split","split_group"])
        for row in joined.query("split == 'train' and reference_status == 'supported'").itertuples():
            reference = self.offers[(self.offers.task == row.task) & (self.offers.split == "train") &
                (self.offers.tax_basis == row.tax_basis) & (self.offers.split_group != row.split_group)]
            if row.reference_level == "city+profession+tax":
                reference=reference[(reference.city==row.city)&(reference.profession==row.profession)]
            elif row.reference_level == "profession+tax":
                reference=reference[reference.profession==row.profession]
            self.assertEqual(row.reference_n,len(reference))
            self.assertEqual(row.reference_p25,reference.target_value.quantile(.25))

    def test_selection_never_uses_test(self):
        metrics = pd.DataFrame([
            {"task":"point__unknown","variant":v,"split":s,"scope":"all","estimator":"model","mean_pinball":loss}
            for v,s,loss in [("all_raw","validation",2),("all_log","validation",1),
                             ("all_raw","test",0),("all_log","test",999)]])
        self.assertEqual(select_variants(metrics),{"point__unknown":"all_log"})

    def test_broad_models_run_on_identical_holdout(self):
        group=self.offers[self.offers.task.eq("point__unknown")]
        metrics, predictions, status=run_task(group,["all_raw","all_log"])
        self.assertEqual({s["status"] for s in status},{"fitted"})
        self.assertEqual(set(predictions[("all_raw","test")].id),set(predictions[("all_log","test")].id))
        self.assertTrue(all(np.isfinite(r["mean_pinball"]) for r in metrics))
        self.assertFalse(any(c.startswith("market") for c in self.offers))

    def test_baseline_can_be_recommended(self):
        metrics=pd.DataFrame([{"task":"point__unknown","variant":"all_raw","split":"validation",
            "scope":"all","estimator":name,"mean_pinball":loss}
            for name,loss in [("model",100),("baseline",90)]])
        self.assertEqual(recommend_estimators(metrics,{"point__unknown":"all_raw"}),{"point__unknown":"baseline"})


if __name__ == "__main__":
    unittest.main()
