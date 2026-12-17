import unittest

import pandas as pd

from .inputs import prepare
from .app import Predictor, features, lookup, vacancy_id

KEY = "1012505611"
URL = "https://www.avito.ru/sankt-peterburg/vakansii/prodavets_konsultant_1012505611?context=123"


class TestM4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Predictor()

    def test_snapshot(self):
        card = lookup(KEY)
        self.assertNotIn("salary_raw", card)
        self.assertNotIn("description", card)
        result = self.model.predict({"query": KEY})
        self.assertEqual(result, self.model.predict({"query": URL, "snapshot":True}))
        self.assertEqual(result["profession"], "Продавец")
        self.assertTrue(0 < result["p25"] <= result["p50"] <= result["p75"])

    def test_blind(self):
        card = dict(city_resolved="Пенза", profession_resolved="Продавец", salary_raw="от 3 000 ₽ за смену на руки",
                    description="Доход от 120 тысяч рублей за ночные смены предусмотрены дополнительные выплаты, оплачиваем переезд, проживание и обеды.")
        card["Количество рабочих часов в день"] = "8, 12"
        other = dict(card, salary_raw="от 9 000 ₽ за смену на руки",
                     description=card["description"].replace("120 тысяч рублей", "250 000 ₽"))
        X = features(prepare(card))
        pd.testing.assert_frame_equal(X, features(prepare(other)))
        self.assertEqual(self.model.predict(card), self.model.predict(other))
        self.assertEqual(X.hours_variant.tolist(), [8,12])
        self.assertEqual(X.salary_tax.iloc[0], "net")
        self.assertEqual(X.salary_shape.iloc[0], "from")
        for name in ("sch_night","pay_bonus","perk_food","perk_housing","perk_relocation_help"):
            self.assertEqual(X["cond_"+name].iloc[0], 1)
        self.assertEqual(len(X.columns),149)
        self.assertEqual(len(self.model.predict(card)["scenarios"]),2)

    def test_missing_pay(self):
        result = self.model.predict(dict(city_resolved="Москва", profession_resolved="Продавец"))
        self.assertGreater(result["p50"],0)

    def test_errors(self):
        with self.assertRaises(LookupError):
            lookup("999999999999999")
        for value in ("https://avito.ru.example.org/vakansii/a_123", "https://avito.ru/auto/a_123", ""):
            with self.assertRaises(ValueError):
                vacancy_id(value)
        with self.assertRaises(ValueError):
            self.model.predict({"salary_raw": "50000"})
