"""Regression checks against finally/examples/vacancies.csv and the original CLI."""
import json
import unittest

from .market_v5 import classify


class MarketTests(unittest.TestCase):
    def test_non_remote(self):
        card = dict(source="example", id="1", profession_resolved="Продавец",
                    city_resolved="Москва", description="Работа с кассой и выкладка товаров, график 2/2.")
        result = classify(card, 80000, worksite="Москва")
        self.assertEqual(result["model_route"], "non_remote")
        self.assertEqual(result["status_code"], "inside")
        self.assertEqual(result["id"], "1")
        self.assertAlmostEqual(result["score_below"], 0.3339866265024556)
        self.assertIsNone(result["score_inside"])
        self.assertAlmostEqual(result["score_above"], 0.17884575597465216)
        json.dumps(result, allow_nan=False)

    def test_remote(self):
        card = dict(source="example", id="2", profession="Оператор колл-центра",
                    city="Москва", description="Удалённый график 5/2, входящие звонки.")
        result = classify(card, 60000, mode="remote", worksite="Пенза")
        self.assertEqual(result["model_route"], "remote")
        self.assertEqual(result["city_worksite"], "")
        self.assertAlmostEqual(result["score_inside"], 0.943021352145978)
        self.assertAlmostEqual(sum(result["score_" + k] for k in ("below", "inside", "above")), 1)
        json.dumps(result, allow_nan=False)

    def test_mode_and_missing(self):
        for key, value, mode in (("Формат работы", "Удалённо", "remote"),
                                 ("График", "Вахта", "rotation"),
                                 ("Занятость", "Частичная", "part_time")):
            result = classify({key: value, "city_resolved": "Москва"}, 80000)
            self.assertEqual(result["mode"], mode)
            self.assertEqual(result["city_worksite"], "")
            self.assertTrue(result["warnings"])

    def test_invalid_offer(self):
        for amount in ("", None, True, 0, -1, "nan", "inf"):
            with self.assertRaises(ValueError):
                classify({}, amount)
        with self.assertRaises(ValueError):
            classify({}, 80000, mode="unknown")
