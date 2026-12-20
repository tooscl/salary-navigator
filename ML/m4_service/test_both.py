import unittest

from .app import Predictor, monthly_take_home
from utils.salary_normalization import _annual_net_to_gross
from .offer import net_offer
from .test_html import PAGE, URL


class BothTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Predictor()

    def test_progressive_conversion(self):
        self.assertEqual(monthly_take_home(100000), 87000)
        self.assertEqual(monthly_take_home(300000), 259000)
        for gross in (50000, 200000, 200001, 416666, 420000, 1800000, 5000000):
            self.assertAlmostEqual(_annual_net_to_gross(monthly_take_home(gross) * 12) / 12,
                                   gross, delta=1)

    def test_all_shifts_net(self):
        result = self.model.predict({"profession_resolved": "Продавец", "city_resolved": "Москва",
                                     "salary_raw": "за смену на руки",
                                     "Количество рабочих часов в день": "8, 12", "monthly_net_rub": 65000})
        self.assertEqual(result["unit"], "RUB/month net")
        self.assertEqual(result["classification"][0]["monthly_net_rub"], 65000)
        self.assertEqual(len(result["scenarios"]), 2)
        for row in [result] + result["scenarios"]:
            for key in ("p25", "p50", "p75"):
                self.assertEqual(row[key], monthly_take_home(row["gross"][key]))

    def test_snapshot(self):
        result = self.model.predict({"query": "1347807861"})
        self.assertEqual([x["monthly_net_rub"] for x in result["classification"]], [90000, 105000])
        self.assertEqual(result["offer_source"], "advert")
        self.assertTrue(result["offer"]["assumed_month"])
        self.assertTrue(all(x["id"] == result["id"] for x in result["classification"]))

    def test_shift_and_override(self):
        base = {"query": "1012505611"}
        original = self.model.predict(base)
        self.assertFalse(original["classification"])
        override = self.model.predict(dict(base, monthly_net_rub=60000, mode="remote"))
        self.assertEqual(override["classification"][0]["model_route"], "remote")
        self.assertEqual(override["scenarios"], original["scenarios"])

    def test_dom(self):
        page = PAGE.decode().replace("Fixture job", "Продавец")
        page += '<div data-marker="item-view/item-price">50 000 ₽ в месяц на руки</div>'
        one, two = [self.model.predict(dict(html=page.replace("50 000", n), query=URL))
                    for n in ("30 000", "250 000")]
        self.assertEqual(one["inputs"], two["inputs"])
        self.assertEqual(one["scenarios"], two["scenarios"])
        self.assertNotEqual(one["classification"][0]["status_code"], two["classification"][0]["status_code"])
        self.assertFalse(one["offer"]["assumed_month"])
        self.assertNotIn("description", one["inputs"])

    def test_refuse_unclear_amounts(self):
        for price in ("3 000 ₽ за смену на руки", "45 000 ₽ до налогов", "400 ₽ в час на руки",
                      "0 ₽ на руки", "200 000 ₽", "1 000 $ на руки"):
            self.assertIsNone(net_offer(price))
