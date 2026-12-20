from pathlib import Path
import unittest
from unittest.mock import patch
from .app import Predictor
from .avito import CACHE,parse,live,direct_url

FIXTURES = Path(__file__).resolve().parents[2]/"Scraper/fixtures"
URL = "https://www.avito.ru/serpuhov/vakansii/job_123"
PAGE = (FIXTURES/"detail_location_heading.html").read_bytes()


class HTMLTests(unittest.TestCase):
    def setUp(self):
        CACHE.clear()

    def test_file(self):
        card = parse(PAGE)
        self.assertEqual(card["city_resolved"],"Серпухов")
        self.assertEqual(card["График"],"Сменный")
        self.assertEqual(card["region"],"Московская область")
        self.assertNotIn("Скрытая",card["location_observed"])
        self.assertNotIn("salary_raw",card)

    def test_refuse(self):
        with self.assertRaises(RuntimeError):
            parse((FIXTURES/"blocked_overlay.html").read_bytes())
        with self.assertRaises(ValueError):
            parse(PAGE,URL+"4")
        with self.assertRaises(ValueError):
            parse(b"<body>no job</body>",URL)
        with self.assertRaises(ValueError):
            direct_url("https://www.avito.ru@localhost/vakansii/job_123")

    @patch("ML.m4_service.avito.download")
    def test_same_prediction(self,download):
        download.return_value = (PAGE,URL)
        model = Predictor()
        by_url = model.predict({"query":URL+"?context=test"})
        live(URL)
        self.assertEqual(download.call_count,1)
        by_file = model.predict({"html":PAGE.decode()})
        for name in ("p25","p50","p75","inputs","id"):
            self.assertEqual(by_file[name],by_url[name])

    def test_omit_money(self):
        text = PAGE.decode().replace("Fixture job","Продавец")
        text += '<div data-marker="item-view/item-price-container">от 50 000 ₽ на руки</div>'
        text += '<script>throw Error("captcha")</script>'
        card = parse(text.encode())
        self.assertEqual(card["salary_shape"],"from")
        self.assertEqual(card["salary_tax"],"net")
        other = parse(text.replace("50 000","120 000").encode())
        self.assertNotEqual(card["net_offer"], other["net_offer"])
        for item in (card,other):
            item.pop("net_offer")
            item.pop("observed_at")
        self.assertEqual(card,other)
