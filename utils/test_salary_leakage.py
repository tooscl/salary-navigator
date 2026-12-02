import unittest

from ML.text_features.salary_leakage import amount_signals, strict_condition_text, template_key


class SalaryLeakageTests(unittest.TestCase):
    def test_detects_contextual_amounts_in_multiple_formats(self):
        examples = (
            "Зaрплaтa 8\u200b0\u202f000 p.",
            "420 в час",
            "120 за заказ",
            "от 82,5 тыс.",
            "двести пятьдесят тысяч рублей",
        )
        for text in examples:
            with self.subTest(text=text):
                self.assertTrue(amount_signals(text)[0])

    def test_filter_is_independent_of_the_training_label(self):
        self.assertEqual(amount_signals("Оплата 450 ₽", (450,)), (True, True))
        self.assertEqual(amount_signals("Оплата 450 ₽", (600,)), (True, False))
        self.assertEqual(amount_signals("Метраж 4500 м²", (4500,)), (False, True))

    def test_workload_mentions_are_preserved_without_their_numbers(self):
        text = "Смена 12 часов. Стаж 2 года. Работа на складе."
        self.assertFalse(amount_signals(text)[0])
        self.assertEqual(strict_condition_text(text), "Смена часов. Стаж года. Работа на складе.")
        self.assertEqual(strict_condition_text("Питание бесплатно. 420 в час."), "Питание бесплатно.")

    def test_template_ignores_numeric_price_format(self):
        body = "Комплектовщик на складе. Бесплатное питание и форма. " * 3
        self.assertEqual(template_key("Комплектовщик", body + "4500"),
                         template_key("Комплектовщик", body + "4 500"))
        self.assertEqual(template_key("Курьер", "Склад"), "")


if __name__ == "__main__":
    unittest.main()
