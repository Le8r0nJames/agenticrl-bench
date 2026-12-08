import unittest
from geometry_format import format_component


class GeometryFormatTests(unittest.TestCase):
    def test_prefill_is_counted_once(self):
        partial = r"reason</think>answer: \boxed{3}"
        for prefilled, text, bonus in [
            (True, partial, .1), (False, partial, 0.),
            (False, "<think>" + partial, .1), (True, "<think>" + partial, 0.),
            (False, r"<think>\boxed{3}</think>", 0.),
            (False, r"\boxed{3}", 0.),
        ]:
            with self.subTest(prefilled=prefilled, text=text):
                self.assertEqual(format_component(text, think_prefilled=prefilled), bonus)

    def test_missing_output_is_not_zero_reward(self):
        with self.assertRaises(ValueError):
            format_component(None, think_prefilled=False)
