"""Pure functions of the OCR comparison bench (bench/metrics.py)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # bench/ lives next to tests/

from bench import metrics  # noqa: E402


class NormalizeTests(unittest.TestCase):
    def test_quotes_dashes_yo_and_spaces_become_one_form(self):
        self.assertEqual(metrics.normalize("«Ёлка» —  “ель”\n– ‘x’"), '"Елка" - "ель" - "х"')

    def test_latin_lookalikes_become_cyrillic(self):
        self.assertEqual(metrics.normalize("ИHH KПП"), "ИНН КПП")  # OCR mixes alphabets

    def test_number_sign_is_kept(self):
        self.assertEqual(metrics.normalize("№ 5"), "№ 5")  # NFKC would make «No»


class DistanceTests(unittest.TestCase):
    def test_levenshtein(self):
        self.assertEqual(metrics.distance("кошка", "кошка"), 0)
        self.assertEqual(metrics.distance("кошка", "мошка"), 1)
        self.assertEqual(metrics.distance("", "абв"), 3)
        self.assertEqual(metrics.distance("абв", ""), 3)
        self.assertEqual(metrics.distance("абвг", "бвгд"), 2)

    def test_cer_sums_errors_over_reference_length(self):
        pairs = [("абвг", "абвг"), ("абвг", "абв")]
        self.assertAlmostEqual(metrics.cer(pairs), 1 / 8)

    def test_cer_normalizes_both_sides(self):
        self.assertEqual(metrics.cer([("«ёж»", '"еж"')]), 0)

    def test_cer_of_empty_reference_is_zero(self):
        self.assertEqual(metrics.cer([]), 0)


class NumberTests(unittest.TestCase):
    def test_numbers_right_and_total(self):
        self.assertEqual(metrics.number_hits("дом 12, кв 3,50 и 2026", "дом 12, кв 3.50 и 2028"),
                         (2, 3))  # 3,50 == 3.50; one digit is not a number to check

    def test_missing_and_repeated_numbers(self):
        self.assertEqual(metrics.number_hits("10 10 20", "10"), (1, 3))

    def test_no_numbers(self):
        self.assertEqual(metrics.number_hits("текст", "текст 12"), (0, 0))


class UnknownWordTests(unittest.TestCase):
    def test_close_words_are_known(self):
        ref = "Структура грунта нарушена"
        self.assertEqual(metrics.unknown_words(ref, "Структурa грунта нарушена"), 0)
        self.assertEqual(metrics.unknown_words(ref, "Струкура грунта"), 0)  # 1 of 9 letters

    def test_invented_words_counted(self):
        ref = "Структура грунта нарушена"
        self.assertEqual(metrics.unknown_words(ref, "Структура which грунта ПОДПИСКА"), 2)

    def test_short_words_ignored(self):
        self.assertEqual(metrics.unknown_words("дом", "на по и"), 0)


class ComboTests(unittest.TestCase):
    def test_sure_rapidocr_is_kept(self):
        self.assertEqual(metrics.combo("текст", 0.95, "другое"), "текст")

    def test_unsure_rapidocr_gives_way_to_vl(self):
        self.assertEqual(metrics.combo("тскст", 0.5, "текст"), "текст")

    def test_vl_invention_is_rejected(self):
        self.assertEqual(metrics.combo("АССОЦИАЦИЯ ИЗЫСКАТЕЛЕЙ", 0.5, "ACCOUMAFFR MALL"),
                         "АССОЦИАЦИЯ ИЗЫСКАТЕЛЕЙ")

    def test_missing_vl_answer_keeps_rapidocr(self):
        self.assertEqual(metrics.combo("текст", 0.5, None), "текст")


class SummaryTests(unittest.TestCase):
    def test_summary_counts_blocks_with_all_numbers_right(self):
        refs = {"1": "дом 12 кв 34", "2": "текст", "3": "до 56"}
        hyps = {"1": "дом 12 кв 34", "2": "текст", "3": "до 57"}
        s = metrics.summary(refs, hyps)
        self.assertEqual((s["num_right"], s["num_total"]), (2, 3))
        self.assertEqual((s["num_blocks_ok"], s["num_blocks"]), (1, 2))
        self.assertEqual(s["blocks"], 3)

    def test_summary_treats_missing_answer_as_empty(self):
        s = metrics.summary({"1": "абвг"}, {})
        self.assertEqual(s["cer"], 1)


if __name__ == "__main__":
    unittest.main()
