"""Pure functions of the OCR comparison bench (bench/metrics.py)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # bench/ lives next to tests/

from bench import build, files, metrics, score  # noqa: E402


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

    def test_threshold_is_a_parameter(self):
        self.assertEqual(metrics.combo("тскст", 0.9, "текст"), "тскст")  # default VL_BELOW 0.85
        self.assertEqual(metrics.combo("тскст", 0.9, "текст", below=0.95), "текст")
        self.assertEqual(metrics.combo("тскст", 0.99, "текст", below=1.01), "текст")  # all blocks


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


class ReferenceKeyTests(unittest.TestCase):
    def rec(self, page, bbox, text="т"):
        return {"source": "ocr", "page": page, "bbox": bbox, "text": text}

    def test_block_id_does_not_depend_on_its_place_in_the_answer(self):
        a, b = self.rec(1, [0.1, 0.1, 0.5, 0.2]), self.rec(1, [0.1, 0.3, 0.5, 0.4])
        first = {i["id"]: i["bbox"] for i in build.scan_items("a0", [a, b])}
        # a new block before them shifts every position in the answer
        extra = self.rec(1, [0.1, 0.5, 0.5, 0.6])
        second = {i["id"]: i["bbox"] for i in build.scan_items("a0", [extra, a, b])}
        self.assertEqual({k: v for k, v in second.items() if v != extra["bbox"]}, first)

    def test_blocks_with_the_same_box_get_different_ids(self):
        r = self.rec(1, [0.1, 0.1, 0.5, 0.2])
        ids = [i["id"] for i in build.scan_items("a0", [r, dict(r)])]
        self.assertEqual(len(set(ids)), 2)

    def test_rebuild_keeps_checked_references_and_reports_the_lost(self):
        def blk(i, bbox):
            return {"id": i, "pdf": "a.pdf", "page": 1, "bbox": bbox}
        bx, by, bg, bd = ([0.1, 0.1, 0.5, 0.2], [0.1, 0.3, 0.5, 0.4],
                          [0.1, 0.5, 0.5, 0.6], [0.1, 0.7, 0.5, 0.8])
        items = [dict(blk("x", bx), draft="новый x"), dict(blk("y", by), draft="новый y")]
        old = [dict(blk("x", bx), text="сверено", checked=True),
               dict(blk("gone", bg), text="пропало", checked=True),
               dict(blk("draft-only", bd), text="черновик", checked=False)]
        refs, lost = build.merge_references(items, old, [])
        self.assertEqual(refs, [dict(blk("x", bx), text="сверено", checked=True),
                                dict(blk("y", by), text="новый y", checked=False)])
        self.assertEqual([r["id"] for r in lost], ["gone"])  # a checked one with no block now


class RebuildTests(unittest.TestCase):
    PT = 0.3 / 800  # a shift of 0.3 pt on a page 800 pt high, in shares of the page

    def item(self, page, bbox, draft="чер"):
        iid = build.block_key("a0", page, bbox)
        return {"id": iid, "pdf": "a/pdf/a0.pdf", "page": page, "bbox": bbox, "draft": draft}

    def shifted(self, bbox, k):
        return [v + self.PT * k for v in bbox]

    def test_two_rebuilds_with_shifted_boxes_lose_no_checked_reference(self):
        boxes = [[0.1, 0.1, 0.5, 0.2], [0.1, 0.3, 0.5, 0.4]]
        rows, lost = build.merge_references([self.item(1, b) for b in boxes], [], [])
        for r in rows:
            r["text"], r["checked"] = "сверено " + r["id"], True
        ids = [r["id"] for r in rows]
        for k in (1, 2):  # two rebuilds in a row
            items = [self.item(1, self.shifted(b, k)) for b in boxes]
            rows, lost = build.merge_references(items, rows, lost)
            self.assertEqual(lost, [])
            self.assertEqual([r["id"] for r in rows], ids)
            self.assertEqual([i["id"] for i in items], ids)  # items.jsonl keeps the ids too
            self.assertTrue(all(r["checked"] for r in rows))

    def test_one_box_serves_one_reference(self):
        box = [0.1, 0.1, 0.5, 0.2]
        old, _ = build.merge_references([self.item(1, box), self.item(1, self.shifted(box, 1))], [], [])
        for r in old:
            r["checked"] = True
        items = [self.item(1, box)]
        rows, lost = build.merge_references(items, old, [])
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(lost), 1)

    def test_block_without_a_pair_goes_to_lost_and_comes_back(self):
        a, b = [0.1, 0.1, 0.5, 0.2], [0.1, 0.3, 0.5, 0.4]
        rows, lost = build.merge_references([self.item(1, a), self.item(1, b)], [], [])
        for r in rows:
            r["text"], r["checked"] = "сверено", True
        rows, lost = build.merge_references([self.item(1, a)], rows, lost)
        self.assertEqual([r["id"] for r in lost], [build.block_key("a0", 1, b)])
        rows, lost = build.merge_references([self.item(1, a)], rows, lost)  # lost kept, no dupes
        self.assertEqual(len(lost), 1)
        items = [self.item(1, a), self.item(1, self.shifted(b, 1))]
        rows, lost = build.merge_references(items, rows, lost)
        self.assertEqual(lost, [])
        self.assertEqual([r["text"] for r in rows], ["сверено", "сверено"])

    def test_other_page_is_not_a_pair(self):
        box = [0.1, 0.1, 0.5, 0.2]
        rows, _ = build.merge_references([self.item(1, box)], [], [])
        rows[0]["checked"] = True
        rows, lost = build.merge_references([self.item(2, box)], rows, [])
        self.assertEqual(len(lost), 1)
        self.assertFalse(rows[0]["checked"])


class ThresholdTests(unittest.TestCase):
    """bench/score.py: combo at several thresholds (sent_to_vl, combo_seconds, level_table)."""

    RAPID = {"1": {"id": "1", "text": "тскст", "conf": 0.5},   # unsure, VL reads it right
             "2": {"id": "2", "text": "дом", "conf": 0.9},     # sure, VL reads it wrong
             "3": {"id": "3", "text": "река", "conf": 0.5},    # unsure, no VL answer
             "4": {"id": "4", "text": "АССОЦИАЦИЯ", "conf": 0.5}}  # unsure, VL invents
    VL = {"1": {"id": "1", "text": "текст"}, "2": {"id": "2", "text": "дым"},
          "3": {"id": "3", "text": None}, "4": {"id": "4", "text": "ACCOUMAFFR"}}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = mock.patch.dict(os.environ, {files.DATA_ENV: self.tmp.name})
        env.start()
        self.addCleanup(env.stop)
        self.results = Path(self.tmp.name) / "results"
        self.results.mkdir()

    def write_meta(self, engine, seconds, pages):
        (self.results / f"a-{engine}.meta.json").write_text(
            json.dumps({"seconds": seconds, "pages": pages}), encoding="utf-8")

    def test_sent_to_vl_counts_blocks_below_threshold_with_an_answer(self):
        self.assertEqual(score.sent_to_vl(self.RAPID, self.VL, 0.85), (2, 1))  # 1 and 4; 4 rejected
        self.assertEqual(score.sent_to_vl(self.RAPID, self.VL, 1.01), (3, 1))  # 2 joins; 3 has no answer

    def test_combo_seconds_adds_share_of_vl_time_to_rapidocr(self):
        self.write_meta("rapid", 20, 2)
        self.write_meta("vl", 40, 2)
        self.assertEqual(score.combo_seconds("a", 0.5), "20,0")  # 10 + 0.5 * 20
        self.assertEqual(score.combo_seconds("a", 0), "10,0")

    def test_combo_seconds_without_meta_is_a_dash(self):
        self.write_meta("rapid", 20, 2)
        self.assertEqual(score.combo_seconds("a", 0.5), "—")  # no VL time measured

    def test_level_table_has_a_row_per_threshold(self):
        files.write_jsonl(self.results / "a-rapid.jsonl", self.RAPID.values())
        files.write_jsonl(self.results / "a-vl.jsonl", self.VL.values())
        refs, tsv = {"1": "текст", "2": "дом"}, []
        lines = score.level_table("a", refs, tsv)
        self.assertEqual(lines[0], score.LEVEL_HEAD)
        rows = [line.split(" | ") for line in lines[1:]]
        self.assertEqual([r[0] for r in rows], ["| 0,85", "| 0,90", "| 0,95", "| все блоки"])
        self.assertEqual([r[1] for r in rows], ["2/4", "2/4", "3/4", "3/4"])  # block 2 at 0.9
        self.assertEqual(rows[0][3], "0,00%")  # VL fixed block 1, block 2 stays RapidOCR
        self.assertNotEqual(rows[2][3], "0,00%")  # at 0.95 «дым» replaces «дом»
        self.assertEqual(len(tsv), len(score.THRESHOLDS) * len(refs))

    def test_level_table_without_vl_answers_is_empty(self):
        files.write_jsonl(self.results / "a-rapid.jsonl", self.RAPID.values())
        self.assertEqual(score.level_table("a", {"1": "текст"}, []), [])


if __name__ == "__main__":
    unittest.main()
