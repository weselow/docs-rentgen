"""docs-rentgen merge rules on a synthetic PDF + MinerU zip, with a fake OCR (no server, no models)."""
import json
import os
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import pymupdf as fitz

from docs_rentgen import core, ocr as ocr_module
from docs_rentgen.core import (Page, clean_vl, convert, is_stamp, numbers, read_blocks, reading_order,
                                misread_requisites, requisites, rows_ru, vl_suspect)

W, H = 600, 800


class FakeOCR:
    """Returns fixed lines (text, box[, confidence]); boxes in page points, scaled to the pixmap."""

    def __init__(self, lines):
        self.lines, self.calls = lines, 0

    def run(self, pix):
        self.calls += 1
        sx, sy = pix.width / W, pix.height / H
        return [{"text": t, "confidence": (conf or [0.9])[0],
                 "polygon_px": [[x0 * sx, y0 * sy], [x1 * sx, y0 * sy],
                                [x1 * sx, y1 * sy], [x0 * sx, y1 * sy]]}
                for t, (x0, y0, x1, y1), *conf in self.lines]


def box(x0, y0, x1, y1):
    return [x0 / W, y0 / H, x1 / W, y1 / H]


def text_block(kind, bbox, text):
    return {"type": kind, "bbox": bbox, "content": [{"type": "text", "content": text}]}


class RentgenTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        doc = fitz.open()
        page = doc.new_page(width=W, height=H)
        page.insert_text((50, 60), "Native heading 1.25")          # text layer, y 50..62
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 50, 50), False)
        pix.clear_with(255)
        page.insert_image(fitz.Rect(0, 100, W, 700), pixmap=pix)   # "scan" area
        self.pdf = self.tmp / "doc.pdf"
        doc.save(self.pdf)
        doc.close()

    def make_zip(self, blocks, *more_pages, name="m.zip"):
        mj = {"metadata": {"producer": {"name": "mineru", "version": "4.3.0"}},
              "extensions": {"mineru": {"tier": "advanced"}},
              "pages": [{"page_idx": i, "blocks": b} for i, b in enumerate((blocks, *more_pages))]}
        z = self.tmp / name
        with zipfile.ZipFile(z, "w") as f:
            f.writestr("middle_json.json", json.dumps(mj, ensure_ascii=False))
            f.writestr("images/page_0_chart_5.jpg", b"jpg")
        return z

    def test_merge_rules(self):
        blocks = [
            text_block("paragraph_title", box(40, 45, 300, 66), "Native heading 1.25"),
            text_block("text", box(40, 120, 400, 160), ": 3"),        # Cyrillic lost by MinerU
            {"type": "table", "bbox": box(40, 200, 500, 300), "content": [
                {"type": "table_body", "bbox": box(40, 200, 500, 300),
                 "content": "<table><tr><td>1,90</td><td>2,69</td>"
                            "<td><eq>E_{0,100}</eq></td></tr></table>"}]},
            {"type": "table", "bbox": box(40, 650, 560, 690), "content": [
                {"type": "table_body", "bbox": box(40, 650, 560, 690),
                 "content": "<table><tr><td>Изм.</td><td>Подпись</td><td>Дата</td></tr></table>"}]},
            {"type": "chart", "bbox": box(40, 400, 300, 500), "content": [
                {"type": "chart_body", "bbox": box(40, 400, 300, 500),
                 "image_path": "images/page_0_chart_5.jpg", "content": "| P | ~0,055 |"}]},
            text_block("page_number", box(550, 760, 560, 770), "7"),
            text_block("aside_text", box(5, 600, 30, 780), "Инв. № подл."),
        ]
        ocr = FakeOCR([("Номер выработки: 3", (45, 125, 300, 140)),
                       ("1,90", (50, 220, 90, 235)), ("2,70", (100, 220, 140, 235)),
                       ("Физические свойства грунта", (40, 170, 300, 185))])  # in no block
        out = self.tmp / "out"
        report = convert(self.pdf, self.make_zip(blocks), out, ocr)
        md = (out / "document.md").read_text(encoding="utf-8")

        self.assertIn("<!-- стр. 1 -->", md)
        self.assertIn("## Native heading 1.25", md)               # text layer: MinerU kept
        self.assertIn("Номер выработки: 3", md)                   # scan: OCR replaces ": 3"
        self.assertNotIn("\n\n: 3\n", md)
        self.assertIn("<td>1,90</td>", md)                         # VLM table body kept
        self.assertIn("нет в таблице: 2.70; лишние: 2.69", md)     # number check flags it
        self.assertNotIn("Подпись", md)                            # frame stamp dropped
        self.assertNotIn("~0,055", md)                             # chart guesses dropped
        self.assertIn("![график, стр. 1](images/page_0_chart_5.jpg)", md)
        self.assertTrue((out / "images" / "page_0_chart_5.jpg").exists())
        self.assertNotIn("Инв. № подл.", md)
        self.assertIn("Вне разметки MinerU (стр. 1):** Физические свойства грунта", md)
        self.assertEqual(ocr.calls, 1)                             # one OCR pass per page
        self.assertEqual(report["counts"]["stamp"], 1)
        sources = [json.loads(line)["source"] for line in
                   (out / "blocks.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(sources, ["mineru", "ocr"])

    def vl_blocks(self):
        return [text_block("paragraph_title", box(40, 45, 300, 66), "Native heading 1.25"),
                text_block("text", box(40, 120, 400, 160), ": 3,15"),
                text_block("text", box(40, 400, 400, 440), ": 7"),
                text_block("text", box(40, 500, 400, 540), "")]

    def vl_ocr(self):
        return FakeOCR([("Номер выработки: 3,15", (45, 125, 300, 140), 0.97),   # sure
                        ("Отбор: 1,20", (45, 405, 300, 420), 0.95),
                        ("Масштаб", (45, 425, 300, 437), 0.62)])               # unsure line
        # the block at y 500 has no RapidOCR line at all: unsure too

    def test_unsure_blocks_go_to_block_reader(self):
        ocr = self.vl_ocr()
        seen = {}

        def reader(crops):
            seen.update(crops)
            first, second = sorted(crops)   # "<pdf>_<page>_<bbox>": by page, then top
            return {first: "Отбор: \\(\\underline{1,28}\\) Масштаб", second: "Срез"}

        out = self.tmp / "out"
        z = self.make_zip(self.vl_blocks())
        cache = {}
        (texts,) = read_blocks([(self.pdf, z, cache)], reader, ocr)
        report = convert(self.pdf, z, out, ocr, block_text=texts, lines_cache=cache)
        self.assertEqual(len(seen), 2)               # not the text-layer one, not the sure one
        self.assertTrue(all(png.startswith(b"\x89PNG") for png in seen.values()))
        md = (out / "document.md").read_text(encoding="utf-8")
        self.assertIn("Номер выработки: 3,15", md)                 # sure: RapidOCR kept
        self.assertIn("Отбор: 1,28 Масштаб", md)                    # LaTeX unwrapped
        self.assertIn("\n\nСрез\n", md)
        self.assertIn("PaddleOCR-VL", md)
        recs = [json.loads(line) for line in
                (out / "blocks.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["source"] for r in recs], ["mineru", "ocr", "ocr-vl", "ocr-vl"])
        self.assertEqual(recs[2]["rapidocr_text"], "Отбор: 1,20 Масштаб")
        self.assertEqual(recs[2]["numbers_differ"], {"vl": ["1.28"], "rapidocr": ["1.20"]})
        self.assertNotIn("numbers_differ", recs[3])
        self.assertEqual(report["counts"]["numbers_differ"], 1)
        self.assertEqual(ocr.calls, 1)              # first pass lines reused by the second

    def test_block_reader_failure_falls_back(self):
        def reader(crops):
            raise RuntimeError("server down")

        ocr = self.vl_ocr()
        out = self.tmp / "out"
        z = self.make_zip(self.vl_blocks())
        (texts,) = read_blocks([(self.pdf, z, {})], reader, ocr)
        self.assertIsNone(texts)
        convert(self.pdf, z, out, ocr, block_text=texts)
        md = (out / "document.md").read_text(encoding="utf-8")
        self.assertIn("Отбор: 1,20 Масштаб", md)
        self.assertIn("RapidOCR для", md)

    def test_text_page_needs_no_ocr(self):
        blocks = [text_block("text", box(40, 45, 300, 66), "Native heading 1.25")]
        doc = fitz.open()
        doc.new_page(width=W, height=H).insert_text((50, 60), "Native heading 1.25 " * 10)
        doc.save(self.pdf)
        doc.close()
        ocr = FakeOCR([])
        convert(self.pdf, self.make_zip(blocks), self.tmp / "out", ocr)
        self.assertEqual(ocr.calls, 0)

    def test_clean_vl(self):
        self.assertEqual(clean_vl("e-mail: \\(\\underline{\\text{info@x.ru}}\\)"), "e-mail: info@x.ru")
        self.assertEqual(clean_vl("\\(\\underline\\text{info@x.ru}\\)"), "info@x.ru")
        self.assertEqual(clean_vl("В числителе:  номер\nВ знаменателе"), "В числителе: номер\nВ знаменателе")
        self.assertEqual(clean_vl("ΓΠЗУ № РΦ-00"), "ГПЗУ № РФ-00")
        self.assertEqual(clean_vl("угол φ = 0,5"), "угол φ = 0,5")    # small Greek letters stay
        self.assertEqual(clean_vl("Φ = 0,5 Γ"), "Φ = 0,5 Γ")          # no Russian, no change

    def test_clean_vl_dollars_around_whole_answer_removed(self):
        self.assertEqual(clean_vl("$Лист 5$"), "Лист 5")
        self.assertEqual(clean_vl("  $$Лист 5$$\n"), "Лист 5")
        self.assertEqual(clean_vl("$Лист\n5$"), "Лист\n5")
        self.assertEqual(clean_vl("$\\(\\underline\\text{Лист 5}\\)$"), "Лист 5")  # both wrappers

    def test_clean_vl_dollars_inside_text_stay(self):
        for text in ("стоимость 100 $", "$5 и $7", "цена $5", "$5 и $7 $", "$5 и $$7$"):
            self.assertEqual(clean_vl(text), text, text)            # prices, not a wrapper

    def test_vl_suspect(self):
        self.assertIsNone(vl_suspect("В числителе: номер скважины", "ислителе: номеД сквахины"))
        self.assertIsNone(vl_suspect("OGPH 1027700132195", "000501"))      # RapidOCR: no letters
        self.assertIsNone(vl_suspect("угол φ = 25°", "угол ф = 25"))
        self.assertEqual(vl_suspect("бүс сурсөн хөлс", "іэтфрмоаниыох)"), "foreign letters")
        self.assertEqual(vl_suspect("ph. 2-e Specimen, dem 5,่ายกิจ", "y.248"), "foreign letters")
        self.assertEqual(vl_suspect("ACCOUMAFFR CHOPERTYNPPYMIK", "АССОЦИАЦИЯ САМОРИГУЛИРУВИЫХ"),
                         "Latin where RapidOCR reads Cyrillic")

    def test_numbers(self):
        self.assertEqual(numbers("1,90 и 1.90, 7, 2020"), {"1.90": 2, "2020": 1})
        self.assertEqual(numbers("1,90 2020", decimals_only=True), {"1.90": 1})

    def test_stamp(self):
        self.assertTrue(is_stamp("<tr><td>Изм.</td><td>Подп.</td><td>Дата</td></tr>"))
        self.assertFalse(is_stamp("<tr><td>Плотность</td></tr>"))

    def test_reading_order(self):
        lines = [(0.6, 0.101, 0.02, 0.5, "b"), (0.2, 0.1, 0.02, 0.1, "a"),
                 (0.2, 0.2, 0.02, 0.1, "c")]
        self.assertEqual([ln[4] for ln in reading_order(lines)], ["a", "b", "c"])

    def test_rotated_page_words_in_display_coords(self):
        doc = fitz.open()
        page = doc.new_page(width=W, height=H)
        page.insert_text((50, 100), "Corner")
        page.set_rotation(90)
        pg = Page(page, FakeOCR([]), 72)
        (x, y, *_), = pg.words
        self.assertGreater(x, 0.8)   # unrotated top-left lands top-right when shown
        self.assertLess(y, 0.2)
        doc.close()

    # --- review.md: one list of doubts ------------------------------------

    def review(self, out):
        return (out / "review.md").read_text(encoding="utf-8")

    def kinds(self, report):
        return [d["kind"] for d in report["review"]]

    def test_review_table_and_uncovered(self):
        blocks = [text_block("text", box(40, 120, 400, 160), ": 3"),
                  {"type": "table", "bbox": box(40, 200, 500, 300), "content": [
                      {"type": "table_body", "bbox": box(40, 200, 500, 300),
                       "content": "<table><tr><td>1,90</td><td>2,69</td></tr></table>"}]}]
        ocr = FakeOCR([("Номер выработки: 3", (45, 125, 300, 140)),
                       ("1,90", (50, 220, 90, 235)), ("2,70", (100, 220, 140, 235)),
                       ("Физические свойства грунта", (40, 170, 300, 185))])
        out = self.tmp / "out"
        report = convert(self.pdf, self.make_zip(blocks), out, ocr)
        self.assertEqual(self.kinds(report), ["uncovered", "table"])   # by top on the page
        md = (out / "document.md").read_text(encoding="utf-8")
        self.assertIn("Проверить таблицу", md)                      # stays in document.md
        self.assertIn("[review.md](review.md): 2 строки", md)
        review = self.review(out)
        self.assertIn("Физические свойства грунта", review)
        self.assertIn("нет в таблице: 2.70; лишние: 2.69", review)
        self.assertIn("| table | 1 |", review)                        # summary by kind
        self.assertIn("| uncovered | 1 |", review)

    def test_review_numbers_differ_and_vl_rejected(self):
        def reader(crops):
            first, second = sorted(crops)
            return {first: "Отбор: 1,28 Масштаб", second: "бүс сурсөн хөлс"}

        ocr = self.vl_ocr()
        out = self.tmp / "out"
        z = self.make_zip(self.vl_blocks())
        cache = {}
        (texts,) = read_blocks([(self.pdf, z, cache)], reader, ocr)
        report = convert(self.pdf, z, out, ocr, block_text=texts, lines_cache=cache)
        self.assertEqual(self.kinds(report), ["numbers_differ", "vl_rejected"])
        differ, rejected = report["review"]
        self.assertEqual(differ["readings"], {"PaddleOCR-VL": "Отбор: 1,28 Масштаб",
                                              "RapidOCR": "Отбор: 1,20 Масштаб"})
        self.assertIn("1.28", differ["reason"])
        self.assertIn("1.20", differ["reason"])
        self.assertEqual(rejected["readings"]["PaddleOCR-VL"], "бүс сурсөн хөлс")
        self.assertIn("чужие буквы", rejected["reason"])
        review = self.review(out)
        self.assertIn("PaddleOCR-VL: «Отбор: 1,28 Масштаб»", review)
        self.assertIn("бүс сурсөн хөлс", review)

    def test_review_requisites_on_scan_only(self):
        blocks = [text_block("text", box(40, 45, 400, 66), "ИНН 7707083893"),   # text layer
                  text_block("text", box(40, 120, 400, 160), ": 3"),
                  {"type": "table", "bbox": box(40, 400, 500, 440), "content": [
                      {"type": "table_body", "bbox": box(40, 400, 500, 440),
                       "content": "<table><tr><td>р/с</td>"
                                  "<td>40702810900000001234</td></tr></table>"}]}]
        doc = fitz.open(self.pdf)
        doc[0].insert_text((50, 60), "ИНН 7707083893", fontname="helv")
        doc.saveIncr()
        doc.close()
        ocr = FakeOCR([("ИНН 500100732259 КПП 773601001 БИК 044525225", (45, 125, 390, 140)),
                       ("40702810900000001234", (50, 410, 300, 425))])
        out = self.tmp / "out"
        report = convert(self.pdf, self.make_zip(blocks), out, ocr)
        self.assertEqual(self.kinds(report), ["requisite", "requisite"])
        first, second = report["review"]
        self.assertIn("ИНН 500100732259", first["reason"])
        self.assertIn("КПП 773601001", first["reason"])
        self.assertIn("БИК 044525225", first["reason"])
        self.assertIn("сверить по PDF", first["reason"])
        self.assertIn("счёт 40702810900000001234", second["reason"])
        self.assertNotIn("7707083893", first["reason"])             # text layer is exact

    def test_requisites(self):
        self.assertEqual(requisites("ИНН 7707083893, ОГРН 1027700132195"),
                         ["ИНН 7707083893", "ОГРН 1027700132195"])
        self.assertEqual(requisites("ОГРНИП 304500116000157 ИНН 500100732259"),
                         ["ОГРНИП 304500116000157", "ИНН 500100732259"])
        self.assertEqual(requisites("БИК 044525225 КПП 773601001"),
                         ["БИК 044525225", "КПП 773601001"])
        self.assertEqual(requisites("к/с 30101810400000000225"), ["счёт 30101810400000000225"])
        self.assertEqual(requisites("ρ = 1,90; 2020 г.; 12345678; 1234567890,5"), [])

    def test_requisites_false_positives(self):
        for text in ("Сумма 125000000 руб.", "Протокол № 202606021", "тел. 4951234567",
                     "ОКПО 0012345678", "отметка 123456789.", "ИНН 7707083894",
                     "ОГРН 1027700132196", "р/с 4070 2810 9000 0000 1234", "ИНН 7707 083894",
                     "номер 40702810900000001234"):
            self.assertEqual(requisites(text), [], text)

    def test_requisites_by_label_and_key(self):
        self.assertEqual(requisites("KПП 773601001"), ["КПП 773601001"])      # Latin K from OCR
        self.assertEqual(requisites("ИHH/KПП 7707083893/773601001"),
                         ["ИНН 7707083893", "КПП 773601001"])
        self.assertEqual(requisites("КПП 041001001"), ["КПП 041001001"])      # label beats 04
        self.assertEqual(requisites("Р/сч. 40702810900000001234"), ["счёт 40702810900000001234"])
        self.assertEqual(requisites("БИК 044525225 40702810300000001234"),   # key with the БИК
                         ["БИК 044525225", "счёт 40702810300000001234"])
        self.assertEqual(requisites("БИК 044525225 40702810900000001234"), ["БИК 044525225"])

    def test_misread_requisites_need_label(self):
        self.assertEqual(misread_requisites("ИНН 7707083894"), ["ИНН 7707083894"])
        self.assertEqual(misread_requisites("OГPH 1027700132196"), ["ОГРН 1027700132196"])  # Latin
        self.assertEqual(misread_requisites("ОГРНИП 304500116000158"), ["ОГРНИП 304500116000158"])
        self.assertEqual(misread_requisites("ИНН/КПП 7707083894/773601001"), ["ИНН 7707083894"])
        for text in ("ИНН 7707083893", "номер 7707083894", "ОГРН 7707083894", "ИНН 1027700132196"):
            self.assertEqual(misread_requisites(text), [], text)

    def test_review_misread_requisite_with_label(self):
        ocr = FakeOCR([("ООО Ромашка ИНН 7707083894", (40, 170, 300, 185)),
                       ("номер 7707083895", (40, 300, 300, 315))])
        out = self.tmp / "out"
        report = convert(self.pdf, self.make_zip([]), out, ocr)
        rows = [d for d in report["review"] if "requisite" in d["kind"]]
        (row,) = rows
        self.assertIn("ИНН 7707083894: контрольная цифра не сходится — вероятно, ошибка чтения, "
                      "сверить по PDF", row["reason"])
        self.assertNotIn("7707083895", " ".join(d["reason"] for d in report["review"]))

    def test_rows_ru(self):
        self.assertEqual([rows_ru(n) for n in (0, 1, 2, 4, 5, 11, 12, 21, 22, 25)],
                         ["0 строк", "1 строка", "2 строки", "4 строки", "5 строк", "11 строк",
                          "12 строк", "21 строка", "22 строки", "25 строк"])

    def test_review_one_row_per_block(self):
        def reader(crops):
            first, second = sorted(crops)
            return {first: "Отбор: 1,28 Масштаб ИНН 7707083893", second: "бүс сурсөн хөлс"}

        ocr = FakeOCR([("Номер выработки: 3,15", (45, 125, 300, 140), 0.97),
                       ("Отбор: 1,20 Масштаб", (45, 405, 300, 420), 0.62),
                       ("ОГРН 1027700132195", (45, 505, 300, 520), 0.62)])
        out = self.tmp / "out"
        z = self.make_zip(self.vl_blocks())
        cache = {}
        (texts,) = read_blocks([(self.pdf, z, cache)], reader, ocr)
        report = convert(self.pdf, z, out, ocr, block_text=texts, lines_cache=cache)
        self.assertEqual(self.kinds(report), ["numbers_differ, requisite", "vl_rejected, requisite"])
        differ, rejected = report["review"]
        self.assertIn("1.28", differ["reason"])
        self.assertIn("ИНН 7707083893", differ["reason"])         # found in PaddleOCR-VL only
        self.assertIn("ОГРН 1027700132195", rejected["reason"])    # found in RapidOCR
        self.assertEqual(set(rejected["readings"]), {"PaddleOCR-VL", "RapidOCR"})
        review = self.review(out)
        self.assertIn("| numbers_differ | 1 |", review)
        self.assertIn("| requisite | 2 |", review)

    def test_uncovered_scan_text_requisites_and_box(self):
        ocr = FakeOCR([("ООО Ромашка ИНН 7707083893", (40, 170, 300, 185))])   # in no block
        out = self.tmp / "out"
        report = convert(self.pdf, self.make_zip([]), out, ocr)
        (row,) = report["review"]
        self.assertEqual(row["kind"], "uncovered, requisite")
        self.assertIn("ИНН 7707083893", row["reason"])
        for got, want in zip(row["bbox"], box(40, 170, 300, 185)):   # word edges, not centres
            self.assertAlmostEqual(got, want, places=2)

    def test_uncovered_native_words_box(self):
        doc = fitz.open()
        doc.new_page(width=W, height=H).insert_text((50, 60), "Native heading 1.25 " * 5)
        doc.save(self.pdf)
        doc.close()
        out = self.tmp / "out"
        report = convert(self.pdf, self.make_zip([]), out, FakeOCR([]))
        (row,) = [d for d in report["review"] if d["kind"].startswith("uncovered")]
        x0, y0, x1, y1 = row["bbox"]
        self.assertLess(x1 - x0, 0.95)
        self.assertGreater(x1 - x0, 0.5)                  # first to last word edge, not centres
        self.assertGreater(y1 - y0, 0.005)

    def native_pdf(self, *lines):
        """A text-layer-only page: (x, y, text) per inserted line."""
        doc = fitz.open()
        page = doc.new_page(width=W, height=H)
        for x, y, text in lines:
            page.insert_text((x, y), text)
        doc.save(self.pdf)
        doc.close()

    def zero_table(self):
        return [{"type": "table", "bbox": box(40, 200, 500, 300), "content": [
            {"type": "table_body", "bbox": box(40, 200, 500, 300),
             "content": "<table><tr><td>000</td><td>0,00</td></tr></table>"}]}]

    def test_zero_only_table_without_reference_numbers_is_no_doubt(self):
        self.native_pdf((50, 230, "Elevation"))                         # no numbers in the box
        report = convert(self.pdf, self.make_zip(self.zero_table()), self.tmp / "out", FakeOCR([]))
        self.assertEqual(report["table_checks"][0]["reference"], "native")
        self.assertEqual(self.kinds(report), [])

    def test_zero_only_table_on_scan_is_a_doubt(self):
        ocr = FakeOCR([("Отметка", (50, 220, 120, 235))])               # OCR may have lost them
        report = convert(self.pdf, self.make_zip(self.zero_table()), self.tmp / "out", ocr)
        self.assertEqual(self.kinds(report), ["table"])

    def test_zero_only_extra_with_reference_numbers_is_a_doubt(self):
        blocks = [{"type": "table", "bbox": box(40, 200, 500, 300), "content": [
            {"type": "table_body", "bbox": box(40, 200, 500, 300),
             "content": "<table><tr><td>1,90</td><td>0,00</td></tr></table>"}]}]
        ocr = FakeOCR([("1,90", (50, 220, 90, 235))])
        report = convert(self.pdf, self.make_zip(blocks), self.tmp / "out", ocr)
        self.assertEqual(self.kinds(report), ["table"])

    def test_lone_page_number_is_not_uncovered(self):
        ocr = FakeOCR([("- 1 -", (290, 760, 310, 775))])                 # page 1, in no block
        report = convert(self.pdf, self.make_zip([]), self.tmp / "out", ocr)
        self.assertEqual(report["review"], [])
        self.assertEqual(report["uncovered"], [])

    def test_lone_page_number_on_text_layer_is_not_uncovered(self):
        self.native_pdf((290, 770, "- 1 -"))                            # three words: "-", "1", "-"
        report = convert(self.pdf, self.make_zip([]), self.tmp / "out", FakeOCR([]))
        self.assertEqual(report["review"], [])
        self.assertEqual(report["uncovered"], [])

    def test_lone_other_number_is_uncovered(self):
        ocr = FakeOCR([("7", (290, 760, 310, 775))])
        report = convert(self.pdf, self.make_zip([]), self.tmp / "out", ocr)
        self.assertEqual(self.kinds(report), ["uncovered"])

    def test_review_empty(self):
        blocks = [text_block("text", box(40, 45, 300, 66), "Native heading 1.25")]
        doc = fitz.open()
        doc.new_page(width=W, height=H).insert_text((50, 60), "Native heading 1.25")
        doc.save(self.pdf)
        doc.close()
        out = self.tmp / "out"
        report = convert(self.pdf, self.make_zip(blocks), out, FakeOCR([]))
        self.assertEqual(report["review"], [])
        self.assertIn("Сомнений нет", self.review(out))
        self.assertIn("[review.md](review.md): 0 строк", (out / "document.md").read_text(encoding="utf-8"))

    def test_review_ordered_by_page_then_top(self):
        doc = fitz.open()
        for _ in range(2):
            pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 50, 50), False)
            pix.clear_with(255)
            doc.new_page(width=W, height=H).insert_image(fitz.Rect(0, 0, W, H), pixmap=pix)
        doc.save(self.pdf)
        doc.close()
        page = [text_block("text", box(40, 400, 400, 440), ": 3")]
        ocr = FakeOCR([("ИНН 7707083893", (45, 405, 300, 420)),
                       ("Шапка протокола", (40, 100, 300, 115))])       # in no block
        out = self.tmp / "out"
        report = convert(self.pdf, self.make_zip(page, page), out, ocr)
        self.assertEqual([(d["page"], d["kind"]) for d in report["review"]],
                         [(1, "uncovered"), (1, "requisite"), (2, "uncovered"), (2, "requisite")])
        review = self.review(out)
        self.assertLess(review.index("\n| 1 |"), review.index("\n| 2 |"))

    # --- the parse as a function: real names, server calls replaced ---------

    def rentgen_files(self, *names):
        """The test PDF as in/f0.pdf, in/f1.pdf… paired with their real names."""
        files = []
        for i, name in enumerate(names):
            path = self.tmp / "in" / f"f{i}{Path(name).suffix}"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(self.pdf.read_bytes())
            files.append((path, name))
        return files

    def test_rentgen_outputs_carry_real_name_not_path_name(self):
        """The service keeps a file as f0.pdf; its outputs get the customer's name."""
        (path, name), = self.rentgen_files("отчёт.pdf")
        seen = []

        def parse(paths):
            seen.append(paths)
            return [self.make_zip(self.vl_blocks())]

        def read(crops):
            first, second = sorted(crops)
            return {first: "Отбор: 1,28 Масштаб", second: "Срез"}

        out = self.tmp / "out"
        # «f0» all through the digest: the last check looks for «f0.pdf», not a bare «f0»
        with mock.patch.object(core, "sha256", return_value="f0" * 32):
            (report,) = list(core.rentgen([(path, name)], out, parse, read, self.vl_ocr()))
        folder = out / "отчёт"
        md = (folder / "document.md").read_text(encoding="utf-8")
        review = self.review(folder)
        saved = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(seen, [[path]])                    # parse gets the paths on disk
        self.assertFalse((out / "f0").exists())             # folder by the real name
        self.assertIn("Отбор: 1,28 Масштаб", md)            # PaddleOCR-VL's reading is used
        self.assertTrue(md.startswith("# отчёт.pdf\n"), md)
        self.assertIn("Источник: `отчёт.pdf`", md)
        self.assertIn("Проверить по PDF: отчёт.pdf", review)
        self.assertEqual(saved["source"], "отчёт.pdf")
        self.assertEqual(saved["sha256"], "f0" * 32)        # the digest is in report.json …
        self.assertIn("sha256 `" + "f0" * 8 + "…", md)      # … and its first 16 signs in document.md
        for text in (md, review, json.dumps(saved, ensure_ascii=False)):
            self.assertNotIn("f0.pdf", text)                # the name on disk stays out of all three
        self.assertEqual({k: report[k] for k in saved}, saved)  # the saved report, plus step times

    def test_rentgen_one_parse_and_one_read_for_all_files(self):
        files = self.rentgen_files("отчёт.pdf", "смета.pdf")
        calls, now = [], [100.0]
        late = [text_block("text", box(40, 600, 400, 640), ": 9")]    # no RapidOCR line: unsure
        zips = [self.make_zip(self.vl_blocks(), name="a.zip"),
                self.make_zip(late, name="b.zip")]  # before the clock stands still

        def parse(paths):
            calls.append(list(paths))
            now[0] += 5                    # MinerU: one batch for all files
            return zips

        def read(crops):
            calls.append(sorted(crops))
            now[0] += 2.4                  # PaddleOCR-VL: one call for all crops
            return {k: "Прочтено" for k in crops}

        out = self.tmp / "out"
        with mock.patch("time.time", lambda: now[0]):
            reports = list(core.rentgen(files, out, parse, read, self.vl_ocr()))
        (f0, _), (f1, _) = files
        self.assertEqual(calls[0], [f0, f1])                            # one parse, disk paths
        self.assertEqual([k[:2] for k in calls[1]], ["0_", "0_", "1_"])  # one read for both files
        self.assertEqual([r["source"] for r in reports], ["отчёт.pdf", "смета.pdf"])  # files' order
        self.assertEqual((reports[0]["counts"]["mineru"], "mineru" in reports[1]["counts"]),
                         (1, False))                                    # each file gets its own zip
        self.assertIn("\n\nПрочтено\n", (out / "смета" / "document.md").read_text(
            encoding="utf-8"))                                          # read's answer lands in its file
        self.assertEqual([(r["mineru_s"], r["blocks_s"], r["merge_s"]) for r in reports],
                         [(5, 2, 0), (5, 2, 0)])     # parse and read are timed once for all files
        for name in ("отчёт", "смета"):
            self.assertTrue((out / name / "document.md").exists(), name)

    def test_rentgen_without_reader_rapidocr_only(self):
        (path, name), = self.rentgen_files("отчёт.pdf")
        out = self.tmp / "out"
        with mock.patch.object(core, "read_blocks") as blocks:
            (report,) = list(core.rentgen([(path, name)], out,
                                          lambda paths: [self.make_zip(self.vl_blocks())], None,
                                          self.vl_ocr()))
        md = (out / "отчёт" / "document.md").read_text(encoding="utf-8")
        blocks.assert_not_called()                          # PaddleOCR-VL is asked nothing
        self.assertIn("Отбор: 1,20 Масштаб", md)             # unsure block: RapidOCR text stays
        self.assertIn("RapidOCR для", md)
        self.assertNotIn("PaddleOCR-VL", md)
        self.assertEqual(report["blocks_s"], 0)

    def test_rentgen_reader_failure_rapidocr_text_stays(self):
        def read(crops):
            raise RuntimeError("server down")

        (path, name), = self.rentgen_files("отчёт.pdf")
        out = self.tmp / "out"
        with mock.patch("sys.stderr") as err:
            (report,) = list(core.rentgen([(path, name)], out,
                                          lambda paths: [self.make_zip(self.vl_blocks())], read,
                                          self.vl_ocr()))
        md = (out / "отчёт" / "document.md").read_text(encoding="utf-8")
        self.assertIn("Отбор: 1,20 Масштаб", md)
        self.assertIn("RapidOCR для", md)
        self.assertIn("WARNING: block OCR failed, RapidOCR text stays",
                      "".join(c.args[0] for c in err.write.call_args_list))
        self.assertEqual(report["source"], "отчёт.pdf")

    def test_rentgen_office_outputs_carry_real_name(self):
        """An office file is not opened here, only hashed: the name is what goes to the texts."""
        (path, name), = self.rentgen_files("договор.doc")
        z = self.make_zip([{"type": "text", "content": [{"type": "text", "content": "Пункт 1"}]}])
        out = self.tmp / "out"
        (report,) = list(core.rentgen([(path, name)], out, lambda paths: [z], None, FakeOCR([])))
        folder = out / "договор"
        md = (folder / "document.md").read_text(encoding="utf-8")
        self.assertTrue(md.startswith("# договор.doc\n"), md)
        self.assertIn("Источник: `договор.doc`, sha256", md)
        self.assertIn("Проверить по файлу: договор.doc", self.review(folder))
        self.assertEqual(report["source"], "договор.doc")

    def test_rentgen_first_report_out_when_second_file_fails(self):
        """Each report is handed over right after its own convert: when the second file
        fails, the first one is already out."""
        files = self.rentgen_files("отчёт.pdf", "смета.pdf")
        zips = [self.make_zip(self.vl_blocks(), name="a.zip"),
                self.make_zip(self.vl_blocks(), self.vl_blocks(), name="b.zip")]  # 2 pages, the PDF: 1
        out = self.tmp / "out"
        reports = core.rentgen(files, out, lambda paths: zips, None, self.vl_ocr())
        first = next(reports)                        # out before the second file is converted
        self.assertEqual(first["source"], "отчёт.pdf")
        self.assertFalse((out / "смета").exists())
        with self.assertRaises(RuntimeError):        # the second file's convert fails
            next(reports)
        self.assertTrue((out / "отчёт" / "document.md").exists())  # the first one is complete

    def test_rentgen_wrong_zip_count_is_an_error(self):
        """zip() would silently drop the files past the zips: both counts go to the error."""
        files = self.rentgen_files("отчёт.pdf", "смета.pdf")
        z = self.make_zip(self.vl_blocks())
        for zips in ([z], [z] * 3):
            with self.subTest(zips=len(zips)):
                with self.assertRaises(RuntimeError) as err:
                    list(core.rentgen(files, self.tmp / "out", lambda paths: zips, None,
                                      self.vl_ocr()))
                self.assertIn(f"{len(zips)} MinerU zip(s) for {len(files)} file(s)",
                              str(err.exception))
        self.assertFalse((self.tmp / "out").exists())     # nothing is converted on a wrong count


if __name__ == "__main__":
    unittest.main()


class CropPngTests(unittest.TestCase):
    def _page(self, rotate):
        doc = fitz.open()
        page = doc.new_page(width=842, height=595)
        page.draw_rect(fitz.Rect(40, 30, 140, 80), color=(0, 0, 0), fill=(0, 0, 0))  # black mark, unrotated coords
        page.set_rotation(rotate)
        return doc, page

    def _dark(self, png):
        pix = fitz.Pixmap(png)
        s = pix.samples
        n = pix.n
        dark = sum(1 for i in range(0, len(s), n) if s[i] < 100)
        return pix.width, pix.height, dark / (pix.width * pix.height)

    def test_crop_hits_the_mark_on_every_rotation(self):
        for rotate in (0, 90, 180, 270):
            with self.subTest(rotate=rotate):
                doc, page = self._page(rotate)
                vis = fitz.Rect(40, 30, 140, 80) * page.rotation_matrix  # where the mark is shown
                w, h = page.rect.width, page.rect.height
                bbox = [vis.x0 / w, vis.y0 / h, vis.x1 / w, vis.y1 / h]
                cw, ch, dark = self._dark(core.crop_png(page, bbox, 72, pad=0))
                self.assertGreater(dark, 0.95)  # the cut is the mark, not another place
                self.assertEqual((cw, ch), (round(vis.width), round(vis.height)))
                doc.close()

    def test_crop_at_page_edge_does_not_fail(self):
        for rotate in (0, 90, 180, 270):
            with self.subTest(rotate=rotate):
                doc, page = self._page(rotate)
                png = core.crop_png(page, [0.536, 0.925, 0.895, 0.981], 240)
                self.assertTrue(png.startswith(b"\x89PNG"))
                doc.close()

    def test_crop_outside_page_is_none(self):
        doc, page = self._page(90)
        self.assertIsNone(core.crop_png(page, [1.2, 1.2, 1.4, 1.4], 72, pad=0))
        doc.close()


class RemoteParseTests(unittest.TestCase):
    def test_upload_keeps_extension(self):
        """mineru-kit tells the format by the extension: f1.docx, not f1.pdf."""
        work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, work, ignore_errors=True)
        commands = []

        def fake_run(cmd, **kw):
            commands.append(cmd)
            if cmd[0] == "scp" and cmd[-1] == "out":
                for name in ("f0", "f1"):
                    (work / "out" / name).mkdir(parents=True)
                    (work / "out" / name / f"{name}.zip").write_bytes(b"zip")
            return ""

        sources = [work / "a.JPG", work / "b.docx"]
        for p in sources:
            p.write_bytes(b"data")
        with mock.patch.object(core, "run", fake_run):
            zips = core.remote_parse(sources, "host", "advanced", 0, work)
        upload = next(c for c in commands if c[0] == "scp" and c[-1].endswith("/in/"))
        self.assertEqual(upload[2:4], ["f0.jpg", "f1.docx"])
        self.assertEqual([z.name for z in zips], ["f0.zip", "f1.zip"])
        self.assertTrue(any("rm -rf" in c[-1] for c in commands))   # job removed from server

    def test_mineru_tier_office_only_batch_uses_flash(self):
        """MinerU accepts office files only at flash; a mixed batch keeps the chosen tier."""
        self.assertEqual(core.mineru_tier([Path("a.docx"), Path("b.XLSX")], "advanced"), "flash")
        self.assertEqual(core.mineru_tier([Path("a.docx"), Path("b.pdf")], "advanced"), "advanced")
        self.assertEqual(core.mineru_tier([Path("a.pdf")], "basic"), "basic")

    def test_remote_parse_office_only_sends_flash(self):
        work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, work, ignore_errors=True)
        commands = []

        def fake_run(cmd, **kw):
            commands.append(cmd)
            if cmd[0] == "scp" and cmd[-1] == "out":
                (work / "out" / "f0").mkdir(parents=True)
                (work / "out" / "f0" / "f0.zip").write_bytes(b"zip")
            return ""

        source = work / "a.docx"
        source.write_bytes(b"data")
        with mock.patch.object(core, "run", fake_run):
            core.remote_parse([source], "host", "advanced", 0, work)
        parse = next(c[-1] for c in commands if "mineru-kit parse" in c[-1])
        self.assertIn("--tier flash", parse)


def office_zip(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


WORD = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
SHEET = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
RELS = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'


def para(text, page_break=False):
    mark = "<w:lastRenderedPageBreak/>" if page_break else ""
    return f"<w:p><w:r>{mark}<w:t>{text}</w:t></w:r></w:p>"


class OtherInputTests(unittest.TestCase):
    """Pictures and office files: MinerU answer saved as a zip, fake OCR, no server."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def mineru(self, pages, suffix, images=None):
        mj = {"metadata": {"file_suffix": suffix, "producer": {"name": "mineru", "version": "4.3.0"}},
              "extensions": {"mineru": {"tier": "flash"}},
              "pages": [{"page_idx": i, "blocks": b} for i, b in enumerate(pages)]}
        return office_zip(self.tmp / f"{suffix}.zip", {"middle_json.json": json.dumps(mj), **(images or {})})

    def read(self, out):
        md = (out / "document.md").read_text(encoding="utf-8")
        recs = [json.loads(line) for line in
                (out / "blocks.jsonl").read_text(encoding="utf-8").splitlines()]
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        return md, recs, report

    @staticmethod
    def jpg(w=60, h=80):
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, w, h), False)
        pix.clear_with(255)
        return pix.tobytes("jpg")

    def test_picture_input(self):
        src = self.tmp / "plan.jpg"
        src.write_bytes(self.jpg())
        z = self.mineru([[text_block("text", box(40, 120, 400, 160), ": 3")]], "pdf")
        ocr = FakeOCR([("Номер помещения 3", (45, 125, 300, 140))])
        out = self.tmp / "out"
        convert(src, z, out, ocr)
        md, recs, report = self.read(out)
        self.assertIn("<!-- стр. 1 -->", md)
        self.assertIn("Номер помещения 3", md)
        self.assertEqual([r["source"] for r in recs], ["ocr"])
        self.assertEqual(report["pages"], 1)
        self.assertTrue((out / "review.md").exists())

    def test_docx_input(self):
        body = (para("Первый пункт договора") + para("Второй лист начинается здесь", True)
                + "<w:tbl><w:tr><w:tc>" + para("Цена 1 250,50") + "</w:tc></w:tr></w:tbl>"
                + para("Третий лист", True))
        src = office_zip(self.tmp / "contract.docx", {
            "word/document.xml": f"<w:document {WORD}><w:body>{body}</w:body></w:document>"})
        blocks = [
            {"type": "text", "content": [{"type": "text", "content": "Первый пункт договора"}]},
            {"type": "paragraph_title", "level": 1,
             "content": [{"type": "text", "content": "Второй лист начинается здесь"}]},
            {"type": "table", "content": [{"type": "table_body",
                                           "content": "<table><tr><td>Цена 1 250,50</td></tr></table>"}]},
            {"type": "list", "content": [{"type": "text", "content": [
                {"type": "text", "content": "1. Технический паспорт"}]}]},
            {"type": "image", "content": [{"type": "image_body", "content": "",
                                           "image_path": "images/page_0_image_5.jpg"}]},
            {"type": "text", "content": [{"type": "text", "content": "Третий лист"}]},
        ]
        z = self.mineru([blocks], "docx", {"images/page_0_image_5.jpg": self.jpg()})
        ocr = FakeOCR([("ИНН 7707083893", (10, 10, 300, 40), 0.6)])
        out = self.tmp / "out"
        convert(src, z, out, ocr)
        md, recs, report = self.read(out)
        body_md = md[md.index("<!-- стр. 1 -->"):]
        order = ["<!-- стр. 1 -->", "Первый пункт договора", "<!-- стр. 2 -->",
                 "## Второй лист начинается здесь", "<td>Цена 1 250,50</td>",
                 "- 1. Технический паспорт", "![рисунок](images/page_0_image_5.jpg)",
                 "> **Текст на рисунке (RapidOCR):** ИНН 7707083893", "<!-- стр. 3 -->",
                 "Третий лист"]
        self.assertEqual([body_md.index(s) for s in order],
                         sorted(body_md.index(s) for s in order))
        self.assertTrue((out / "images" / "page_0_image_5.jpg").exists())
        self.assertEqual(report["pages"], 3)
        picture = [r for r in recs if r["source"] == "ocr"]
        self.assertEqual(picture[0]["page"], 2)
        (row,) = report["review"]
        self.assertEqual((row["page"], row["where"], row["kind"]),
                         (2, "рисунок images/page_0_image_5.jpg", "picture, requisite"))
        review = (out / "review.md").read_text(encoding="utf-8")
        self.assertIn("| 2 | рисунок images/page_0_image_5.jpg | picture, requisite |", review)

    def test_word_pages_next_block_not_inside_previous(self):
        body = (para("Вступление") + para("Состав работ: Приложение 1, таблица")
                + para("Приложение 1", True))
        word = core.WordPages(core.ET.fromstring(
            f"<w:document {WORD}><w:body>{body}</w:body></w:document>"))
        self.assertEqual([word.page_of(t) for t in ("Вступление", "Состав работ: Приложение 1, "
                                                    "таблица", "Приложение 1", "1. Без текста")],
                         [1, 1, 2, 2])

    def test_docx_without_page_marks_by_section(self):
        src = office_zip(self.tmp / "memo.docx", {
            "word/document.xml": f"<w:document {WORD}><w:body>{para('Текст')}</w:body></w:document>"})
        z = self.mineru([[text_block("text", None, "Текст")], [text_block("text", None, "Ещё")]],
                        "docx")
        out = self.tmp / "out"
        convert(src, z, out, FakeOCR([]))
        md, _, report = self.read(out)
        self.assertIn("<!-- раздел 1 -->", md)
        self.assertIn("<!-- раздел 2 -->", md)
        self.assertEqual(report["pages"], 2)

    def test_doc_and_xls_inputs(self):
        for suffix, mark in (("doc", "<!-- раздел 1 -->"), ("xls", "<!-- лист 1 -->")):
            src = self.tmp / f"old.{suffix}"
            src.write_bytes(b"\xd0\xcf\x11\xe0 not parsed here")
            z = self.mineru([[text_block("text", None, "Старый формат 12,5")]], suffix)
            out = self.tmp / suffix
            report = convert(src, z, out, FakeOCR([]))
            md = (out / "document.md").read_text(encoding="utf-8")
            self.assertIn(mark, md)
            self.assertIn("Старый формат 12,5", md)
            self.assertEqual(report["review"], [])

    def xlsx(self):
        sheet = ('<sheetData><row r="1">'
                 '<c r="A1" t="s"><v>0</v></c><c r="B1"><v>12345.678</v></c>'
                 '<c r="C1"><f>B1*2</f></c><c r="D1"><v>0.15</v></c><c r="E1"><v>777</v></c>'
                 '<c r="F1" s="1"><v>45000</v></c></row></sheetData>')
        return office_zip(self.tmp / "smeta.xlsx", {
            "xl/workbook.xml": f'<workbook {SHEET} {RELS}><sheets>'
                               '<sheet name="Смета" sheetId="1" r:id="rId1"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels":
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Target="worksheets/sheet1.xml" Type="worksheet"/>'
                '</Relationships>',
            "xl/sharedStrings.xml": f"<sst {SHEET}><si><t>Итого по главе 12</t></si></sst>",
            "xl/styles.xml": f'<styleSheet {SHEET}><cellXfs count="2"><xf numFmtId="0"/>'
                             '<xf numFmtId="14"/></cellXfs></styleSheet>',
            "xl/worksheets/sheet1.xml": f"<worksheet {SHEET}>{sheet}</worksheet>"})

    def test_xlsx_checked_against_file(self):
        table = ("<table><tr><td>Итого по главе 12</td><td>12,345.68</td><td></td>"
                 "<td>15%</td><td>15.03.2023</td><td>999</td></tr></table>")
        z = self.mineru([[{"type": "table", "content": [{"type": "table_body", "content": table}]}]],
                        "xlsx")
        out = self.tmp / "out"
        report = convert(self.xlsx(), z, out, FakeOCR([]))
        md = (out / "document.md").read_text(encoding="utf-8")
        self.assertIn("<!-- лист 1 -->", md)
        self.assertIn("<td>12,345.68</td>", md)
        (row,) = report["review"]
        self.assertEqual((row["page"], row["where"], row["kind"]), (1, "лист «Смета»", "xlsx"))
        self.assertIn("нет в выводе MinerU: 777; лишние: 999", row["reason"])
        self.assertIn("формулы без сохранённого значения: 1 (C1)", row["reason"])
        self.assertEqual(report["table_checks"][0]["missing"], ["777"])

    def test_xlsx_all_numbers_match(self):
        table = ("<table><tr><td>Итого по главе 12</td><td>12,345.68</td><td>30</td>"
                 "<td>15.00%</td><td>777</td></tr></table>")
        z = self.mineru([[{"type": "table", "content": [{"type": "table_body", "content": table}]}]],
                        "xlsx")
        src = self.xlsx()
        with zipfile.ZipFile(src) as f:
            files = {n: f.read(n) for n in f.namelist()}
        files["xl/worksheets/sheet1.xml"] = files["xl/worksheets/sheet1.xml"].replace(
            b"<f>B1*2</f>", b"<f>15*2</f><v>30</v>")
        report = convert(office_zip(self.tmp / "ok.xlsx", files), z, self.tmp / "out", FakeOCR([]))
        self.assertEqual(report["review"], [])

    def test_review_md_office_names_places(self):
        z = self.mineru([[{"type": "table", "content": [{"type": "table_body",
                                                         "content": "<td>999</td>"}]}]], "xlsx")
        out = self.tmp / "out"
        convert(self.xlsx(), z, out, FakeOCR([]))
        review = (out / "review.md").read_text(encoding="utf-8")
        self.assertIn("`<!-- лист N -->`", review)
        self.assertNotIn("рамка", review)
        self.assertIn("| Лист | Где | Вид |", review)
        self.assertIn("| 1 | лист «Смета» | xlsx |", review)

    def test_sheet_diff_rounded_by_format(self):
        self.assertEqual(core.sheet_diff([3.7], [], "<td>4</td>"), ([], []))
        self.assertEqual(core.sheet_diff([0.05], [], "<td>5%</td>"), ([], []))
        self.assertEqual(core.sheet_diff([3.7], [], "<td>5</td>"), (["3.7"], []))
        self.assertEqual(core.sheet_diff([1.5e10], [], "1.50E+10"), ([], []))
        self.assertEqual(core.sheet_diff([2.5e-5], [], "2.5E-05 и 7"), ([], []))
        self.assertEqual(core.excel_numbers("1.50E+10"), [(1.5e10, -8)])

    def broken_xlsx(self, name, change):
        with zipfile.ZipFile(self.xlsx()) as f:
            files = {n: f.read(n) for n in f.namelist()}
        change(files)
        return office_zip(self.tmp / f"{name}.xlsx", files)

    def assert_not_checked(self, src, words):
        z = self.mineru([[text_block("text", None, "Смета 777")]], "xlsx")
        with mock.patch("sys.stderr") as err:
            report = convert(src, z, self.tmp / "out" / src.stem, FakeOCR([]))
        (row,) = report["review"]
        self.assertEqual((row["where"], row["kind"]), ("книга", "xlsx"))
        self.assertIn("сверка с файлом не сделана", row["reason"])
        self.assertIn(words, row["reason"])
        self.assertTrue(err.write.called)  # the failure is in the log too

    def test_xlsx_broken_file_is_a_review_row(self):
        sheet = "xl/worksheets/sheet1.xml"
        cases = {
            "no_book": (lambda f: f.pop("xl/workbook.xml"), "xl/workbook.xml"),
            "no_rels": (lambda f: f.pop("xl/_rels/workbook.xml.rels"), "workbook.xml.rels"),
            "no_sheet": (lambda f: f.pop(sheet), sheet),
            "bad_string": (lambda f: f.update({sheet: f[sheet].replace(
                b'<v>0</v>', b'<v>5</v>')}), "IndexError"),
            "bad_number": (lambda f: f.update({sheet: f[sheet].replace(
                b'<v>777</v>', b'<v>x7</v>')}), "ValueError"),
        }
        for name, (change, words) in cases.items():
            with self.subTest(name):
                self.assert_not_checked(self.broken_xlsx(name, change), words)
        junk = self.tmp / "junk.xlsx"
        junk.write_bytes(b"not a zip")
        self.assert_not_checked(junk, "zip")

    def test_xlsx_broken_cell_value_stays_out_of_the_log(self):
        """The log may hold no text of a document: a cell without a number is named by its
        address, and the log gets the type of the error only."""
        sheet = "xl/worksheets/sheet1.xml"
        src = self.broken_xlsx("bad_cell", lambda f: f.update({sheet: f[sheet].replace(
            b"<v>777</v>", b"<v>12abc</v>")}))
        z = self.mineru([[text_block("text", None, "Смета 777")]], "xlsx")
        with mock.patch("sys.stderr") as err:
            report = convert(src, z, self.tmp / "bad_cell", FakeOCR([]))
        log = "".join(c.args[0] for c in err.write.call_args_list)
        self.assertIn("no check against the file", log)  # the log is not empty
        self.assertNotIn("12abc", log)
        self.assertIn("OfficeFileError", log)  # the type of the error, nothing else
        (row,) = report["review"]
        self.assertIn("E1", row["reason"])  # the client's review still names the cell

    def test_office_part_too_big(self):
        with mock.patch.object(core, "PART_MAX", 100):
            self.assert_not_checked(self.xlsx(), "предел")
        with mock.patch.object(core, "BOOK_MAX", 300):
            self.assert_not_checked(self.xlsx(), "предел")
        src = office_zip(self.tmp / "big.docx", {
            "word/document.xml": f"<w:document {WORD}><w:body>{para('Текст' * 50)}</w:body></w:document>"})
        z = self.mineru([[text_block("text", None, "Текст")]], "docx")
        with mock.patch.object(core, "PART_MAX", 100), mock.patch("sys.stderr"):
            report = convert(src, z, self.tmp / "big", FakeOCR([]))
        (row,) = report["review"]
        self.assertEqual((row["where"], row["kind"]), ("файл", "office"))
        self.assertIn("предел", row["reason"])

    def test_excel_numbers(self):
        self.assertEqual(core.excel_numbers("12,345.67 и 1,234,567; 15% 7 0.5 15.03.2023 10:45"),
                         [(12345.67, 2), (1234567.0, 0), (15.0, 0), (0.5, 1)])

    def test_picture_pixmap_from_svg(self):
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 8, 6), True)
        svg = self.tmp / "emf.svg"
        svg.write_text('<svg><image href="data:image/png;base64,'
                       + __import__("base64").b64encode(pix.tobytes("png")).decode()
                       + '"/></svg>', encoding="utf-8")
        got = core.picture_pixmap(svg)
        self.assertEqual((got.width, got.height, got.n, got.alpha), (8, 6, 3, 0))
        self.assertIsNone(core.picture_pixmap(self.tmp / "none.svg", b"<svg/>"))


class MainTests(unittest.TestCase):
    def test_formats(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        names = ["a.pdf", "b.JPG", "c.jpeg", "d.png", "e.webp", "f.bmp", "g.docx", "h.doc",
                 "i.xlsx", "j.xls"]
        for n in names:
            (tmp / n).write_bytes(b"x")
        (tmp / "k.txt").write_bytes(b"x")
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            core.main([str(tmp / "k.txt"), "--mineru-zip", "m.zip"])
        with mock.patch.object(core, "OCR"), \
                mock.patch.object(core, "convert", return_value={
                    "pages": 1, "counts": {}, "table_checks": [], "uncovered": [],
                    "review": []}) as conv, mock.patch("builtins.print"):
            for n in names:
                core.main([str(tmp / n), "--mineru-zip", "m.zip", "--text-ocr", "rapidocr",
                               "--out", str(tmp / "out")])
        self.assertEqual(conv.call_count, len(names))

    def test_prints_each_file_right_after_its_convert(self):
        """As before the parse became a function: a file's line is out before the next one
        is converted, not after the whole batch."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        names = ["a.pdf", "b.pdf"]
        for n in names:
            (tmp / n).write_bytes(b"x")
        calls = []

        def convert(pdf, *args, **kw):
            calls.append(("convert", pdf.name))
            return {"pages": 1, "counts": {}, "table_checks": [], "uncovered": [], "review": []}

        def print_(line, **kw):
            calls.append(("print", json.loads(line)["source"]))

        with mock.patch.object(core, "OCR"), \
                mock.patch.object(core, "remote_parse", return_value=[tmp / "m.zip"] * 2), \
                mock.patch.object(core, "convert", convert), \
                mock.patch("builtins.print", print_):
            core.main([str(tmp / n) for n in names] + ["--host", "u@h", "--text-ocr", "rapidocr",
                                                        "--out", str(tmp / "out")])
        self.assertEqual(calls, [("convert", "a.pdf"), ("print", "a.pdf"),
                                 ("convert", "b.pdf"), ("print", "b.pdf")])


class SetupTests(unittest.TestCase):
    def test_no_host_is_a_clear_error(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        (tmp / "a.pdf").write_bytes(b"x")
        env = {k: v for k, v in os.environ.items() if k != "RENTGEN_HOST"}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch("sys.stderr") as err, \
                self.assertRaises(SystemExit):
            core.main([str(tmp / "a.pdf")])
        self.assertIn("RENTGEN_HOST", "".join(c.args[0] for c in err.write.call_args_list))

    def test_host_from_env(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        (tmp / "a.pdf").write_bytes(b"x")
        with mock.patch.dict(os.environ, {"RENTGEN_HOST": "u@h"}), \
                mock.patch.object(core, "OCR"), \
                mock.patch.object(core, "remote_parse", side_effect=RuntimeError("stop")) as rp, \
                self.assertRaises(RuntimeError):
            core.main([str(tmp / "a.pdf")])
        self.assertEqual(rp.call_args.args[1], "u@h")

    def test_model_dir(self):
        with mock.patch.dict(os.environ, {"RENTGEN_MODELS": "/m"}):
            self.assertEqual(ocr_module.model_dir(), Path("/m"))
        env = {k: v for k, v in os.environ.items() if k not in ("RENTGEN_MODELS", "XDG_CACHE_HOME")}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(ocr_module.model_dir().parts[-2:], ("docs-rentgen", "rapidocr"))

    def test_vlocr_ships_with_package(self):
        from importlib import resources
        self.assertIn(b"PaddleOCR-VL", resources.files("docs_rentgen").joinpath("vlocr.py").read_bytes())
