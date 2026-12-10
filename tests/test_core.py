"""docs-rentgen merge rules on a synthetic PDF + MinerU zip, with a fake OCR (no models, no GPU);
the command itself against a stand-in of the service on 127.0.0.1 (no network)."""
import contextlib
import hashlib
import http.server
import io
import json
import os
import re
import shutil
import socket
import struct
import tempfile
import threading
import time
import traceback
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import pymupdf as fitz

from docs_rentgen import core, ocr as ocr_module
from docs_rentgen.core import (Page, clean_vl, convert, is_stamp, numbers, read_blocks, reading_order,
                                misread_requisites, requisites, rows_ru, vl_suspect, SUSPECT_RU)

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

    def test_vl_suspect_short_latin_where_rapidocr_reads_cyrillic(self):
        # table cell fragments: under 5 letters RapidOCR still tells the script
        self.assertEqual(vl_suspect("NCTO", "исто"), "Latin where RapidOCR reads Cyrillic")
        self.assertEqual(vl_suspect("bT", "ьт"), "Latin where RapidOCR reads Cyrillic")
        self.assertIsNone(vl_suspect("Лист 5", "Лucт 5"))                   # Cyrillic answer stays

    def test_vl_suspect_odd_symbols(self):
        self.assertEqual(vl_suspect("Отчёт о раб\ufffdте", "Отчёт о ра"), "odd symbols")  # U+FFFD
        self.assertEqual(vl_suspect("Акт № 7 от \u300aX\u300b 2025", "Акт № 7 от 2025"), "odd symbols")  # CJK
        # full-width punctuation a Chinese model may put into an honest answer
        self.assertIsNone(vl_suspect("Отметка\uff1a10\uff0c5 \uff08м\uff09", "Отметка 10,5 (м)"))

    def test_vl_suspect_keeps_latin_word_rapidocr_lost(self):
        # on a bad scan RapidOCR drops «ISO», «AutoCAD»: the answer is honest
        self.assertIsNone(vl_suspect("Испытания по ГОСТ 1234-2020 и ISO 5678", "Испытания по ГОСТ 1234-2020 и 5678"))
        self.assertIsNone(vl_suspect("Чертёж выполнен в программе AutoCAD", "Чертёж выполнен в программе"))
        # RapidOCR's lookalike Cyrillic «GМТ» is the same word
        self.assertIsNone(vl_suspect("отправлено 03.04.2025 10:45 GMT +03:00",
                                     "отправлено 03.04.2025 10:45 G\u041c\u0422 +03:00"))

    def test_vl_suspect_same_as_rapidocr_up_to_lookalikes(self):
        # «pH» in Latin against RapidOCR's Cyrillic «рН»: one reading, not an invention
        self.assertIsNone(vl_suspect("pH 7,2", "рН 7,2"))
        self.assertIsNone(vl_suspect("KПП", "КПП"))
        self.assertIsNotNone(vl_suspect("CKOЙ", "ской"))  # capitals for small letters: worse

    def test_vl_suspect_latin_and_cyrillic_in_one_word(self):
        self.assertEqual(vl_suspect("кульty", "культу"), "Latin and Cyrillic in one word")
        # a Latin lookalike («C» in «Cт3пс») is the same letter
        self.assertIsNone(vl_suspect("Сталь марки Cт3пс", "Стапь марки Ст3nс"))

    def test_vl_suspect_repeated_phrase(self):
        self.assertEqual(vl_suspect("Протокол испытаний " * 20, "Протокол испытаний грунта"),
                         "a phrase repeats")
        self.assertEqual(vl_suspect("Протокол " * 50, "Протокол"), "a phrase repeats")  # short RapidOCR
        # RapidOCR lost three lines of four: a long honest answer stays
        self.assertIsNone(vl_suspect("Объект: склад. Заказчик: фирма. Скважина № 3, глубина 12,0 м. "
                                     "Грунт: суглинок тугопластичный.", "Объект: склад."))
        self.assertIsNone(vl_suspect("Протокол испытаний грунта, лист 2 из 5", "Протокол"))
        # RapidOCR repeats it too: a table column, not a loop
        col = "суглинок тугопластичный; " * 3
        self.assertIsNone(vl_suspect(col, col))
        self.assertIsNone(vl_suspect("Введение" + "." * 40 + "3", "Введение 3"))  # dot leaders
        # a phrase of the text three times, RapidOCR misread one and doubled a space
        text = "Оплата в соответствии с п. 2, приёмка в соответствии с п. 3, отчёт в соответствии с п. 4."
        self.assertIsNone(vl_suspect(text, text.replace("в соответствии с п. 2", "в соответствин  с п. 2")))

    def test_vl_suspect_reasons_have_russian_text(self):
        for vl, rapid in (("NCTO", "исто"), ("а\ufffd", "а"), ("кульty", "культу"),
                          ("Протокол " * 50, "Протокол")):
            self.assertIn(vl_suspect(vl, rapid), SUSPECT_RU)

    def test_clean_vl_greek_capital_commands(self):
        self.assertEqual(clean_vl("\\Lambda_KT"), "Λ_KT")                  # no Russian: stays Greek
        self.assertEqual(clean_vl("\\Lambdaист 5"), "Лист 5")              # Russian line: Cyrillic
        self.assertEqual(vl_suspect(clean_vl("\\Lambda_KT"), "AKT"), "foreign letters")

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

    def leftover_ocr(self, conf=0.6):
        return FakeOCR([("Отбор: 1,20", (45, 405, 300, 420), 0.95),             # in a block, sure
                        ("Печать организации Ромашка", (40, 170, 300, 185), conf)])   # in no block

    def test_unsure_text_outside_blocks_goes_to_block_reader(self):
        ocr, seen = self.leftover_ocr(), {}
        blocks = [text_block("text", box(40, 400, 400, 440), ": 7")]

        def reader(crops):
            seen.update(crops)
            return {k: "Печать организации «Ромашка»" for k in crops}

        out, z, cache = self.tmp / "out", self.make_zip(blocks), {}
        (texts,) = read_blocks([(self.pdf, z, cache)], reader, ocr)
        report = convert(self.pdf, z, out, ocr, block_text=texts, lines_cache=cache)
        (key,) = seen                                  # only the frame outside blocks: the block is sure
        self.assertTrue(key.split("_", 1)[1].startswith("left_"))   # after the file index; no block_key or img_ key
        md = (out / "document.md").read_text(encoding="utf-8")
        self.assertIn("Вне разметки MinerU (стр. 1):** Печать организации «Ромашка»", md)
        self.assertNotIn("Печать организации Ромашка", md)       # the VL reading replaces RapidOCR
        self.assertIn("PaddleOCR-VL", md)                        # the head names the second model
        (row,) = report["review"]
        self.assertEqual(row["kind"], "uncovered")               # the doubt stays
        self.assertEqual(row["readings"]["RapidOCR"], "Печать организации Ромашка")
        self.assertEqual(ocr.calls, 1)

    def test_far_apart_text_outside_blocks_goes_as_small_frames(self):
        ocr = FakeOCR([("Шифр 12-34 лист 5", (45, 120, 300, 135), 0.6),            # in no block, unsure
                       ("Основной текст блока 250 м", (45, 405, 400, 420), 0.95),   # in a block
                       ("Печать организации Ромашка", (40, 650, 300, 665), 0.6)])   # in no block, unsure
        blocks = [text_block("text", box(40, 400, 420, 440), "Основной текст блока 250 м")]
        seen = {}

        def reader(crops):
            seen.update(crops)
            return {k: "Шифр 12-34 лист 5" if float(k.split("_")[4]) < 0.5 else "Печать «Ромашка»"
                    for k in crops}

        out, z, cache = self.tmp / "out", self.make_zip(blocks), {}
        (texts,) = read_blocks([(self.pdf, z, cache)], reader, ocr)
        self.assertEqual(len(seen), 2)                  # two small frames, not one of the whole page
        for k in seen:                                  # key: file, left, page, x0, y0, x1, y1
            y0, y1 = float(k.split("_")[4]), float(k.split("_")[6])
            self.assertFalse(y0 < 440 / H and y1 > 400 / H, k)    # no frame crosses the block
        report = convert(self.pdf, z, out, ocr, block_text=texts, lines_cache=cache)
        md = (out / "document.md").read_text(encoding="utf-8")
        self.assertEqual(md.count("Основной текст блока"), 1)   # the block is not repeated outside
        self.assertIn("Печать «Ромашка»", md)
        self.assertNotIn("numbers_differ", self.kinds(report))

    def test_far_apart_groups_on_a_scan_count_one_page(self):
        ocr = FakeOCR([("Шифр 12-34 лист 5", (45, 120, 300, 135), 0.6),
                       ("Основной текст блока 250 м", (45, 405, 400, 420), 0.95),
                       ("Печать организации Ромашка", (40, 650, 300, 665), 0.6)])
        blocks = [text_block("text", box(40, 400, 420, 440), "Основной текст блока 250 м")]
        out = self.tmp / "out"
        report = convert(self.pdf, self.make_zip(blocks), out, ocr)
        self.assertEqual(len(report["uncovered"]), 1)            # one entry per page, not per group
        self.assertEqual(report["uncovered"][0]["page"], 1)
        self.assertIn("страниц с текстом вне разметки: 1", (out / "document.md").read_text(encoding="utf-8"))

    def test_far_apart_text_layer_outside_blocks_is_one_line(self):
        doc = fitz.open()
        page = doc.new_page(width=W, height=H)
        page.insert_text((50, 60), "Native heading 1.25 " * 3)
        page.insert_text((50, 700), "Native footer 3.50 " * 3)
        doc.save(self.pdf)
        doc.close()
        out = self.tmp / "out"
        report = convert(self.pdf, self.make_zip([]), out, FakeOCR([]))
        md = (out / "document.md").read_text(encoding="utf-8")
        self.assertEqual(md.count("Вне разметки MinerU"), 1)     # as in main: one line per page
        self.assertEqual(len(report["uncovered"]), 1)
        self.assertEqual(len([r for r in report["review"] if r["kind"] == "uncovered"]), 1)

    def test_text_outside_blocks_across_a_block_stays_rapidocr(self):
        ocr = FakeOCR([("Шифр 12-34", (45, 120, 300, 135), 0.6)])
        blocks = [text_block("text", box(280, 100, 420, 150), "x")]   # beside the line, but over its frame
        z, cache = self.make_zip(blocks), {}
        seen = {}
        read_blocks([(self.pdf, z, cache)], lambda crops: seen.update(crops) or {}, ocr)
        self.assertEqual([k for k in seen if "left_" in k], [])

    def test_sure_text_outside_blocks_is_not_sent_to_reader(self):
        ocr, seen = self.leftover_ocr(0.95), {}
        z, cache = self.make_zip([]), {}
        read_blocks([(self.pdf, z, cache)], lambda crops: seen.update(crops) or {}, ocr)
        self.assertEqual(seen, {})

    def test_text_layer_outside_blocks_is_not_sent_to_reader(self):
        doc = fitz.open()
        doc.new_page(width=W, height=H).insert_text((50, 60), "Native heading 1.25 " * 5)
        doc.save(self.pdf)
        doc.close()
        z = self.make_zip([])
        (texts,) = read_blocks([(self.pdf, z, {})], lambda crops: self.fail("asked"), FakeOCR([]))
        self.assertEqual(texts, {})

    def test_cut_text_outside_blocks_keeps_rapidocr(self):
        ocr = self.leftover_ocr()
        blocks = [text_block("text", box(40, 400, 400, 440), ": 7")]
        out, z, cache = self.tmp / "out", self.make_zip(blocks), {}
        (texts,) = read_blocks([(self.pdf, z, cache)], lambda crops: {k: None for k in crops}, ocr)
        report = convert(self.pdf, z, out, ocr, block_text=texts, lines_cache=cache)
        md = (out / "document.md").read_text(encoding="utf-8")
        self.assertIn("Вне разметки MinerU (стр. 1):** Печать организации Ромашка", md)
        (row,) = report["review"]
        self.assertEqual(row["kind"], "uncovered, vl_rejected")
        self.assertIn("оборван на пределе длины", row["reason"])

    def test_vl_rejected_summary_covers_cut_answers_too(self):
        self.assertIn("обрыв", core.KIND_RU["vl_rejected"])   # a cut answer lands here too

    def test_cut_scan_block_keeps_rapidocr_and_is_a_doubt(self):
        ocr = self.vl_ocr()
        z = self.make_zip(self.vl_blocks())
        cache = {}
        (texts,) = read_blocks([(self.pdf, z, cache)], lambda crops: {k: None for k in crops}, ocr)
        report = convert(self.pdf, z, self.tmp / "out", ocr, block_text=texts, lines_cache=cache)
        self.assertEqual(self.kinds(report), ["vl_rejected", "vl_rejected"])
        self.assertTrue(all("оборван на пределе длины" in d["reason"] for d in report["review"]))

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

    def progress_read(self, crops, done=None):
        """A block reader as OllamaVL.read: done(ready, all) after each crop."""
        for i, _ in enumerate(sorted(crops)):
            if done:
                done(i + 1, len(crops))
        return {k: "Прочтено" for k in crops}

    def test_rentgen_progress_goes_through_the_stages(self):
        (path, name), = self.rentgen_files("отчёт.pdf")
        seen = []
        doc = fitz.open()  # a second page: page and pages differ
        doc.insert_pdf(fitz.open(self.pdf))
        doc.insert_pdf(fitz.open(self.pdf))
        doc.save(path)
        doc.close()
        list(core.rentgen([(path, name)], self.tmp / "out",
                          lambda paths: [self.make_zip(self.vl_blocks(), self.vl_blocks())],
                          self.progress_read, self.vl_ocr(), progress=seen.append))
        one = {"file": 1, "files": 1, "name": "отчёт.pdf"}
        self.assertEqual(seen, [
            {"stage": "mineru", "files": 1, "pages": 2},                  # before MinerU: PDF pages
            {"stage": "blocks", **one, "page": 1, "pages": 2},            # the first pass, page by page
            {"stage": "blocks", **one, "page": 2, "pages": 2},
            {"stage": "blocks", "blocks_done": 0, "blocks": 4},           # then the reader, crop by crop
            {"stage": "blocks", "blocks_done": 1, "blocks": 4},
            {"stage": "blocks", "blocks_done": 2, "blocks": 4},
            {"stage": "blocks", "blocks_done": 3, "blocks": 4},
            {"stage": "blocks", "blocks_done": 4, "blocks": 4},
            {"stage": "merge", **one, "page": 1, "pages": 2},             # the real pass
            {"stage": "merge", **one, "page": 2, "pages": 2},
        ])

    def test_rentgen_progress_numbers_files_through_the_whole_job(self):
        """PDF, drawing, office file: numbers among all files; the drawing has no pages and
        skips MinerU; the office file's pages are MinerU's sections, unknown before MinerU."""
        files = self.rentgen_files("отчёт.pdf", "схема.dxf", "договор.doc")
        office = self.make_zip([{"type": "text", "content": [{"type": "text", "content": "Пункт 1"}]}],
                               name="o.zip")
        zips = [self.make_zip(self.vl_blocks()), office]
        seen = []
        with mock.patch.object(core, "convert_drawing", return_value={}) as drawing:
            list(core.rentgen(files, self.tmp / "out", lambda paths: zips, self.progress_read,
                              self.vl_ocr(), progress=seen.append))
        drawing.assert_called_once()
        pdf = {"file": 1, "files": 3, "name": "отчёт.pdf"}
        doc = {"file": 3, "files": 3, "name": "договор.doc"}
        self.assertEqual(seen, [
            {"stage": "mineru", "files": 2, "pages": 1},                  # the drawing is not MinerU's
            {"stage": "blocks", **pdf, "page": 1, "pages": 1},
            {"stage": "blocks", **doc, "page": 1, "pages": 1},
            {"stage": "blocks", "blocks_done": 0, "blocks": 2},
            {"stage": "blocks", "blocks_done": 1, "blocks": 2},
            {"stage": "blocks", "blocks_done": 2, "blocks": 2},
            {"stage": "merge", **pdf, "page": 1, "pages": 1},
            {"stage": "merge", "file": 2, "files": 3, "name": "схема.dxf"},
            {"stage": "merge", **doc, "page": 1, "pages": 1},
        ])

    def test_rentgen_progress_without_pdf_pages(self):
        """A broken PDF and an office file give no page count: pages is left out, the job goes on
        to MinerU, which tells about the broken file itself."""
        files = self.rentgen_files("битый.pdf", "договор.doc")
        files[0][0].write_bytes(b"%PDF-1.4 broken")
        seen = []

        def parse(paths):
            raise RuntimeError("MinerU failed")

        with self.assertRaises(RuntimeError):
            list(core.rentgen(files, self.tmp / "out", parse, None, FakeOCR([]),
                              progress=seen.append))
        self.assertEqual(seen, [{"stage": "mineru", "files": 2}])

    def test_rentgen_progress_of_drawings_alone_skips_mineru_stage(self):
        """MinerU is not started for drawings alone: the job begins with merge."""
        files = self.rentgen_files("схема.dxf")
        seen = []
        with mock.patch.object(core, "convert_drawing", return_value={}):
            list(core.rentgen(files, self.tmp / "out", lambda paths: self.fail("parse called"),
                              None, FakeOCR([]), progress=seen.append))
        self.assertEqual(seen, [{"stage": "merge", "file": 1, "files": 1, "name": "схема.dxf"}])

    def test_rentgen_without_progress_counts_no_pages_and_reader_gets_crops_only(self):
        (path, name), = self.rentgen_files("отчёт.pdf")
        calls = []

        def read(crops):                         # the command's reader: no done
            calls.append(len(crops))
            return {}

        with mock.patch.object(core, "pdf_pages", wraps=core.pdf_pages) as pages:
            list(core.rentgen([(path, name)], self.tmp / "out",
                              lambda paths: [self.make_zip(self.vl_blocks())], read, self.vl_ocr()))
        pages.assert_not_called()                # no extra PDF opening for the command
        self.assertEqual(calls, [2])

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
        self.assertEqual([k[:2] for k in calls[1]], ["0_", "0_", "1_", "1_"])  # one read for both files; "1_": the late block and the unsure line outside blocks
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


try:
    import ezdxf
except ImportError:
    ezdxf = None


def write_dxf(path):
    doc = ezdxf.new("R2010")
    doc.modelspace().add_text("Отм. +1.200", dxfattribs={"height": 2.5})
    doc.saveas(path)
    return path


@unittest.skipUnless(ezdxf, "ezdxf is in the service group")
class DrawingRentgenTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.dxf = write_dxf(self.tmp / "f0.dxf")

    def test_drawing_is_not_given_to_parse_and_order_is_kept(self):
        """A drawing skips MinerU; the reports keep the order of the files."""
        txt = self.tmp / "f1.docx"
        txt.write_bytes(b"office")
        seen = []

        def parse(paths):
            seen.append(paths)
            return [self.tmp / "m.zip"]

        files = [(self.dxf, "схема.dxf"), (txt, "акт.docx")]
        with mock.patch.object(core, "convert", return_value={"pages": 1, "review": [], "source": "акт.docx"}):
            reports = list(core.rentgen(files, self.tmp / "out", parse, None, FakeOCR([])))
        self.assertEqual(seen, [[txt]])
        self.assertEqual([r["source"] for r in reports], ["схема.dxf", "акт.docx"])
        self.assertTrue((self.tmp / "out" / "схема" / "document.md").is_file())

    def test_drawings_alone_never_call_parse(self):
        def parse(paths):
            raise AssertionError("MinerU must not start")

        (report,) = core.rentgen([(self.dxf, "схема.dxf")], self.tmp / "out", parse, None, FakeOCR([]))
        self.assertEqual((report["pages"], report["mineru_s"]), (1, 0))

    def test_dwg_goes_through_dwg_to_dxf_and_without_it_fails(self):
        dwg = self.tmp / "f2.dwg"
        dwg.write_bytes(b"AC1027")
        calls = []

        def dwg_to_dxf(path, folder):
            calls.append(path)
            return write_dxf(Path(folder) / "out.dxf")

        out = self.tmp / "out"
        (report,) = core.rentgen([(dwg, "план.dwg")], out, None, None, FakeOCR([]), 240, dwg_to_dxf)
        self.assertEqual((calls, report["source"]), ([dwg], "план.dwg"))
        with self.assertRaises(RuntimeError):
            list(core.rentgen([(dwg, "план.dwg")], out, None, None, FakeOCR([])))

    def test_dwg_report_has_sha256_of_the_clients_file(self):
        dwg = self.tmp / "f2.dwg"
        dwg.write_bytes(b"AC1027 client file")
        (report,) = core.rentgen([(dwg, "план.dwg")], self.tmp / "out", None, None, FakeOCR([]), 240,
                                 lambda path, folder: write_dxf(Path(folder) / "out.dxf"))
        self.assertEqual(report["sha256"], hashlib.sha256(dwg.read_bytes()).hexdigest())  # not of the DXF

    def test_unreadable_drawing_is_a_doubt_and_the_next_file_goes_on(self):
        bad = self.tmp / "f1.dxf"
        bad.write_bytes(b"AutoCAD Binary DXF\r\n\x1a\x00")
        out = self.tmp / "out"
        with contextlib.redirect_stderr(io.StringIO()):
            reports = list(core.rentgen([(bad, "битый.dxf"), (self.dxf, "схема.dxf")], out, None, None,
                                        FakeOCR([])))
        self.assertEqual([(r["source"], r["pages"]) for r in reports], [("битый.dxf", 0), ("схема.dxf", 1)])
        self.assertIn("binary DXF", (out / "битый" / "review.md").read_text(encoding="utf-8"))
        self.assertTrue((out / "схема" / "document.md").is_file())

    def test_mineru_zip_refuses_a_drawing(self):
        ap = core.parser()
        args = ap.parse_args(["схема.dxf", "--mineru-zip", "m.zip"])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as err:
            core.check_mode(ap, args)
        self.assertIn("чертежи", err.getvalue())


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


class MineruTierTests(unittest.TestCase):
    def test_mineru_tier_office_only_batch_uses_flash(self):
        """MinerU accepts office files only at flash; a mixed batch keeps the chosen tier."""
        self.assertEqual(core.mineru_tier([Path("a.docx"), Path("b.XLSX")], "advanced"), "flash")
        self.assertEqual(core.mineru_tier([Path("a.odt"), Path("b.ODS"), Path("c.odp")], "advanced"), "flash")
        self.assertEqual(core.mineru_tier([Path("a.docx"), Path("b.pdf")], "advanced"), "advanced")
        self.assertEqual(core.mineru_tier([Path("a.pdf")], "basic"), "basic")


def office_zip(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


def corrupt_office_part(path, files, name):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for part, data in files.items():
            z.writestr(part, data)
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(name)
        start = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)
    data = bytearray(path.read_bytes())
    data[start + info.compress_size // 2] ^= 0xFF
    path.write_bytes(data)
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

    def docx_picture(self, conf, vl):
        """A DOCX with one picture, RapidOCR reading it at conf; returns (ocr, calls of the reader,
        out folder) after the two passes with a reader that answers vl."""
        src = office_zip(self.tmp / "scan.docx", {"word/document.xml": f"<w:document {WORD}><w:body>"
                                                  f"{para('Вступление')}</w:body></w:document>"})
        blocks = [{"type": "text", "content": [{"type": "text", "content": "Вступление"}]},
                  {"type": "image", "content": [{"type": "image_body", "content": "",
                                                 "image_path": "images/page_0_image_5.jpg"}]}]
        z = self.mineru([blocks], "docx", {"images/page_0_image_5.jpg": self.jpg()})
        ocr, seen, out = FakeOCR([("Печать организации", (10, 10, 300, 40), conf)]), [], self.tmp / "out"

        def reader(crops):
            seen.append(crops)
            return {k: vl for k in crops}

        cache = {}
        (texts,) = read_blocks([(src, z, cache)], reader, ocr)
        convert(src, z, out, ocr, block_text=texts, lines_cache=cache)
        return ocr, seen, out

    def test_unsure_docx_picture_goes_to_vl_reader(self):
        ocr, seen, out = self.docx_picture(0.6, "Печать организации Москва")
        (crops,) = seen
        (key,) = crops
        self.assertEqual(key, "0_img_page_0_image_5.jpg")         # one unsure picture: job number + its file
        self.assertTrue(crops[key].startswith(b"\x89PNG"))
        self.assertEqual(ocr.calls, 1)                             # RapidOCR lines carried to pass two
        md, recs, report = self.read(out)
        self.assertIn("> **Текст на рисунке (PaddleOCR-VL):** Печать организации Москва", md)
        self.assertIn("PaddleOCR-VL", md.split("Метки")[0])        # the head names the second model
        (pic,) = [r for r in recs if r["type"] == "image"]
        self.assertEqual((pic["source"], pic["rapidocr_text"]), ("ocr-vl", "Печать организации"))
        self.assertEqual(report["review"], [])                     # the second model settled the doubt

    def test_picture_head_does_not_name_vl_and_is_rasterised_once(self):
        with mock.patch.object(core, "picture_pixmap", wraps=core.picture_pixmap) as pixmap:
            _, seen, out = self.docx_picture(0.95, "не нужно")
        self.assertEqual(pixmap.call_count, 1)                     # pass two reads the cached lines
        md, _, _ = self.read(out)
        self.assertNotIn("PaddleOCR-VL", md.split("Метки")[0])     # the reader read nothing

    def test_broken_docx_warns_once(self):
        src = office_zip(self.tmp / "bad.docx", {"word/document.xml": "<w:document"})
        z = self.mineru([[text_block("text", None, "Текст")]], "docx")
        cache = {}
        with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            (texts,) = read_blocks([(src, z, cache)], lambda crops: {}, FakeOCR([]))
            convert(src, z, self.tmp / "out", FakeOCR([]), block_text=texts, lines_cache=cache)
        self.assertEqual(err.getvalue().count("no check against the file"), 1)

    def test_big_picture_is_shrunk_before_the_reader(self):
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 5000, 3000), False)
        pix.clear_with(255)
        png = core.shrunk_png(pix)
        got = fitz.Pixmap(png)
        self.assertLessEqual(max(got.width, got.height), core.VL_MAX_SIDE)
        self.assertGreater(max(got.width, got.height), core.VL_MAX_SIDE // 2)   # halved, not crushed

    def test_sure_docx_picture_stays_with_rapidocr(self):
        ocr, seen, out = self.docx_picture(0.95, "не нужно")
        self.assertEqual(seen, [])                                 # nothing unsure: reader not called
        md, recs, _ = self.read(out)
        self.assertIn("> **Текст на рисунке (RapidOCR):** Печать организации", md)

    def test_invented_docx_picture_text_is_rejected(self):
        _, _, out = self.docx_picture(0.6, "MALL ORTHOPEDICAL MEDICAL HOSPITAL")
        md, recs, report = self.read(out)
        self.assertIn("> **Текст на рисунке (RapidOCR):** Печать организации", md)
        (row,) = report["review"]
        self.assertEqual(row["kind"], "vl_rejected")               # same doubt as for scan blocks
        self.assertEqual(row["where"], "рисунок images/page_0_image_5.jpg")

    def test_cut_docx_picture_keeps_rapidocr_and_is_a_doubt(self):
        _, _, out = self.docx_picture(0.6, None)                   # the reader's answer was cut: None
        md, recs, report = self.read(out)
        self.assertIn("> **Текст на рисунке (RapidOCR):** Печать организации", md)
        (row,) = report["review"]
        self.assertEqual(row["kind"], "vl_rejected")
        self.assertIn("оборван на пределе длины", row["reason"])
        (rec,) = [r for r in recs if r["type"] == "image"]
        self.assertEqual((rec["vl_text"], rec["vl_rejected"]), ("", core.VL_CUT))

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

    def test_docx_corrupt_compressed_part_is_a_review_row(self):
        src = corrupt_office_part(self.tmp / "corrupt.docx", {
            "word/document.xml": f"<w:document {WORD}><w:body>{para('Текст', True)}</w:body></w:document>"
        }, "word/document.xml")
        z = self.mineru([[text_block("text", None, "Текст")]], "docx")
        with mock.patch("sys.stderr") as err:
            report = convert(src, z, self.tmp / "corrupt_docx", FakeOCR([]))
        self.assertIn("сверка с файлом не сделана", report["review"][0]["reason"])
        self.assertIn("word/document.xml", report["review"][0]["reason"])
        self.assertIn("повреждена", report["review"][0]["reason"])
        self.assertIn("сверка с файлом не сделана", (self.tmp / "corrupt_docx" / "review.md").read_text(encoding="utf-8"))
        self.assertTrue(err.write.called)

    def test_doc_input_is_not_checked(self):
        src = self.tmp / "old.doc"
        src.write_bytes(b"\xd0\xcf\x11\xe0 not parsed here")
        z = self.mineru([[text_block("text", None, "Старый формат 12,5")]], "doc")
        out = self.tmp / "doc"
        report = convert(src, z, out, FakeOCR([]))
        md = (out / "document.md").read_text(encoding="utf-8")
        self.assertIn("<!-- раздел 1 -->", md)
        self.assertIn("Старый формат 12,5", md)
        self.assertEqual(report["review"], [])

    @staticmethod
    def xls(path, cells):
        """A real BIFF4 workbook (one sheet, a bare record stream xlrd reads): no xlwt here.
        cells: [(row, col, number or text)]."""
        def rec(code, data):
            return struct.pack("<HH", code, len(data)) + data
        out = rec(0x0409, struct.pack("<HHHH", 0, 0x10, 0, 0)) + rec(0x0042, struct.pack("<H", 1251))
        out += rec(0x041E, bytes([10]) + b"dd/mm/yyyy")  # BIFF4 format 0: the only one, a date
        for fmt in (1, 0):  # XF 0: no such format (a plain number), XF 1: the date format
            out += rec(0x0443, struct.pack("<BBHBBHI", 0, fmt, 0, 0, 0, 0, 0))
        for row, col, v, *xf in cells:
            if isinstance(v, str):
                raw = v.encode("cp1251")
                out += rec(0x0204, struct.pack("<HHHH", row, col, 0, len(raw)) + raw)
            else:
                out += rec(0x0203, struct.pack("<HHHd", row, col, xf[0] if xf else 0, v))
        path.write_bytes(out + rec(0x000A, b""))
        return path

    def test_xls_checked_against_file(self):
        src = self.xls(self.tmp / "old.xls", [(0, 0, "Итого по главе 12"), (0, 1, 12345.678),
                                              (0, 2, 777.0), (0, 3, 3.0)])
        z = self.mineru([[text_block("text", None, "Итого по главе 12 12,345.68 999")]], "xls")
        out = self.tmp / "xls_out"
        report = convert(src, z, out, FakeOCR([]))
        (row,) = report["review"]
        self.assertEqual((row["page"], row["kind"]), (1, "xls"))
        self.assertIn("нет в выводе MinerU: 777; лишние: 999", row["reason"])
        self.assertNotIn("формулы без сохранённого значения", row["reason"])
        self.assertEqual((report["table_checks"][0]["reference"], report["table_checks"][0]["missing"]),
                         ("xls", ["777"]))
        md = (out / "document.md").read_text(encoding="utf-8")
        self.assertIn("Листов сверено с файлом: 1, с расхождениями: 1.", md)
        self.assertIn("У XLS сверяются только числа", md)  # honest: no formulas in .xls

    def test_xls_all_numbers_match(self):
        src = self.xls(self.tmp / "ok.xls", [(0, 1, 12345.678), (0, 2, 777.0)])
        z = self.mineru([[text_block("text", None, "12,345.68 777")]], "xls")
        report = convert(src, z, self.tmp / "xls_ok", FakeOCR([]))
        self.assertEqual(report["review"], [])
        self.assertEqual(len(report["table_checks"]), 1)

    def test_xls_dates_are_left_out(self):
        # 45000.0 in a date-formatted cell is a date, not a number MinerU must have printed
        src = self.xls(self.tmp / "date.xls", [(0, 0, 45000.0, 1), (0, 1, 777.0)])
        z = self.mineru([[text_block("text", None, "15.03.2023 777")]], "xls")
        report = convert(src, z, self.tmp / "xls_date", FakeOCR([]))
        self.assertEqual(report["review"], [])
        self.assertEqual(report["table_checks"][0]["numbers"], 1)

    def test_xls_sheet_count_mismatch_is_a_doubt(self):
        src = self.xls(self.tmp / "one.xls", [(0, 0, 777.0)])
        z = self.mineru([[text_block("text", None, "777")], [text_block("text", None, "888")]], "xls")
        report = convert(src, z, self.tmp / "xls_count", FakeOCR([]))
        (row,) = report["review"]
        self.assertEqual((row["where"], row["kind"]), ("книга", "xls"))
        self.assertIn("листов в файле 1, у MinerU 2", row["reason"])
        self.assertEqual(report["table_checks"], [])

    def test_xls_broken_file_is_a_review_row(self):
        src = self.tmp / "junk.xls"
        src.write_bytes(b"\xd0\xcf\x11\xe0 not parsed here")
        z = self.mineru([[text_block("text", None, "Смета 777")]], "xls")
        with mock.patch("sys.stderr") as err:
            report = convert(src, z, self.tmp / "xls_junk", FakeOCR([]))
        (row,) = report["review"]
        self.assertEqual((row["where"], row["kind"]), ("книга", "xls"))
        self.assertIn("сверка с файлом не сделана", row["reason"])
        self.assertTrue(err.write.called)
        self.assertNotIn("Смета", err.write.call_args_list[0].args[0])  # no document text in the log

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

    ODF = ('xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
           'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
           'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"')

    def ods(self, rows, name="smeta.ods"):
        body = ('<table:table table:name="Смета">' + rows + '</table:table>')
        return office_zip(self.tmp / name, {
            "mimetype": "application/vnd.oasis.opendocument.spreadsheet",
            "content.xml": f"<office:document-content {self.ODF}><office:body><office:spreadsheet>"
                           f"{body}</office:spreadsheet></office:body></office:document-content>"})

    def ods_rows(self):
        return ('<table:table-row>'
                '<table:table-cell office:value-type="string"><text:p>Итого по главе 12</text:p></table:table-cell>'
                '<table:table-cell office:value-type="float" office:value="13450.75"><text:p>13 450,75</text:p></table:table-cell>'
                '<table:table-cell office:value-type="percentage" office:value="0.15"/>'
                '<table:table-cell office:value-type="float" office:value="777"/>'
                '<table:table-cell office:value-type="date" office:date-value="2023-03-15"/>'
                '<table:table-cell table:number-columns-repeated="1000000"/></table:table-row>'
                '<table:table-row table:number-rows-repeated="1000000"><table:table-cell table:number-columns-repeated="16384"/></table:table-row>')

    def test_ods_checked_against_file(self):
        table = ("<table><tr><td>Итого по главе 12</td><td>13450,75</td><td>15%</td>"
                 "<td>15.03.2023</td><td>999</td></tr></table>")
        z = self.mineru([[{"type": "table", "content": [{"type": "table_body", "content": table}]}]],
                        "ods")
        out = self.tmp / "out"
        report = convert(self.ods(self.ods_rows()), z, out, FakeOCR([]))
        md = (out / "document.md").read_text(encoding="utf-8")
        self.assertIn("<!-- лист 1 -->", md)  # an ODS is a book of sheets
        (row,) = report["review"]
        self.assertEqual((row["page"], row["where"], row["kind"]), (1, "лист «Смета»", "ods"))
        # decimal comma 13450,75 matches; 777 lost, 999 invented; empty repeats cost nothing
        self.assertIn("нет в выводе MinerU: 777; лишние: 999", row["reason"])

    def test_ods_all_numbers_match(self):
        table = "<table><tr><td>Итого по главе 12</td><td>13450,75</td><td>15%</td><td>777</td></tr></table>"
        z = self.mineru([[{"type": "table", "content": [{"type": "table_body", "content": table}]}]],
                        "ods")
        report = convert(self.ods(self.ods_rows()), z, self.tmp / "out", FakeOCR([]))
        self.assertEqual(report["review"], [])

    def test_ods_repeat_bomb_refused(self):
        rows = ('<table:table-row table:number-rows-repeated="100000">'
                '<table:table-cell office:value-type="float" office:value="1" '
                'table:number-columns-repeated="100000"/></table:table-row>')
        with self.assertRaises(core.OfficeTooBig):
            core.ods_sheets(self.ods(rows))

    def test_ods_zero_or_negative_repeat_counts_as_one(self):
        # a repeat of 0 or -5 must not hide cells from the ODS_CELLS_MAX count
        for rep in ("0", "-5"):
            rows = ('<table:table-row table:number-rows-repeated="%s">'
                    '<table:table-cell office:value-type="float" office:value="7" '
                    'table:number-columns-repeated="%s"/></table:table-row>' % (rep, rep))
            (sheet,) = core.ods_sheets(self.ods(rows))
            self.assertEqual(sheet[1], [7.0])
        with mock.patch.object(core, "ODS_CELLS_MAX", 1):
            rows = ('<table:table-row><table:table-cell office:value-type="float" office:value="1"/>'
                    '<table:table-cell office:value-type="float" office:value="2" '
                    'table:number-columns-repeated="0"/></table:table-row>')
            with self.assertRaises(core.OfficeTooBig):
                core.ods_sheets(self.ods(rows))

    def test_ods_two_sheets_keep_their_own_numbers(self):
        def tab(name, v):
            return (f'<table:table table:name="{name}"><table:table-row>'
                    f'<table:table-cell office:value-type="float" office:value="{v}"/>'
                    '</table:table-row></table:table>')
        src = office_zip(self.tmp / "two.ods", {
            "mimetype": "application/vnd.oasis.opendocument.spreadsheet",
            "content.xml": f"<office:document-content {self.ODF}><office:body><office:spreadsheet>"
                           f"{tab('Первый', 11)}{tab('Второй', 22)}"
                           "</office:spreadsheet></office:body></office:document-content>"})
        sheets = core.ods_sheets(src)
        self.assertEqual([(s[0], s[1]) for s in sheets], [("Первый", [11.0]), ("Второй", [22.0])])

    def test_odt_has_sections_and_no_number_check(self):
        z = self.mineru([[{"type": "text", "content": [{"type": "text", "content": "Пояснительная записка"}]}]],
                        "odt")
        src = office_zip(self.tmp / "zapiska.odt", {"mimetype": "application/vnd.oasis.opendocument.text"})
        out = self.tmp / "out"
        report = convert(src, z, out, FakeOCR([]))
        self.assertIn("<!-- раздел 1 -->", (out / "document.md").read_text(encoding="utf-8"))
        self.assertEqual(report["table_checks"], [])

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

    def test_xlsx_nonfinite_numbers_are_ignored(self):
        src = self.broken_xlsx("nonfinite", lambda f: f.update({
            "xl/worksheets/sheet1.xml": f["xl/worksheets/sheet1.xml"].replace(
                b'<v>777</v>', b'<v>7E400</v>'),
            "xl/sharedStrings.xml": f["xl/sharedStrings.xml"].replace(
                "Итого по главе 12".encode(), b"7E400")
        }))
        z = self.mineru([[text_block("text", None, "7E400 -7E400 7e+400 12,345.68 15%")]], "xlsx")
        report = convert(src, z, self.tmp / "nonfinite", FakeOCR([]))
        self.assertEqual(report["review"][0]["where"], "лист «Смета»")
        self.assertNotIn("inf", str(report["review"]))
        self.assertEqual(report["table_checks"][0]["missing"], [])
        self.assertEqual(report["table_checks"][0]["extra"], [])
        self.assertEqual(core.excel_numbers("7E400 -7E400 7e+400"), [])
        nan_cell = core.ET.fromstring(f'<c xmlns="{core.X_NS[1:-1]}"><v>NaN</v></c>')
        self.assertEqual(core.cell_value(nan_cell, [], set()), (None, None))

    def test_xlsx_sheet_diff_error_is_a_sheet_doubt(self):
        z = self.mineru([[text_block("text", None, "Смета 777")]], "xlsx")
        with mock.patch.object(core, "sheet_diff", side_effect=OverflowError("number too large")):
            with mock.patch("sys.stderr") as err:
                report = convert(self.xlsx(), z, self.tmp / "diff_error", FakeOCR([]))
        (row,) = report["review"]
        self.assertEqual(row["where"], "лист «Смета»")
        self.assertIn("сверка чисел с файлом не сделана: OverflowError", row["reason"])
        self.assertIn("сверка чисел с файлом не сделана", (self.tmp / "diff_error" / "review.md").read_text(encoding="utf-8"))
        self.assertTrue(err.write.called)

    def test_xlsx_corrupt_compressed_part_is_a_review_row(self):
        with zipfile.ZipFile(self.xlsx()) as z:
            files = {name: z.read(name) for name in z.namelist()}
        src = corrupt_office_part(self.tmp / "corrupt.xlsx", files, "xl/worksheets/sheet1.xml")
        self.assert_not_checked(src, "xl/worksheets/sheet1.xml")
        review = (self.tmp / "out" / src.stem / "review.md").read_text(encoding="utf-8")
        self.assertIn("сверка с файлом не сделана", review)
        self.assertIn("повреждена", review)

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


# --- the command itself ------------------------------------------------------

JOB = "5f0c9a2e7b1d4c3e8a6f2b9d0e1c7a54"  # a job id as the service hands them out
KEY = "test-client-key-Zap9-0123456789"    # a made-up client key: what RENTGEN_KEY holds in the tests
JSON = "application/json"
HANG_S = 30  # s: a run that takes this long is hanging, not working
NOWHERE = "http://127.0.0.1:9"  # where a run must stop before any request; nothing answers here


def run_cli(argv, env=None, timeout=5):
    """(exit code, stdout, stderr) of one docs-rentgen run. The poll pause and the request
    timeout are cut so that no test waits on a clock. env: what to change in the environment
    (None as a value: the variable is not set). NO_PROXY: with a system proxy set in Windows,
    urllib would send even 127.0.0.1 through it."""
    out, err = io.StringIO(), io.StringIO()
    environ = {"NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1", "RENTGEN_KEY": KEY, **(env or {})}
    unset = [name for name, value in environ.items() if value is None]
    for name in unset:
        del environ[name]
    with mock.patch.dict(os.environ, environ), mock.patch.object(core, "POLL_S", 0), \
            mock.patch.object(core, "TIMEOUT_S", timeout), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        for name in unset:
            os.environ.pop(name, None)  # patch.dict puts the environment back afterwards
        try:
            core.main([str(a) for a in argv])
        except SystemExit as stop:
            return checked(stop.code or 0, out, err)
    return checked(0, out, err)


def checked(code, out, err):
    """(code, stdout, stderr) of the run; the key must be in neither of the two — so every
    test that runs the command looks for it, not only the ones about errors."""
    if KEY in out.getvalue() + err.getvalue():
        raise AssertionError(f"the key is in what the command printed (exit code {code})")
    return code, out.getvalue(), err.getvalue()


class FakeService:
    """A stand-in for the service (docs/SERVICE.md) on 127.0.0.1. answers: {(method, path):
    [reply, …]} answered in order, the last one repeating. A reply is (status, body, content
    type), "drop" (the connection closes without a word) or ("raw", bytes) (an answer that
    is not HTTP). got: every request as (method, path, headers, body); errors: the stand-in's
    own crashes (a test fails on them instead of reading them)."""

    def __init__(self, answers):
        self.answers, self.got, self.errors = answers, [], []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.serve(self.rfile.read(int(self.headers.get("Content-Length") or 0)))

            def do_GET(self):
                self.serve(b"")

            def do_DELETE(self):  # the command must never ask for it: a DELETE lands in got
                self.serve(b"")

            def serve(self, body):
                outer.got.append((self.command, self.path,
                                  {k.lower(): v for k, v in self.headers.items()}, body))
                queue = outer.answers[(self.command, self.path)]
                reply = queue.pop(0) if len(queue) > 1 else queue[0]
                if reply == "drop":
                    self.close_connection = True
                elif reply[0] == "raw":
                    self.wfile.write(reply[1])
                    self.close_connection = True
                else:
                    status, payload, kind, *more = reply  # more: {header: value} to send too
                    payload = payload.encode("utf-8") if isinstance(payload, str) else payload
                    self.send_response(status)
                    self.send_header("Content-Type", kind)
                    self.send_header("Content-Length", str(len(payload)))
                    for name, value in (more[0] if more else {}).items():
                        self.send_header(name, value)
                    self.end_headers()
                    self.wfile.write(payload)

            def log_message(self, *args):  # the test's own output stays readable
                pass

        class Server(http.server.ThreadingHTTPServer):
            def handle_error(self, request, client_address):  # a thread of the stand-in died
                outer.errors.append(traceback.format_exc())

        self.server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        # a short poll: close() waits for serve_forever to look at its stop flag
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02},
                         daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def requests(self):
        return [(method, path) for method, path, *_ in self.got]


def job_json(state, **fields):
    """GET /jobs/{id} as the service answers it (the fields of docs/SERVICE.md)."""
    job = {"id": JOB, "state": state, "position": None, "created": "2026-12-04T15:00:02Z",
           "started": "2026-12-04T15:00:05Z", "finished": None, "tier": "advanced",
           "text_ocr": "paddle-vl", "files": [], "steps": {"wait_s": 3}, "error": None,
           "message": None, "result_until": None, **fields}
    return json.dumps(job, ensure_ascii=False)


def zip_bytes(files):
    """A zip from {name: content}; a name that is not a plain path is what some tests need."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, content in files.items():
            z.writestr(name, content)
    return buf.getvalue()


def zip_of(folder):
    """The result zip the service makes of a job's out folder (jobs.write_zip)."""
    return zip_bytes({p.relative_to(folder).as_posix(): p.read_bytes()
                      for p in sorted(folder.rglob("*")) if p.is_file()})


def multipart(body, boundary):
    """What the service gets from a multipart body: ({field: text}, [(file name, bytes)])."""
    fields, files = {}, []
    for part in body.split(b"--" + boundary.encode("ascii"))[1:-1]:
        head, _, content = part[2:].partition(b"\r\n\r\n")  # the CRLF before the boundary line
        content = content[:-2]                              # the CRLF that ends the part
        name = re.search(rb'name="([^"]+)"', head)[1].decode("utf-8")
        if b"filename=" in head:
            files.append((re.search(rb'filename="([^"]*)"', head)[1].decode("utf-8"), content))
        else:
            fields[name] = content.decode("utf-8")
    return fields, files


class MainTests(unittest.TestCase):
    """The command with --mineru-zip: one file on this computer, no service."""

    REPORT = {"source": "a.pdf", "pages": 1, "counts": {}, "table_checks": [{"missing": ["7"],
              "extra": []}, {"missing": [], "extra": []}], "uncovered": [{"page": 1}],
              "review": [{"kind": "table"}], "merge_s": 2}  # what rentgen hands over per file

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.pdf = self.tmp / "a.pdf"
        self.pdf.write_bytes(b"x")

    def local(self, *extra):
        """(what the command handed to rentgen, its printed lines) of one local run;
        rentgen itself is replaced, the OCR and the parse are not run."""
        with mock.patch.object(core, "OCR"), \
                mock.patch.object(core, "rentgen", return_value=iter([self.REPORT])) as run:
            _, out, _ = run_cli([self.pdf, "--mineru-zip", "m.zip", "--out", self.tmp / "out", *extra])
        return run.call_args.args, out.splitlines()

    def test_formats(self):
        names = ["a.pdf", "b.JPG", "c.jpeg", "d.png", "e.webp", "f.bmp", "g.docx", "h.doc",
                 "i.xlsx", "j.xls", "l.odt", "m.ods", "n.odp"]
        for n in names:
            (self.tmp / n).write_bytes(b"x")
        (self.tmp / "k.txt").write_bytes(b"x")
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            core.main([str(self.tmp / "k.txt"), "--mineru-zip", "m.zip"])
        with mock.patch.object(core, "OCR"), \
                mock.patch.object(core, "convert", return_value={
                    "pages": 1, "counts": {}, "table_checks": [], "uncovered": [],
                    "review": []}) as conv, mock.patch("builtins.print"):
            for n in names:
                core.main([str(self.tmp / n), "--mineru-zip", "m.zip", "--text-ocr", "rapidocr",
                               "--out", str(self.tmp / "out")])
        self.assertEqual(conv.call_count, len(names))

    def test_local_line_has_the_report_and_the_step_time(self):
        """A local run prints the line as before: the file's numbers and merge_s, which only
        a local report has."""
        (args, lines) = self.local()
        self.assertEqual([(p.name, name) for p, name in args[0]], [("a.pdf", "a.pdf")])
        self.assertEqual(lines, [json.dumps({
            "source": "a.pdf", "pages": 1, "counts": {}, "tables": 2, "tables_flagged": 1,
            "pages_uncovered": 1, "review": 1, "merge_s": 2}, ensure_ascii=False)])

    def test_local_run_without_text_ocr_reads_with_rapidocr_only(self):
        """Nothing on this computer reads blocks with PaddleOCR-VL: a local run does without
        it. The given MinerU zip is the parse; --dpi is for this mode."""
        files, out, parse, read, ocr, dpi = self.local("--dpi", "300")[0]
        self.assertEqual(out, self.tmp / "out")
        self.assertEqual(parse([self.pdf]), [Path("m.zip")])
        self.assertIsNone(read)                # no reader: the RapidOCR text stays
        self.assertEqual(dpi, 300)

    def test_local_run_with_text_ocr_rapidocr_is_the_same(self):
        self.assertIsNone(self.local("--text-ocr", "rapidocr")[0][3])

    def test_local_run_with_text_ocr_paddle_vl_is_an_error_with_a_hint(self):
        code, _, err = run_cli([self.pdf, "--mineru-zip", "m.zip", "--text-ocr", "paddle-vl"])
        self.assertEqual(code, 2)
        self.assertIn("--mineru-zip", err)
        self.assertIn("--server", err)         # where PaddleOCR-VL is to be had …
        self.assertIn("rapidocr", err)          # … and what to do without it
        self.assertNotIn("Traceback", err)

    def test_mineru_zip_takes_one_file(self):
        code, _, err = run_cli([self.pdf, self.tmp / "b.pdf", "--mineru-zip", "m.zip"])
        self.assertEqual(code, 2)
        self.assertIn("--mineru-zip", err)


class WaitJobTests(unittest.TestCase):
    """wait_job prints a line for each new state and, while running, for each new progress."""

    def wait(self, *states):
        first, rest = states[0], list(states[1:])
        client = mock.Mock()
        client.state.side_effect = rest
        out = io.StringIO()
        with mock.patch.object(core, "POLL_S", 0), contextlib.redirect_stdout(out):
            job = core.wait_job(client, first)
        self.assertEqual(job, states[-1])
        return out.getvalue().splitlines()

    def test_progress_is_printed_when_it_changes(self):
        run = {"id": JOB, "state": "running"}
        lines = self.wait(
            {"id": JOB, "state": "queued", "position": 1}, run,
            {**run, "progress": {"stage": "mineru", "files": 2, "pages": 9, "name": "скан.pdf",
                                 "at": "2026-12-10T09:00:00Z"}},
            {**run, "progress": {"stage": "mineru", "files": 2, "pages": 9, "name": "скан.pdf",
                                 "at": "2026-12-10T09:00:05Z"}},   # only the time moved: no line
            {**run, "progress": {"stage": "blocks", "file": 1, "files": 2, "page": 3, "pages": 9,
                                 "blocks_done": 4, "blocks": 10, "name": "скан.pdf"}},
            {**run, "progress": "not a dict"},
            {"id": JOB, "state": "done"})
        self.assertEqual(lines, [
            f"Задание {JOB}: в очереди, место 1",
            f"Задание {JOB}: в работе",
            f"Задание {JOB}: в работе · MinerU · 2 файла, 9 стр.",
            f"Задание {JOB}: в работе · чтение блоков 4 из 10 · файл 1 из 2 · стр. 3 из 9",
            f"Задание {JOB}: в работе",
            f"Задание {JOB}: готово"])
        self.assertNotIn("скан", "\n".join(lines))   # the name of a file is never printed

    def test_where_skips_unsound_keys(self):
        self.assertEqual(core.where({"stage": "merge", "file": 0, "page": "3", "blocks": 5,
                                     "blocks_done": -1}), ["сборка"])
        self.assertEqual(core.where({"stage": "нечто", "blocks_done": 2, "blocks": 5}), ["блоки 2 из 5"])


class SetupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.pdf = self.tmp / "a.pdf"
        self.pdf.write_bytes(b"x")

    def test_no_server_and_no_zip_is_a_clear_error(self):
        """Without the service's address and without a ready MinerU zip there is nothing to
        parse with: the error names both ways."""
        code, _, err = run_cli([self.pdf])
        self.assertEqual(code, 2)
        self.assertIn("--server", err)
        self.assertIn("--mineru-zip", err)
        self.assertIn("RENTGEN_KEY", err)

    def test_server_without_key_is_a_clear_error(self):
        code, _, err = run_cli([self.pdf, "--server", NOWHERE], env={"RENTGEN_KEY": None})
        self.assertEqual(code, 2)
        self.assertIn("RENTGEN_KEY", err)
        self.assertNotIn("Traceback", err)

    def test_server_with_empty_key_is_a_clear_error(self):
        code, _, err = run_cli([self.pdf, "--server", NOWHERE], env={"RENTGEN_KEY": ""})
        self.assertEqual((code, "RENTGEN_KEY" in err), (2, True))

    def test_server_key_unfit_for_a_header_is_refused_without_a_word_of_it(self):
        """A value http.client cannot put into a header comes back inside its own error —
        with a line break in it, the whole key in plain text. So such a key is refused before
        any request, and the message keeps quiet."""
        for bad in ("abiwz-кириллица-qpfm", "abiwz\tqpfmz", "abiwz qpfmz", "abiwz\r\nX-Other: qpfmz"):
            with self.subTest(bad=bad):
                code, out, err = run_cli([self.pdf, "--server", NOWHERE], env={"RENTGEN_KEY": bad})
                self.assertEqual(code, 2)
                self.assertIn("RENTGEN_KEY", err)
                self.assertNotIn("Traceback", err)
                for piece in filter(None, bad.split()):
                    self.assertNotIn(piece, out + err)   # not a word of the key gets out

    def test_server_and_zip_together_is_an_error(self):
        code, _, err = run_cli([self.pdf, "--server", NOWHERE, "--mineru-zip", "m.zip"])
        self.assertEqual(code, 2)
        self.assertIn("--server", err)
        self.assertIn("--mineru-zip", err)

    def test_server_without_scheme_is_an_error_with_a_hint(self):
        code, _, err = run_cli([self.pdf, "--server", "gpu-host:8080"])
        self.assertEqual(code, 2)
        self.assertIn("--server", err)
        self.assertIn("http://", err)

    def test_model_dir(self):
        with mock.patch.dict(os.environ, {"RENTGEN_MODELS": "/m"}):
            self.assertEqual(ocr_module.model_dir(), Path("/m"))
        env = {k: v for k, v in os.environ.items() if k not in ("RENTGEN_MODELS", "XDG_CACHE_HOME")}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(ocr_module.model_dir().parts[-2:], ("docs-rentgen", "rapidocr"))


class SkillSetupTests(unittest.TestCase):
    """docs-rentgen setup: the skill from inside the package goes where the agent looks for it."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.skill = Path(core.__file__).parent / "skills" / "docs-rentgen"  # the package's copy

    def setup_run(self, *args, env=None):
        return run_cli(["setup", *args], env=env)

    def assertSkillIn(self, folder):
        for name in ("SKILL.md", "agents/openai.yaml"):
            self.assertEqual((folder / name).read_bytes(), (self.skill / name).read_bytes())

    def test_the_skill_rides_inside_the_package(self):
        text = (self.skill / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("name: docs-rentgen", text)  # the frontmatter agents look for

    def test_claude_project_by_default(self):
        code, out, _ = self.setup_run("--project", self.tmp)
        self.assertEqual(code, 0)
        dest = self.tmp / ".claude" / "skills" / "docs-rentgen"
        self.assertSkillIn(dest)
        self.assertIn(str(dest), out)  # the user sees where it went

    def test_project_is_the_current_folder_when_not_given(self):
        with mock.patch.object(core.Path, "cwd", return_value=self.tmp):
            code, _, _ = self.setup_run()
        self.assertEqual(code, 0)
        self.assertSkillIn(self.tmp / ".claude" / "skills" / "docs-rentgen")

    def test_claude_for_all_projects_goes_to_home(self):
        home = self.tmp / "home"
        with mock.patch.object(core.Path, "home", return_value=home):
            code, _, _ = self.setup_run("--agent", "claude-global", "--project", self.tmp / "p")
        self.assertEqual(code, 0)
        self.assertSkillIn(home / ".claude" / "skills" / "docs-rentgen")
        self.assertFalse((self.tmp / "p").exists())  # nothing in the project

    def test_codex_goes_to_agents_skills(self):
        code, _, _ = self.setup_run("--agent", "codex", "--project", self.tmp)
        self.assertEqual(code, 0)
        self.assertSkillIn(self.tmp / ".agents" / "skills" / "docs-rentgen")

    def test_overwrites_its_own_folder_only(self):
        """A second setup replaces the old copy whole (a stale file goes), the other skills
        and files next to it stay."""
        skills = self.tmp / ".claude" / "skills"
        (skills / "docs-rentgen").mkdir(parents=True)
        (skills / "docs-rentgen" / "old.md").write_text("x")
        (skills / "other").mkdir()
        (skills / "other" / "SKILL.md").write_text("mine")
        (skills / "notes.txt").write_text("mine")
        code, _, _ = self.setup_run("--project", self.tmp)
        self.assertEqual(code, 0)
        self.assertSkillIn(skills / "docs-rentgen")
        self.assertFalse((skills / "docs-rentgen" / "old.md").exists())
        self.assertEqual((skills / "other" / "SKILL.md").read_text(), "mine")
        self.assertEqual((skills / "notes.txt").read_text(), "mine")
        self.assertEqual(sorted(p.name for p in skills.iterdir()), ["docs-rentgen", "notes.txt", "other"])

    def test_says_the_key_is_set_without_its_value(self):
        code, out, _ = self.setup_run("--project", self.tmp)  # run_cli sets KEY and checks it is not printed
        self.assertEqual(code, 0)
        self.assertIn("RENTGEN_KEY задана", out)

    def test_without_key_tells_how_to_set_it_on_windows_and_linux(self):
        code, out, _ = self.setup_run("--project", self.tmp, env={"RENTGEN_KEY": None})
        self.assertEqual(code, 0)
        self.assertIn("RENTGEN_KEY не задана", out)
        self.assertIn("setx RENTGEN_KEY", out)        # Windows
        self.assertIn("export RENTGEN_KEY=", out)     # Linux, macOS

    def test_unknown_agent_is_an_error(self):
        code, _, err = self.setup_run("--agent", "vim", "--project", self.tmp)
        self.assertEqual(code, 2)
        self.assertIn("--agent", err)
        self.assertFalse((self.tmp / ".claude").exists())

    def test_a_copy_that_fails_leaves_the_old_skill(self):
        """The new copy is made next to the old one first: a failed write does not leave the
        agent without a skill, and nothing half-made stays behind."""
        skills = self.tmp / ".claude" / "skills"
        (skills / "docs-rentgen").mkdir(parents=True)
        (skills / "docs-rentgen" / "SKILL.md").write_text("old")
        with mock.patch.object(core.Path, "write_bytes", side_effect=OSError("disk full")):
            code, _, err = self.setup_run("--project", self.tmp)
        self.assertEqual(code, 1)
        self.assertIn("навык не скопирован", err)
        self.assertNotIn("Traceback", err)
        self.assertEqual((skills / "docs-rentgen" / "SKILL.md").read_text(), "old")
        self.assertEqual([p.name for p in skills.iterdir()], ["docs-rentgen"])


SHA = "3f2a9c41d0b7e85c6a1f2d3e4b5c6d7e8f901234"  # a commit the service image was built from
OTHER = "9e8d7c6b5a4f3e2d1c0b9a8f7e6d5c4b3a291807"  # another commit


def health_json(version=SHA):
    return json.dumps({"status": "ok", "vl": "ok", "gpu": "ok", "version": version,
                       "busy": False, "lanes": {"heavy": False, "light": False}})


class OwnVersionTests(unittest.TestCase):
    """The command's version: the commit of a git install, else the package version."""

    def version_with(self, direct_url):
        dist = mock.Mock()
        dist.read_text.return_value = direct_url
        with mock.patch.object(core.importlib.metadata, "distribution", return_value=dist):
            return core.own_version()

    def test_installed_from_git_is_the_commit(self):
        direct = {"url": "https://github.com/x/docs-rentgen", "vcs_info": {"vcs": "git", "commit_id": SHA}}
        self.assertEqual(self.version_with(json.dumps(direct)), SHA)

    def test_editable_or_wheel_install_is_the_package_version(self):
        self.assertEqual(self.version_with(json.dumps({"url": "file:///x", "dir_info": {"editable": True}})),
                         core.__version__)
        self.assertEqual(self.version_with(None), core.__version__)   # no direct_url.json at all
        self.assertEqual(self.version_with("not json"), core.__version__)

    def test_package_not_installed_is_the_package_version(self):
        with mock.patch.object(core.importlib.metadata, "distribution",
                               side_effect=core.importlib.metadata.PackageNotFoundError("docs-rentgen")):
            self.assertEqual(core.own_version(), core.__version__)

    def test_only_two_commits_are_compared(self):
        self.assertFalse(core.versions_differ(SHA, SHA))
        self.assertFalse(core.versions_differ(SHA, SHA[:7]))       # a short commit is the same one
        self.assertTrue(core.versions_differ(SHA, OTHER))
        self.assertIsNone(core.versions_differ("0.1.0", SHA))      # not installed from git
        self.assertIsNone(core.versions_differ(SHA, "dev"))        # an image built by hand
        self.assertIsNone(core.versions_differ(SHA, None))         # an old or foreign /health


class ServiceSetupTests(unittest.TestCase):
    """docs-rentgen setup --server: the service answers, takes the key, runs the same version."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def service(self, version=SHA, probe=(404, '{"error": "not_found", "message": "Такого задания нет"}', JSON)):
        service = FakeService({("GET", "/health"): [(200, health_json(version), JSON)],
                               ("GET", f"/jobs/{core.PROBE_JOB}"): [probe]})
        self.addCleanup(service.close)
        return service

    def setup_run(self, address, own=SHA, env=None):
        with mock.patch.object(core, "own_version", return_value=own):
            return run_cli(["setup", "--project", self.tmp, "--server", address], env=env)

    def test_all_good(self):
        service = self.service()
        code, out, err = self.setup_run(service.url)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("отвечает", out)
        self.assertIn("Ключ принят", out)
        self.assertIn("совпадает", out)
        self.assertTrue((self.tmp / ".claude" / "skills" / "docs-rentgen" / "SKILL.md").is_file())  # the skill too
        self.assertEqual(service.requests(), [("GET", "/health"), ("GET", f"/jobs/{core.PROBE_JOB}")])
        self.assertEqual(service.got[1][2]["authorization"], f"Bearer {KEY}")  # the key is what is checked

    def test_key_not_accepted_fails(self):
        service = self.service(probe=(401, '{"error": "unauthorized", "message": "Нужен ключ"}', JSON))
        code, out, err = self.setup_run(service.url)
        self.assertEqual(code, 1)
        self.assertIn("не принял ключ", out)
        self.assertNotIn("Ключ принят", out)
        self.assertNotIn("Traceback", err)

    def test_other_version_says_how_to_update(self):
        service = self.service(version=OTHER)
        code, out, _ = self.setup_run(service.url)
        self.assertEqual(code, 0)  # it works, only not with the same version
        self.assertIn(f"uv tool install --force git+https://github.com/weselow/docs-rentgen@{OTHER}", out)

    def test_versions_that_cannot_be_compared_are_said_so(self):
        service = self.service(version="dev")
        code, out, _ = self.setup_run(service.url, own="0.1.0")
        self.assertEqual(code, 0)
        self.assertIn("не сравнить", out)

    def test_no_service_fails_without_traceback(self):
        code, out, err = self.setup_run(NOWHERE)
        self.assertEqual(code, 1)
        self.assertIn("недоступен", out)
        self.assertNotIn("Traceback", err)

    def test_without_key_the_key_is_not_checked(self):
        service = self.service()
        code, out, _ = self.setup_run(service.url, env={"RENTGEN_KEY": None})
        self.assertEqual(code, 1)
        self.assertIn("Ключ не проверен", out)
        self.assertEqual(service.requests(), [("GET", "/health")])  # no request with an empty key

    def test_address_without_scheme_is_an_error(self):
        code, _, err = self.setup_run("gpu-host:8080")
        self.assertEqual(code, 2)
        self.assertIn("http://", err)


class ServerVersionTests(unittest.TestCase):
    """docs-rentgen --server: a WARNING when the command and the service differ, the run goes on."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.src = self.tmp / "a.pdf"
        self.src.write_bytes(b"x")

    def run_with(self, own, health=(200, health_json(OTHER), JSON)):
        service = FakeService({
            ("GET", "/health"): [health],
            ("POST", "/jobs"): [(202, job_json("done"), JSON)],
            ("GET", f"/jobs/{JOB}/result"): [(200, zip_bytes({"a/report.json": '{"source": "a.pdf"}'}),
                                              "application/zip")]})
        self.addCleanup(service.close)
        with mock.patch.object(core, "own_version", return_value=own):
            code, out, err = run_cli([self.src, "--server", service.url, "--out", self.tmp / "out"])
        self.assertEqual(service.errors, [])
        return code, err, service.requests()

    def test_other_version_is_a_warning_and_the_run_goes_on(self):
        code, err, requests = self.run_with(SHA)
        self.assertEqual(code, 0)
        self.assertIn("WARNING", err)
        self.assertIn(OTHER[:12], err)
        self.assertIn("uv tool install", err)
        self.assertEqual(requests[0], ("GET", "/health"))

    def test_same_version_is_silent(self):
        code, err, _ = self.run_with(OTHER)
        self.assertEqual((code, err), (0, ""))

    def test_not_installed_from_git_asks_nothing(self):
        code, err, requests = self.run_with("0.1.0")
        self.assertEqual((code, err), (0, ""))
        self.assertNotIn(("GET", "/health"), requests)

    def test_health_failure_does_not_stop_the_run(self):
        code, err, _ = self.run_with(SHA, health=(500, "oops", "text/plain"))
        self.assertEqual((code, err), (0, ""))


class ServerTests(unittest.TestCase):
    """docs-rentgen --server against the stand-in: what goes over the wire and what comes out."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.out = self.tmp / "out"
        self.services = []

    def tearDown(self):
        self.assertEqual([s.errors for s in self.services], [[] for _ in self.services],
                         "the stand-in itself crashed")

    def stand_in(self, service):
        self.services.append(service)
        self.addCleanup(service.close)
        return service

    def service(self, post=None, gets=(), result=None, reply=None):
        """A started stand-in. post: the answer to POST /jobs; gets: the answers of
        GET /jobs/{id} in order (the last one repeats); result: the zip, as bytes or as
        {member: content}; reply: what GET /jobs/{id}/result answers instead of the zip."""
        data = zip_bytes(result) if isinstance(result, dict) else (result or b"")
        return self.stand_in(FakeService({
            ("POST", "/jobs"): [post or (202, job_json("queued", position=2), JSON)],
            ("GET", f"/jobs/{JOB}"): [*gets],
            ("GET", f"/jobs/{JOB}/result"): [reply or (200, data, "application/zip")]}))

    def done(self, files=None, reply=None):
        """(service, source) for a job that is done at the first look, with one report."""
        return self.service(gets=[(200, job_json("done"), JSON)], reply=reply,
                            result=files or {"отчёт/report.json": '{"source": "отчёт.jpg"}'}), \
            self.source()

    def source(self, name="отчёт.jpg"):
        """A file to send: the command does not look inside it."""
        src = self.tmp / "in" / name
        src.parent.mkdir(exist_ok=True)
        src.write_bytes(b"the bytes of " + name.encode("utf-8"))
        return src

    def converted(self, name):
        """What the service makes of one picture: its source file and the folder convert()
        writes for it (a table that agrees, one that does not, text outside the blocks)."""
        src = self.source(name)
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 60, 80), False)
        pix.clear_with(255)
        src.write_bytes(pix.tobytes("jpg"))

        def table(html, top):
            return {"type": "table", "bbox": box(40, top, 500, top + 40), "content": [
                {"type": "table_body", "bbox": box(40, top, 500, top + 40), "content": html}]}

        mj = {"metadata": {"producer": {"name": "mineru", "version": "4.3.0"}},
              "extensions": {"mineru": {"tier": "advanced"}},
              "pages": [{"page_idx": 0, "blocks": [
                  text_block("text", box(40, 120, 400, 160), ": 3"),
                  table("<table><tr><td>1,90</td></tr></table>", 200),
                  table("<table><tr><td>2,69</td></tr></table>", 300)]}]}
        (self.tmp / "zips").mkdir(exist_ok=True)
        z = office_zip(self.tmp / "zips" / (name + ".zip"), {"middle_json.json": json.dumps(mj)})
        ocr = FakeOCR([("Номер помещения 3", (45, 125, 300, 140)), ("1,90", (50, 210, 90, 225)),
                       ("2,70", (50, 310, 90, 325)), ("Надпись вне блоков", (40, 420, 300, 435))])
        return src, convert(src, z, self.tmp / "service" / Path(name).stem, ocr)

    def assert_key_stays_out(self, out, err):
        """The key is in no message, errors included; and no error is a traceback."""
        self.assertNotIn(KEY, out)
        self.assertNotIn(KEY, err)
        self.assertNotIn("Traceback", err)

    # --- the good path ------------------------------------------------------

    def test_server_one_job_then_zip_in_out_and_a_line_per_file(self):
        """All the files go in one job, with the key, tier and text_ocr; the zip's folders
        land in --out as they are; each file gets its JSON line, in the order of the command
        line, made of the report.json in its folder."""
        first, first_report = self.converted("отчёт.jpg")
        second, second_report = self.converted("план.png")
        service = self.service(gets=[(200, job_json("running"), JSON), (200, job_json("done"), JSON)],
                               result=zip_of(self.tmp / "service"))
        code, out, err = run_cli([second, first, "--server", service.url + "/", "--out", self.out,
                                  "--tier", "standard", "--text-ocr", "rapidocr"])
        self.assertEqual((code, err), (0, ""))
        self.assert_key_stays_out(out, err)
        method, path, headers, body = service.got[0]
        self.assertEqual((method, path), ("POST", "/jobs"))
        kind, _, boundary = headers["content-type"].partition("boundary=")
        self.assertTrue(kind.startswith("multipart/form-data"), headers["content-type"])
        self.assertEqual(int(headers["content-length"]), len(body))
        self.assertEqual(multipart(body, boundary),
                         ({"tier": "standard", "text_ocr": "rapidocr"},
                          [(p.name, p.read_bytes()) for p in (second, first)]))
        for _, _, headers, _ in service.got:
            self.assertEqual(headers["authorization"], f"Bearer {KEY}")     # every request
        self.assertEqual(service.requests(), [  # the job stays on the service: no DELETE
            ("POST", "/jobs"), ("GET", f"/jobs/{JOB}"), ("GET", f"/jobs/{JOB}"),
            ("GET", f"/jobs/{JOB}/result")])
        self.assertEqual(out.splitlines()[:3], [f"Задание {JOB}: в очереди, место 2",
                                                f"Задание {JOB}: в работе", f"Задание {JOB}: готово"])
        line = {"pages": 1, "counts": {"ocr": 1, "ocr_pages": 1}, "tables": 2, "tables_flagged": 1,
                "pages_uncovered": 1, "review": 2}
        self.assertEqual([json.loads(text) for text in out.splitlines()[3:]], [
            {"source": "план.png", **line}, {"source": "отчёт.jpg", **line}])
        for report in (first_report, second_report):      # the fixtures are as counted above
            self.assertEqual((report["pages"], len(report["table_checks"]), len(report["review"])),
                             (1, 2, 2))
        self.assertNotIn("merge_s", out)         # report.json has no step times: none invented
        made = sorted(p.relative_to(self.tmp / "service").as_posix()
                      for p in (self.tmp / "service").rglob("*") if p.is_file())
        self.assertIn("отчёт/report.json", made)
        for rel in made:                         # the same folder as before, file for file
            self.assertEqual((self.out / rel).read_bytes(),
                             (self.tmp / "service" / rel).read_bytes(), rel)
        self.assertEqual(sorted(p.relative_to(self.out).as_posix()
                                for p in self.out.rglob("*") if p.is_file()), made)

    def test_server_sends_default_tier_and_text_ocr(self):
        service, src = self.done()
        code, _, err = run_cli([src, "--server", service.url, "--out", self.out])
        self.assertEqual((code, err), (0, ""))
        _, _, headers, body = service.got[0]
        self.assertEqual(multipart(body, headers["content-type"].partition("boundary=")[2]),
                         ({"tier": "advanced", "text_ocr": "paddle-vl"}, [(src.name, src.read_bytes())]))

    def test_server_sends_box_as_a_field(self):
        service, src = self.done()
        code, _, err = run_cli([src, "--server", service.url, "--out", self.out,
                                "--box", "10", "20.5", "300", "400"])
        self.assertEqual((code, err), (0, ""))
        _, _, headers, body = service.got[0]
        fields, _ = multipart(body, headers["content-type"].partition("boundary=")[2])
        self.assertEqual(fields["box"], "10.0 20.5 300.0 400.0")

    def test_box_takes_a_decimal_comma_and_loses_no_digits(self):
        service, src = self.done()
        code, _, err = run_cli([src, "--server", service.url, "--out", self.out,
                                "--box", "1,5", "0", "12345678.125", "10"])
        self.assertEqual((code, err), (0, ""))
        _, _, headers, body = service.got[0]
        fields, _ = multipart(body, headers["content-type"].partition("boundary=")[2])
        self.assertEqual(fields["box"], "1.5 0.0 12345678.125 10.0")

    def test_box_is_checked_before_any_request(self):
        service, src = self.done()
        for box in (["5", "0", "1", "9"], ["0", "0", "nan", "9"]):  # x0 >= x1; not finite
            code, _, err = run_cli([src, "--server", service.url, "--out", self.out, "--box", *box])
            self.assertEqual(code, 2)
            self.assertIn("--box", err)
        code, _, err = run_cli([src, "--mineru-zip", src, "--box", "0", "0", "1", "1"])
        self.assertEqual(code, 2)
        self.assertEqual(service.got, [])

    def test_parse_box_reads_blanks_and_decimal_commas(self):
        self.assertEqual(core.parse_box("1,5  2 3.25\t4"), [1.5, 2.0, 3.25, 4.0])
        for bad in ("1 2 3", "1 2 3 4 5", "a b c d", "3 0 1 1", "0 3 1 1", ""):
            with self.assertRaises(ValueError):
                core.parse_box(bad)

    def test_server_line_has_only_what_report_json_has(self):
        """Numbers the report does not carry are not made up."""
        report = {"schema_version": 1, "source": "отчёт.pdf", "pages": 2}
        service, src = self.done({"отчёт/report.json": json.dumps(report, ensure_ascii=False),
                                  "отчёт/document.md": "# отчёт\n"})
        code, out, err = run_cli([src, "--server", service.url, "--out", self.out])
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.splitlines()[-1], '{"source": "отчёт.pdf", "pages": 2}')

    # --- the job ends without a result --------------------------------------

    def test_server_failed_job_is_exit_1_with_the_code_and_the_message(self):
        for state, fields, printed, text in (
                ("failed", {"error": "parse_failed", "message": "Не удалось разобрать документ"},
                 "ошибка", "ошибка (parse_failed): Не удалось разобрать документ"),
                ("deleted", {}, "удалено", "удалено")):  # deleted on the dashboard while we waited
            with self.subTest(state=state):
                service = self.service(gets=[(200, job_json("running"), JSON),
                                             (200, job_json(state, **fields), JSON)])
                code, out, err = run_cli([self.source(), "--server", service.url, "--out", self.out])
                self.assertEqual(code, 1)
                self.assertIn(text, err)       # the service's code and message, as they are
                self.assert_key_stays_out(out, err)
                self.assertEqual(out.splitlines()[-1], f"Задание {JOB}: {printed}")
                self.assertFalse(any(line.startswith("{") for line in out.splitlines()))
                self.assertEqual(service.requests()[-1], ("GET", f"/jobs/{JOB}"))  # no result asked
                self.assertFalse(self.out.exists())

    def test_server_answer_that_is_no_job_is_an_error(self):
        """No id, or a state docs/SERVICE.md does not have: the run stops with an error, not
        with a question to a job that has no number."""
        for answer in ({"state": "queued", "position": 1}, {"id": JOB, "state": "finished"},
                       [JOB, "queued"]):
            with self.subTest(answer=answer):
                service = self.service(post=(202, json.dumps(answer), JSON))
                code, out, err = run_cli([self.source(), "--server", service.url, "--out", self.out])
                self.assertEqual((code, self.out.exists()), (1, False))
                self.assertIn(str(service.url), err)
                self.assert_key_stays_out(out, err)
                self.assertEqual(service.requests(), [("POST", "/jobs")])

    # --- the service refuses, or does not answer ----------------------------

    def test_server_refusal_carries_the_message_of_the_service(self):
        """400, 401, 409, 413, 503: the service's own words are the error; 401 also says
        where the key comes from."""
        for status, error in ((400, "bad_request"), (401, "unauthorized"), (409, "not_ready"),
                              (413, "too_big"), (503, "queue_full")):
            with self.subTest(status=status):
                message = f"Сообщение сервиса для {status}"
                service = self.service(post=(status, json.dumps(
                    {"error": error, "message": message}, ensure_ascii=False), JSON))
                code, out, err = run_cli([self.source(), "--server", service.url, "--out", self.out])
                self.assertEqual(code, 1)
                self.assertIn(message, err)
                self.assertIn(str(status), err)
                self.assertIn(error, err)
                self.assertEqual("RENTGEN_KEY" in err, status == 401)
                self.assert_key_stays_out(out, err)
                self.assertEqual(service.requests(), [("POST", "/jobs")])  # nothing is retried
                self.assertFalse(self.out.exists())

    def test_server_result_refused_after_done_carries_the_message(self):
        """The zip is gone between «готово» and the download (410): the message, no retry."""
        service, src = self.done(reply=(410, json.dumps(
            {"error": "gone", "message": "Результат удалён"}, ensure_ascii=False), JSON))
        code, out, err = run_cli([src, "--server", service.url, "--out", self.out])
        self.assertEqual((code, self.out.exists()), (1, False))
        self.assertIn("Результат удалён", err)
        self.assert_key_stays_out(out, err)

    def test_server_unreachable_is_a_clear_error_at_once(self):
        """Nobody listens on that port: no waiting, no traceback, the address in the error."""
        with socket.socket() as probe:           # a port that is free now
            probe.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{probe.getsockname()[1]}"
        began = time.monotonic()
        code, out, err = run_cli([self.source(), "--server", url, "--out", self.out])
        self.assertEqual(code, 1)
        self.assertIn(url, err)
        self.assertIn("недоступен", err)
        self.assert_key_stays_out(out, err)
        self.assertLess(time.monotonic() - began, 10)

    def test_server_that_is_not_http_is_a_clear_error(self):
        """Something listens, but it does not speak HTTP (a wrong port): an error too."""
        service = self.stand_in(FakeService({("POST", "/jobs"): [("raw", b"not HTTP\r\n\r\n")]}))
        code, out, err = run_cli([self.source(), "--server", service.url, "--out", self.out])
        self.assertEqual(code, 1)
        self.assertIn(service.url, err)
        self.assert_key_stays_out(out, err)

    def test_server_that_never_answers_is_an_error_at_the_timeout(self):
        """A connection that is accepted and then silence: the request ends at TIMEOUT_S."""
        listener = socket.socket()
        self.addCleanup(listener.close)
        listener.bind(("127.0.0.1", 0))          # listens, but nobody accepts or answers
        listener.listen()
        began = time.monotonic()
        code, out, err = run_cli([self.source(), "--server",
                                  f"http://127.0.0.1:{listener.getsockname()[1]}", "--out", self.out],
                                 timeout=0.5)
        self.assertEqual(code, 1)
        self.assertIn("недоступен", err)
        self.assert_key_stays_out(out, err)
        self.assertLess(time.monotonic() - began, HANG_S)

    # --- polling: a look at the job fails -----------------------------------

    def test_server_one_failed_look_is_tried_again(self):
        """One state request without an answer: a WARNING, the next look goes on."""
        for silent in ("drop", (503, '{"error": "unavailable", "message": "Рестарт"}', JSON)):
            with self.subTest(silent=silent):
                service = self.service(gets=[(200, job_json("running"), JSON), silent,
                                             (200, job_json("done"), JSON)],
                                       result={"отчёт/report.json": '{"source": "отчёт.jpg"}'})
                code, out, err = run_cli([self.source(), "--server", service.url, "--out", self.out])
                self.assertEqual(code, 0)
                self.assertEqual(err.count("WARNING"), 1)
                self.assertEqual(out.splitlines(), [f"Задание {JOB}: в очереди, место 2",
                                                    f"Задание {JOB}: в работе", f"Задание {JOB}: готово",
                                                    '{"source": "отчёт.jpg"}'])
                self.assertEqual(service.requests().count(("GET", f"/jobs/{JOB}")), 3)
                self.assert_key_stays_out(out, err)

    def test_server_three_failed_looks_in_a_row_end_the_wait(self):
        service = self.service(gets=["drop", "drop", "drop", (200, job_json("done"), JSON)])
        code, out, err = run_cli([self.source(), "--server", service.url, "--out", self.out])
        self.assertEqual((code, self.out.exists()), (1, False))
        self.assertEqual(service.requests(), [("POST", "/jobs"),
                                              *(("GET", f"/jobs/{JOB}"),) * 3])   # stopped at three
        self.assertEqual(err.count("WARNING"), 2)              # the first two are told about …
        self.assertIn(f"({core.POLL_FAILS})", err)             # … and the third: that the limit is hit
        self.assertEqual(out.splitlines(), [f"Задание {JOB}: в очереди, место 2"])
        self.assert_key_stays_out(out, err)

    def test_server_two_failed_looks_then_the_job_goes_on(self):
        """Failures in a row are counted, not all failures: one good look resets the count."""
        service = self.service(gets=["drop", "drop", (200, job_json("running"), JSON), "drop",
                                     "drop", (200, job_json("done"), JSON)],
                               result={"отчёт/report.json": '{"source": "отчёт.jpg"}'})
        code, out, err = run_cli([self.source(), "--server", service.url, "--out", self.out])
        self.assertEqual((code, err.count("WARNING")), (0, 4))
        self.assertEqual(out.splitlines()[-1], '{"source": "отчёт.jpg"}')

    # --- the result zip -----------------------------------------------------

    def test_server_zip_with_a_path_outside_out_is_an_error_nothing_written(self):
        """A member that would leave --out makes the whole zip an error: not one member of
        it is written, inside or out."""
        escape = self.tmp / "x"
        names = ["../x", "/x", "a/../../x", *(["C:/x"] if os.name == "nt" else [])]
        zips = [zip_bytes({"отчёт/document.md": "# отчёт\n", name: b"written outside"})
                for name in names]
        # a member with a backslash, as a zip tool on Windows may write it (zipfile itself
        # turns "\" into "/"): the same 4 bytes, so they go in place of the name
        zips.append(zip_bytes({"отчёт/document.md": "# отчёт\n", "..#x": b"written outside"})
                    .replace(b"..#x", b"..\\x"))
        for data in zips:
            member = zipfile.ZipFile(io.BytesIO(data)).namelist()[1]
            with self.subTest(member=member):
                service = self.service(gets=[(200, job_json("done"), JSON)], result=data)
                code, out, err = run_cli([self.source(), "--server", service.url, "--out", self.out])
                self.assertEqual(code, 1)
                self.assertIn(repr(member), err)                  # the member is named
                self.assert_key_stays_out(out, err)
                self.assertFalse(escape.exists())
                self.assertFalse((self.out / "x").exists())
                self.assertFalse(self.out.exists())             # «отчёт» is not written either

    def test_server_redirect_is_an_error_and_is_not_followed(self):
        """A 30x is not followed: urllib would carry the key to the other address."""
        other = self.stand_in(FakeService({}))
        for status in (302, 307):
            for method, path in (("POST", "/jobs"), ("GET", f"/jobs/{JOB}")):
                with self.subTest(status=status, method=method):
                    where = other.url + path
                    redirect = (status, "", JSON, {"Location": where})
                    service = self.service(post=redirect if method == "POST" else None,
                                           gets=[redirect])
                    code, out, err = run_cli([self.source(), "--server", service.url,
                                              "--out", self.out])
                    self.assertEqual(code, 1)
                    self.assertIn(f"перенаправлением на {where}", err)
                    self.assertIn("перенаправления не поддерживаются", err)
                    self.assert_key_stays_out(out, err)
                    self.assertEqual(other.got, [])                  # nothing reached it

    def test_server_out_is_a_file_is_an_error_without_traceback(self):
        """The file system refuses the unpacking: a clear error, not a traceback."""
        self.out.write_bytes(b"i am a file")
        service, src = self.done()
        code, out, err = run_cli([src, "--server", service.url, "--out", self.out])
        self.assertEqual(code, 1)
        self.assertIn("error:", err)
        self.assert_key_stays_out(out, err)

    def test_server_zip_that_is_no_zip_is_an_error(self):
        service, src = self.done(reply=(200, bytes([0x50, 0x4B, 0x03, 0x04]) + b" broken",
                                        "application/zip"))
        code, out, err = run_cli([src, "--server", service.url, "--out", self.out])
        self.assertEqual((code, self.out.exists()), (1, False))
        self.assertIn("zip", err)
        self.assert_key_stays_out(out, err)

    def test_server_folder_without_report_is_a_warning_not_a_line(self):
        service, src = self.done({"отчёт/document.md": "# отчёт\n"})
        code, out, err = run_cli([src, "--server", service.url, "--out", self.out])
        self.assertEqual(code, 0)
        self.assertTrue((self.out / "отчёт" / "document.md").exists())
        self.assertNotIn('{"source"', out)                     # no report: no line made up
        self.assertEqual(err.count("WARNING"), 1)
        self.assertIn("отчёт", err)

    def test_server_zip_names_with_spaces_and_non_ascii_are_fine(self):
        """The names the service really writes: a stem with spaces and Cyrillic, images inside."""
        service, _ = self.done({"отчёт (копия)/report.json": '{"source": "отчёт (копия).pdf"}',
                                  "отчёт (копия)/document.md": "# x\n",
                                  "отчёт (копия)/images/page 0.jpg": b"jpg"})
        src = self.source("отчёт (копия).pdf")
        code, out, err = run_cli([src, "--server", service.url, "--out", self.out])
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.splitlines()[-1], '{"source": "отчёт (копия).pdf"}')
        self.assertEqual((self.out / "отчёт (копия)" / "images" / "page 0.jpg").read_bytes(), b"jpg")
