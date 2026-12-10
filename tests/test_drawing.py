"""docs_rentgen.drawing: inventory of the model of a DXF file. DXF files are built here by ezdxf."""
from __future__ import annotations

import re
import json
import tempfile
import unittest
from pathlib import Path

try:
    import ezdxf
except ImportError:  # ezdxf lives in the "service" group
    ezdxf = None
if ezdxf:  # outside the try: a broken drawing.py must fail the tests, not skip them
    from docs_rentgen import drawing
    from ezdxf.audit import ErrorEntry

E = 2292000.0  # MSK-like coordinates: metres while $INSUNITS says millimetres
N = 503000.0


@unittest.skipUnless(ezdxf, "ezdxf is not installed (pip install -e .[service])")
class DrawingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, fill, name="plan.dxf"):
        doc = ezdxf.new("R2018", setup=True)
        doc.header["$INSUNITS"] = 4
        doc.layers.add("ТЕКСТ", color=3)
        doc.layers.add("ВЫКЛ", color=5).off()
        fill(doc, doc.modelspace())
        path = self.dir / name
        doc.saveas(path)
        return path

    def run_convert(self, path, name=None):
        out = self.dir / "out"
        report = drawing.convert(path, out, name)
        return report, (out / "document.md").read_text(encoding="utf-8"), \
            (out / "review.md").read_text(encoding="utf-8"), out

    def test_extruded_text_is_placed_in_wcs(self):
        def fill(doc, msp):
            msp.add_text("Колодец", dxfattribs={"layer": "ТЕКСТ", "extrusion": (0, 0, -1),
                                                "insert": (-E, N)})
        report, md, _, _ = self.run_convert(self.build(fill))
        self.assertIn("2292000.000, 503000.000", md)  # the OCS point with -X is flipped back
        self.assertNotIn("-2292000", md)

    def box_plan(self):
        def fill(doc, msp):
            msp.add_text("Внутри", dxfattribs={"insert": (5, 5)})
            msp.add_text("Снаружи", dxfattribs={"insert": (500, 500)})
            msp.add_line((-50, 50), (150, 50))  # no vertex inside the box, the object crosses it
        return self.build(fill)

    def test_box_keeps_the_objects_whose_extent_meets_it(self):
        out = self.dir / "out"
        report = drawing.convert(self.box_plan(), out, box=[0, 0, 100, 100])
        md = (out / "document.md").read_text(encoding="utf-8")
        self.assertIn("Внутри", md)
        self.assertNotIn("Снаружи", md)  # outside the box
        self.assertEqual((report["box"], report["dxf"]["objects"]), ([0, 0, 100, 100], 2))  # text + the crossing line
        self.assertIn("Рамка: 0, 0 — 100, 100", md)
        self.assertNotIn("Снаружи", (out / "blocks.jsonl").read_text(encoding="utf-8"))

    def test_box_with_no_object_is_a_doubt_in_review(self):
        report, md, review, _ = self.run_box([1000, 1000, 2000, 2000])
        self.assertIn("нет ни одного объекта модели", review)
        self.assertEqual(report["dxf"]["objects"], 0)

    def run_box(self, box):
        out = self.dir / "out"
        report = drawing.convert(self.box_plan(), out, box=box)
        return report, (out / "document.md").read_text(encoding="utf-8"), \
            (out / "review.md").read_text(encoding="utf-8"), out

    def test_box_with_no_object_is_counted_in_the_summary_of_review(self):
        _, _, review, _ = self.run_box([1000, 1000, 2000, 2000])
        self.assertIn("| box | 1 |", review)  # the summary by kind, not only the row below it

    def test_without_a_box_everything_stays_and_nothing_about_a_box_is_written(self):
        report, md, review, _ = self.run_convert(self.box_plan())
        self.assertIn("Снаружи", md)
        self.assertEqual(report["dxf"]["objects"], 3)
        self.assertNotIn("Рамка", md)
        self.assertNotIn("box", report)
        self.assertNotIn("box", report["dxf"])
        self.assertNotIn("нет ни одного объекта", review)

    def test_box_cuts_the_model_stamps_but_every_sheet_keeps_its_own(self):
        u = 100
        a, b, c = (E, N), (E + 2_000 * u, N), (E + 2_200 * u, N)
        def fill(doc, msp):
            self.form3(msp, *a, u, code="12-34-ВК", sheet="1")
            self.form3(msp, *b, u, code="12-34-НК", sheet="2")
            self.form3(msp, *c, u, code="12-34-ДР", sheet="9", sheets="9")
            for name, (x, y) in (("1", a), ("2", b)):
                self.look_at(self.sheet(doc, name), x - 100 * u, y + 100 * u, u)
        path = self.build(fill)
        report = drawing.convert(path, self.dir / "out", box=[a[0] - 50_000, a[1] - 50_000, a[0] + 50_000, a[1] + 50_000])
        self.assertEqual([m["fields"]["шифр"] for m in report["model_stamps"]], ["12-34-ВК"])
        stamps = {s["name"]: s["stamp"]["fields"]["шифр"] for s in report["sheets"] if s["name"] in "12"}
        self.assertEqual(stamps, {"1": "12-34-ВК", "2": "12-34-НК"})  # the sheets are not cut by the box
        review = (self.dir / "out" / "review.md").read_text(encoding="utf-8")
        self.assertNotIn("12-34-ДР", review)  # a stamp the box cut off is not named as unmatched
        self.assertNotIn("к листам не привязаны", review)

    def test_a_title_block_without_extent_is_kept_by_its_point(self):
        stamp = {"box": None, "at": [5, 5]}
        self.assertTrue(drawing.hit(stamp, [0, 0, 10, 10]))
        self.assertFalse(drawing.hit(stamp, [20, 20, 30, 30]))
        self.assertTrue(drawing.hit({"box": [0, 0, 1, 1], "at": [0.5, 0.5]}, [1, 1, 2, 2]))  # touching extent

    def test_no_box_and_an_absent_box_give_the_same_bytes(self):
        path = self.box_plan()
        drawing.convert(path, self.dir / "plain")
        drawing.convert(path, self.dir / "none", box=None)
        names = ("document.md", "report.json", "blocks.jsonl", "review.md")
        for name in names:
            self.assertEqual((self.dir / "plain" / name).read_bytes(), (self.dir / "none" / name).read_bytes(), name)
        self.assertEqual({p.name for p in (self.dir / "plain").iterdir()}, {p.name for p in (self.dir / "none").iterdir()})

    def test_box_is_written_as_plain_digits_without_an_exponent(self):
        box = [2291950.5, 503050.0, 2292050.0, 503150.1234]
        report = drawing.convert(self.box_plan(), self.dir / "out", box=box)
        md = (self.dir / "out" / "document.md").read_text(encoding="utf-8")
        review = (self.dir / "out" / "review.md").read_text(encoding="utf-8")
        self.assertIn("Рамка: 2291950.5, 503050 — 2292050, 503150.123", md)
        self.assertIn("в рамке 2291950.5, 503050 — 2292050, 503150.123 нет ни одного", review)  # no object there
        self.assertNotIn("e+", md + review)

    def test_header_keeps_units_as_written_with_extents(self):
        def fill(doc, msp):
            msp.add_line((E, N), (E + 100, N + 50))
        report, md, _, _ = self.run_convert(self.build(fill))
        self.assertEqual(report["dxf"]["insunits"], 4)
        self.assertIn("| $INSUNITS | 4 (мм) — как записано в файле", md)  # not converted to metres
        self.assertIn("X 2292000.000 … 2292100.000, Y 503000.000 … 503050.000", md)
        self.assertIn("AC1032", md)

    def test_xdata_from_dwg2dxf_is_dropped_before_reading(self):
        def fill(doc, msp):
            line = msp.add_line((0, 0), (10, 0))
            line.set_xdata("ACAD", [(1000, "x"), (1070, 5), (1040, 1.5)])
        path = self.build(fill)
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace("1001\nACAD\n", "1001\nACAD\n1071\nbroken\n", 1),
                        encoding="utf-8")  # a long with a text value: what ezdxf 1.4 fails on
        report, md, _, _ = self.run_convert(path)
        self.assertGreaterEqual(report["dxf"]["xdata_dropped"], 4)
        self.assertEqual(report["counts"], {"LINE": 1})

    def test_cp1251_file_is_read(self):
        def fill(doc, msp):
            msp.add_text("Труба", dxfattribs={"insert": (1, 1)})
        doc_path = self.dir / "old.dxf"
        doc = ezdxf.new("R2000")
        doc.encoding = "cp1251"  # writes $DWGCODEPAGE ANSI_1251 and the bytes in it
        fill(doc, doc.modelspace())
        doc.saveas(doc_path)
        self.assertRaises(UnicodeDecodeError, doc_path.read_bytes().decode, "utf-8")
        report, md, review, _ = self.run_convert(doc_path)
        self.assertIn("| Труба |", md)
        self.assertEqual(report["dxf"]["read_as"], "cp1251")
        self.assertNotIn("garbled", review)

    def mtext_bytes(self, text):
        """UTF-8 DXF with one MTEXT whose text sits in group 1, and its bytes."""
        def fill(doc, msp):
            msp.add_mtext(text, dxfattribs={"layer": "ТЕКСТ"})
        path = self.build(fill)
        return path, path.read_bytes()

    def test_mtext_chunk_cut_inside_a_cyrillic_letter_is_joined(self):
        # LibreDWG cuts a long MTEXT every 250 bytes: group 3 ends with a lead byte, the next starts with its pair
        text = "Колодец канализационный"
        path, data = self.mtext_bytes(text)
        raw = text.encode("utf-8")
        nl = b"\r\n" if b"\r\n" in data else b"\n"
        whole = b"1" + nl + raw + nl
        self.assertEqual(data.count(whole), 1)
        cut = b"3" + nl + raw[:5] + nl + b"1" + nl + raw[5:] + nl  # 5 bytes: the 3rd letter is cut
        path.write_bytes(data.replace(whole, cut))
        self.assertRaises(UnicodeDecodeError, path.read_bytes().decode, "utf-8")
        report, md, review, _ = self.run_convert(path)
        self.assertIn(text, md)
        self.assertEqual(report["dxf"]["read_as"], "utf-8")
        self.assertNotIn("garbled", review)

    def test_mtext_chunk_cut_inside_a_unicode_code_is_joined(self):
        # an old DXF (cp1252) holds Cyrillic as \\U+XXXX; LibreDWG may cut the code between chunks
        for cut_at in (len(b"\\U+0422\\U"), len(b"\\U+0422\\U+"), len(b"\\U+0422\\U+04"), len(b"\\U+0422\\U+044")):
            doc = ezdxf.new("R2000")
            doc.modelspace().add_mtext("Тр")
            path = self.dir / "old.dxf"
            doc.saveas(path)
            data = path.read_bytes()
            nl = b"\r\n" if b"\r\n" in data else b"\n"
            whole = b"1" + nl + b"\\U+0422\\U+0440" + nl
            self.assertEqual(data.count(whole), 1)
            value = b"\\U+0422\\U+0440"
            cut = b"3" + nl + value[:cut_at] + nl + b"1" + nl + value[cut_at:] + nl
            path.write_bytes(data.replace(whole, cut))
            report, md, review, _ = self.run_convert(path)
            self.assertIn("Тр", md)
            self.assertIn("Всё прочитано.", md)  # no repair or read error
            self.assertEqual(report["dxf"]["read_as"], "cp1252")
            self.assertNotIn("garbled", review)

    def test_single_continuation_byte_in_utf8_file_does_not_turn_it_to_cp1251(self):
        path, data = self.mtext_bytes("Труба » Колодец")
        path.write_bytes(data.replace("»".encode("utf-8"), b"\xbb"))  # 0xBB without its 0xC2
        report, md, review, _ = self.run_convert(path)
        self.assertEqual(report["dxf"]["read_as"], "utf-8")
        self.assertIn("Труба", md)
        self.assertIn("garbled", review)

    def headerless(self, text, drop, encoding="utf-8"):
        """DXF with one text; drop: the header variable removed from an R2018 file, or None for a
        hand-written old-style file with no HEADER at all."""
        if drop is None:
            s = f"0\nSECTION\n2\nENTITIES\n0\nTEXT\n8\n0\n10\n1.0\n20\n2.0\n30\n0.0\n40\n2.5\n1\n{text}\n0\nENDSEC\n0\nEOF\n"
            path = self.dir / "nohead.dxf"
        else:
            path, data = self.mtext_bytes(text)
            s, n = re.subn(r"  9\r?\n\$" + drop + r"\r?\n *\d+\r?\n[^\r\n]*\r?\n", "", data.decode("utf-8"), count=1)
            self.assertEqual(n, 1)
        path.write_bytes(s.encode(encoding))
        return path

    def test_r2018_without_codepage_is_read_as_utf8_and_a_doubt(self):
        report, md, review, _ = self.run_convert(self.headerless("Колодец канализационный", "DWGCODEPAGE"))
        self.assertIn("Колодец канализационный", md)
        self.assertEqual(report["dxf"]["read_as"], "utf-8")
        self.assertIn("кодировка не указана в заголовке, прочитано как utf-8", review)

    def test_dxf_without_header_in_utf8_is_read_right(self):
        report, md, review, _ = self.run_convert(self.headerless("Колодец канализационный", None))
        self.assertIn("Колодец канализационный", md)
        self.assertIn("кодировка не указана в заголовке", review)

    def test_dxf_without_header_in_cp1251_is_read_right(self):
        report, md, review, _ = self.run_convert(self.headerless("Колодец канализационный", None, "cp1251"))
        self.assertIn("Колодец канализационный", md)
        self.assertEqual(report["dxf"]["read_as"], "cp1251")
        self.assertIn("кодировка не указана в заголовке, прочитано как cp1251", review)

    def test_dxf_with_both_variables_has_no_encoding_doubt(self):
        _, _, review, _ = self.run_convert(self.mtext_bytes("Труба")[0])
        self.assertNotIn("кодировка не указана", review)

    def test_old_dxf_is_read_in_its_code_page_not_as_utf8(self):
        doc_path = self.dir / "old1252.dxf"
        doc = ezdxf.new("R2000")
        doc.modelspace().add_text("Café", dxfattribs={"insert": (1, 1)})  # new() is cp1252
        doc.saveas(doc_path)
        report, md, review, _ = self.run_convert(doc_path)
        self.assertEqual(report["dxf"]["read_as"], "cp1252")
        self.assertIn("| Café |", md)

    def test_bytes_that_read_in_no_encoding_are_replaced_and_a_doubt(self):
        path, data = self.mtext_bytes("Труба ХХ")
        raw = "ХХ".encode("utf-8")
        path.write_bytes(data.replace(raw, b"\x98\x98"))  # 0x98 is undefined in CP1251, not UTF-8
        report, md, review, _ = self.run_convert(path)
        self.assertIn("Труба", md)
        self.assertIn("garbled", review)
        self.assertIn("заменено", review)

    def test_binary_dxf_is_an_explicit_error(self):
        path = self.dir / "bin.dxf"
        path.write_bytes(b"AutoCAD Binary DXF\r\n\x1a\x00")
        with self.assertRaisesRegex(ValueError, "binary DXF"):
            drawing.convert(path, self.dir / "out")

    def test_block_with_attributes_and_inner_text(self):
        def fill(doc, msp):
            block = doc.blocks.new("КОЛОДЕЦ")
            block.add_circle((0, 0), 1)
            block.add_text("К-1", dxfattribs={"insert": (2, 0)})
            block.add_attdef("НОМЕР", (0, -2))
            ref = msp.add_blockref("КОЛОДЕЦ", (E, N), dxfattribs={"rotation": 90})
            ref.add_auto_attribs({"НОМЕР": "КК-7"})
        report, md, _, out = self.run_convert(self.build(fill))
        self.assertIn("| КОЛОДЕЦ | 0 | 2292000.000, 503000.000 | 90.0 | 1 × 1 | НОМЕР=КК-7 |", md)
        self.assertIn("| К-1 |", md)  # text inside the block, opened by virtual_entities
        self.assertIn("КОЛОДЕЦ / НОМЕР", md)
        self.assertIn("2292000.000, 503002.000", md)  # inner text turned with the block
        record = json.loads((out / "blocks.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(record["attribs"], {"НОМЕР": "КК-7"})

    def test_dimension_measurement_and_text(self):
        def fill(doc, msp):
            dim = msp.add_linear_dim(base=(0, 5), p1=(0, 0), p2=(12.5, 0), text="<> мм")
            dim.render()
        report, md, _, _ = self.run_convert(self.build(fill))
        self.assertIn("| линейный | 12.5 | мм |", md)

    def test_image_on_missing_disk_is_listed_unread(self):
        def fill(doc, msp):
            image_def = doc.add_image_def(filename=r"Z:\\подоснова\\план.tif", size_in_pixel=(100, 100))
            msp.add_image(image_def, insert=(0, 0), size_in_units=(10, 10))
        report, md, review, _ = self.run_convert(self.build(fill))
        self.assertIn("## Не прочитано", md)
        self.assertIn("план.tif", md)  # the raster's path, not a crash
        self.assertIn("unread", review)

    def test_levels_and_diameters_are_listed_apart(self):
        def fill(doc, msp):
            for i, text in enumerate(["163,51", "+3,5", "-1,7", "d325", "Ду300", "ф63", "Колодец"]):
                msp.add_text(text, dxfattribs={"insert": (i, 0)})
        report, md, _, _ = self.run_convert(self.build(fill))
        levels = md.split("## Отметки")[1].split("## Диаметры")[0]
        diameters = md.split("## Диаметры")[1].split("## Блоки")[0]
        for text in ("163,51", "+3,5", "-1,7"):
            self.assertIn(f"| {text} |", levels)
        for text in ("d325", "Ду300", "ф63"):
            self.assertIn(f"| {text} |", diameters)
        self.assertNotIn("Колодец", levels + diameters)
        self.assertEqual(report["levels"], 3)

    def test_layers_with_state_and_counts(self):
        def fill(doc, msp):
            msp.add_line((0, 0), (1, 0), dxfattribs={"layer": "ВЫКЛ"})
            msp.add_text("а", dxfattribs={"layer": "ТЕКСТ"})
        report, md, _, _ = self.run_convert(self.build(fill))
        self.assertIn("| ВЫКЛ | 5 | нет | нет | LINE 1 |", md)
        self.assertIn("| ТЕКСТ | 3 | да | нет | TEXT 1 |", md)

    def test_polyline_length_area_and_ends(self):
        def fill(doc, msp):
            msp.add_lwpolyline([(0, 0), (4, 0), (4, 3), (0, 3)], close=True)
            msp.add_lwpolyline([(0, 0, 0, 0, 1), (2, 0)], format="xyseb")  # half circle, r=1
        report, md, _, out = self.run_convert(self.build(fill))
        self.assertIn("| LWPOLYLINE | 0 | 4 | 14.0 | да | 12.0 | 0.000, 0.000 | 0.000, 3.000 |", md)
        self.assertIn("| 3.142 |", md)  # the arc of the bulge, not its chord
        record = json.loads((out / "blocks.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(len(record["vertices"]), 4)

    def test_line_separator_inside_text_keeps_pairs(self):
        def fill(doc, msp):
            msp.add_text("а\u2028б\x0cв\x1cг\x85д", dxfattribs={"insert": (0, 0)})
            msp.add_line((0, 0), (1, 0))
        report, md, _, _ = self.run_convert(self.build(fill))
        self.assertEqual(report["counts"], {"TEXT": 1, "LINE": 1})  # pairs not shifted by splitlines
        self.assertIn("| а б в г д |", md)  # the whole text, its separators shown as spaces

    def test_circle_of_two_bulged_vertices_has_area(self):
        def fill(doc, msp):
            msp.add_lwpolyline([(0, 0, 0, 0, 1), (2, 0, 0, 0, 1)], format="xyseb", close=True)
        report, md, _, _ = self.run_convert(self.build(fill))
        self.assertIn("| LWPOLYLINE | 0 | 2 | 6.283 | да | 3.142 |", md)  # a well drawn as a circle

    def test_audit_fixes_fold_by_code(self):
        fixes = [ErrorEntry(1, f"Removed invalid key k{i} in DICTIONARY") for i in range(366)]
        fixes.append(ErrorEntry(2, "Reset color"))
        errors = [ErrorEntry(3, "Broken A"), ErrorEntry(3, "Broken B")]
        rows = [r["reason"] for r in drawing.audit_doubts(type("A", (), {"fixes": fixes, "errors": errors}))]
        self.assertEqual(len(rows), 4)  # two errors one by one, fixes one row per code
        folded = next(r for r in rows if "k0" in r)
        self.assertIn("366", folded)
        self.assertIn("k1", folded)
        self.assertNotIn("k2", folded)  # one or two examples, not the whole list
        self.assertTrue(any("Broken A" in r for r in rows) and any("Broken B" in r for r in rows))

    def test_object_far_from_the_model_is_a_doubt(self):
        def fill(doc, msp):
            for i in range(8):
                msp.add_line((E + i, N), (E + i, N + 1))
            msp.add_text("забыт", dxfattribs={"insert": (0, 0)})
        report, md, review, _ = self.run_convert(self.build(fill))
        self.assertIn("outside", review)
        self.assertIn("X 2292000.000 … 2292007.000", md)  # main extents leave the stray text out

    def test_garbled_text_is_a_doubt(self):
        def fill(doc, msp):
            msp.add_text("РџСЂРѕРµРєС‚", dxfattribs={"insert": (0, 0)})  # «Проект» UTF-8 read as CP1251
            msp.add_text("Проект", dxfattribs={"insert": (1, 0)})
        report, _, review, _ = self.run_convert(self.build(fill))
        kinds = [d["kind"] for d in report["review"]]
        self.assertEqual(kinds.count("garbled"), 1)
        self.assertIn("РџСЂРѕРµРєС‚", review)

    def test_cut_unicode_escape_at_end_of_value_is_read_with_a_doubt(self):
        def fill(doc, msp):
            msp.add_text("первый ЯЯЯ", dxfattribs={"insert": (0, 0)})
            msp.add_mtext("второй ЯЯЯ", dxfattribs={"insert": (1, 0)})
        path = self.build(fill)
        data = path.read_bytes().replace("первый ЯЯЯ".encode(), b"first \\U+").replace(
            "второй ЯЯЯ".encode(), b"second \\U+04")  # LibreDWG cut the strings inside the code
        path.write_bytes(data)
        report, md, review, _ = self.run_convert(path)
        self.assertIn("first \ufffd", md)
        self.assertIn("second \ufffd04", md)
        self.assertIn("обрезанных кодов", review)
        self.assertIn(": 2", review)  # both places counted

    def test_stray_lines_inside_a_value_from_dwg2dxf_are_glued_with_a_doubt(self):
        # dwg2dxf 0.14 writes memory garbage after ^J of a text; a real line break in it shifts the pairs
        def fill(doc, msp):
            msp.add_text("Колодец", dxfattribs={"insert": (0, 0)})
            msp.add_text("Труба", dxfattribs={"insert": (5, 0)})
        path = self.build(fill)
        data = path.read_bytes()
        nl = b"\r\n" if b"\r\n" in data else b"\n"
        value = "Колодец".encode() + nl
        self.assertEqual(data.count(value), 1)
        path.write_bytes(data.replace(value, value + b"\r" + nl + "мусор".encode() + nl))
        self.assertRaises(ezdxf.DXFStructureError, ezdxf.recover.readfile, path)  # as it was before the fix
        report, md, review, _ = self.run_convert(path)
        self.assertIn("| Колодецмусор |", md)  # the fragment joins the value it broke off from
        self.assertIn("| Труба |", md)  # the pairs after it are in step again
        self.assertIn("лишних строк внутри значений", review)
        self.assertIn(": 2", review)  # the lone \r and the fragment

    def test_outputs_and_report_fields(self):
        def fill(doc, msp):
            msp.add_text("а")
        report, md, review, out = self.run_convert(self.build(fill), name="Чертёж.dxf")
        self.assertEqual(sorted(p.name for p in out.iterdir() if p.name != "images"),  # pictures: test_drawing_images
                         ["blocks.jsonl", "document.md", "report.json", "review.md"])
        self.assertTrue(md.startswith("# Чертёж.dxf"))
        self.assertIn("# Проверить по файлу: Чертёж.dxf", review)
        saved = json.loads((out / "report.json").read_text(encoding="utf-8"))
        self.assertEqual((saved["pages"], saved["counts"], saved["source"]), (1, {"TEXT": 1}, "Чертёж.dxf"))  # the empty Layout1 of ezdxf.new is no page
        self.assertIn("review", saved)

    # --- sheets, viewports, the title block (docs-rentgen-gis.5) ---

    def form3(self, space, sx, sy, u=1.0, code="12-34-ГП", sheet="2", sheets="5", captions=3):
        """A title block of ГОСТ Р 21.101 form 3 as plain TEXT, u units per mm, by the caption «Стадия»
        at sx, sy: captions and values where the real drawings have them (dx, dy in mm)."""
        def put(text, dx, dy, h=2.5):
            space.add_text(text, height=h * u, dxfattribs={"insert": (sx + dx * u, sy + dy * u)})
        for dx, text in ((-135, "Изм."), (-124, "Кол.уч."), (-113, "Лист"), (-102, "№ док."), (-92, "Подп."), (-81, "Дата")):
            put(text, dx, 5)
        put("Разраб.", -135, -4.4)
        put("Петров", -113, -4.4)
        for dx, text in ((0, "Стадия"), (16.6, "Лист"), (32.5, "Листов"))[:captions]:
            put(text, dx, 0)
        for dx, text in ((4.7, "П"), (19, sheet), (33.5, sheets)):
            if text:
                put(text, dx, -4.4)
        put(code, -15, 24, 5)
        put("Наружные сети водопровода", -12, 11, 3.5)
        put("Водоснабжение", -37, -3.6, 3.5)
        put("План сетей М 1:500", -37, -18.6, 3.5)
        put("ООО Проектная", 1.5, -19.7, 3.5)
        put("Формат А1", 18, -30)

    def sheet(self, doc, name, size=(841, 594)):
        layout = doc.layouts.new(name)
        layout.page_setup(size=size, margins=(0, 0, 0, 0), units="mm")
        return layout

    def look_at(self, layout, x, y, u):
        """A working viewport of a sheet onto the model around x, y: 400 × 300 mm of paper, the size
        in odd units as LibreDWG writes it (only the ratio of the sides holds)."""
        layout.add_viewport(center=(420, 297), size=(191534, 143650.5), view_center_point=(x, y),
                            view_height=300 * u)

    def stamp_rows(self, md, sheet):
        return md.split(f"<!-- лист «{sheet}» -->")[1].split("<!--")[0]

    def test_sheets_are_sections_and_listed_in_the_header(self):
        def fill(doc, msp):
            msp.add_line((0, 0), (10, 0))
            self.sheet(doc, "Лист 1").add_line((0, 0), (5, 5))
            self.sheet(doc, "Лист 2")
        report, md, _, out = self.run_convert(self.build(fill))
        self.assertIn("<!-- лист «Лист 1» -->", md)
        self.assertIn("<!-- лист «Лист 2» -->", md)
        self.assertIn("<!-- модель -->", md)
        self.assertNotIn("<!-- лист «Model» -->", md)
        self.assertIn("Лист 1, Лист 2", md.split("## Заголовок")[1].split("<!--")[0])  # the list of sheets
        self.assertLess(md.index("<!-- лист «Лист 1» -->"), md.index("<!-- лист «Лист 2» -->"))
        self.assertEqual(report["pages"], 2)  # «Лист 1» + the model; the empty «Лист 2» and Layout1 are no pages
        spaces = {json.loads(l)["space"] for l in (out / "blocks.jsonl").read_text(encoding="utf-8").splitlines()}
        self.assertIn("Лист 1", spaces)  # objects of a sheet are in blocks.jsonl too

    def test_numbered_sheets_are_not_mcp_pages(self):
        def fill(doc, msp):
            self.sheet(doc, "1").add_text("Примечание", dxfattribs={"insert": (10, 10)})
        report, md, review, _ = self.run_convert(self.build(fill))
        self.assertIn("<!-- лист «1» -->", md)
        mcp_page = re.compile(r"^<!-- (?:стр\.|раздел|лист) (\d+) -->[ \t]*$", re.M)  # service/mcp.py PAGE_MARK
        self.assertIsNone(mcp_page.search(md))  # MCP reads the drawing as one page, as before sheets
        self.assertIn("| лист «1» |", review)
        self.assertNotRegex(review, r"(?m)^\| \d+ \|")  # service/mcp.py REVIEW_ROW: no row taken for a page
        self.assertIn("`<!-- лист «имя» -->` и `<!-- модель -->`", review)  # the head names both marks

    def test_viewport_center_size_and_scale(self):
        def fill(doc, msp):
            layout = self.sheet(doc, "Лист 1")
            layout.add_viewport(center=(400, 300), size=(800, 500), view_center_point=(E, N), view_height=250000)
        report, md, _, _ = self.run_convert(self.build(fill))
        part = self.stamp_rows(md, "Лист 1")
        self.assertIn("### Видовые экраны", part)
        self.assertIn("| 400.000, 300.000 | 800 × 500 | 2292000.000, 503000.000 | 250000 | 1 : 500 |", part)
        vp = report["sheets"][-1]["viewports"][0]
        self.assertEqual(vp["model_box"], [E - 200000, N - 125000, E + 200000, N + 125000])

    def test_paper_viewport_of_a_sheet_never_opened_in_cad_is_not_a_working_one(self):
        def fill(doc, msp):
            msp.add_line((E, N), (E + 100, N))
            work = self.sheet(doc, "Лист 1")
            work.add_viewport(center=(400, 300), size=(800, 500), view_center_point=(E, N), view_height=250000)
            self.sheet(doc, "Лист 2")  # nothing but the paper itself
            for layout in (work, doc.layouts.get("Лист 2")):
                for v in layout.viewports():
                    v.dxf.id = 0  # a sheet never opened in CAD may keep 0 in all ids
        report, md, _, _ = self.run_convert(self.build(fill))
        sheets = {s["name"]: s for s in report["sheets"]}
        self.assertEqual([v["size"] for v in sheets["Лист 1"]["viewports"]], [[800, 500]])  # the paper is not counted
        self.assertIn("Рабочих: 1", self.stamp_rows(md, "Лист 1"))
        self.assertEqual(sheets["Лист 2"]["viewports"], [])
        self.assertEqual(report["pages"], 2)  # «Лист 2» is empty: the model and «Лист 1» only

    def test_stamp_from_block_attributes_on_sheet(self):
        tags = {"ШИФР_ЧЕРТЕЖА": "12-34-НВ", "НАИМЕНОВАНИЕ_ОБЪЕКТА": "Склад", "НАЗВАНИЕ_ЧЕРТЕЖА": "План сетей",
                "СТАДИЯ": "Р", "ЛИСТ": "3", "ЛИСТОВ": "7", "ФОРМАТ": "А3"}
        def fill(doc, msp):
            block = doc.blocks.new("ШТАМП")
            for i, tag in enumerate(tags):
                block.add_attdef(tag, (0, i * 5))
            layout = self.sheet(doc, "Лист 1", (420, 297))
            layout.add_blockref("ШТАМП", (230, 5)).add_auto_attribs(tags)
        report, md, review, _ = self.run_convert(self.build(fill))
        part = self.stamp_rows(md, "Лист 1")
        self.assertIn("блок ШТАМП", part)
        for row in ("| Шифр | 12-34-НВ |", "| Наименование объекта | Склад |", "| Название листа | План сетей |",
                    "| Стадия | Р |", "| Лист | 3 |", "| Листов | 7 |", "| Формат | А3 |"):
            self.assertIn(row, part)
        self.assertEqual(report["sheets"][-1]["stamp"]["fields"]["листов"], "7")
        self.assertNotIn("штамп не найден", review)

    def test_stamp_from_plain_texts_on_sheet(self):
        def fill(doc, msp):
            self.form3(self.sheet(doc, "Лист 1"), 787, 41)
        report, md, review, _ = self.run_convert(self.build(fill))
        stamp = self.stamp_rows(md, "Лист 1").split("### Штамп")[1].split("###")[0]
        for row in ("| Шифр | 12-34-ГП |", "| Наименование объекта | Наружные сети водопровода |",
                    "| Раздел | Водоснабжение |", "| Название листа | План сетей М 1:500 |", "| Стадия | П |",
                    "| Лист | 2 |", "| Листов | 5 |", "| Формат | А1 |"):
            self.assertIn(row, stamp)
        self.assertNotIn("Петров", stamp)  # signatures are not fields
        self.assertNotIn("ООО Проектная", stamp)  # nor the organisation

    def test_each_sheet_gets_the_stamp_its_viewport_shows(self):
        u = 100  # the model in hundredths of a millimetre, as on the real drawings
        a, b, c = (E, N), (E + 2_000 * u, N), (E + 2_200 * u, N)  # «Стадия» of three frames; c is beside b
        def fill(doc, msp):
            self.form3(msp, *a, u, code="12-34-ВК", sheet="1")
            self.form3(msp, *b, u, code="12-34-НК", sheet="2", sheets="")  # «Листов» left empty
            self.form3(msp, *c, u, code="12-34-ДР", sheet="9", sheets="9")  # shown by no sheet
            for name, (x, y) in (("1", a), ("2", b), ("3", (E - 5_000 * u, N))):  # «3» looks at an empty place
                self.look_at(self.sheet(doc, name), x - 100 * u, y + 100 * u, u)
        report, md, review, _ = self.run_convert(self.build(fill))
        stamps = {s["name"]: s["stamp"] for s in report["sheets"] if s["name"] in "123"}
        self.assertEqual(stamps["1"]["fields"]["шифр"], "12-34-ВК")
        self.assertEqual(stamps["2"]["fields"]["шифр"], "12-34-НК")
        self.assertNotIn("листов", stamps["2"]["fields"])  # empty is empty: never the neighbour's «9»
        self.assertEqual(stamps["2"]["fields"]["лист"], "2")
        self.assertIsNone(stamps["3"])  # nothing inside its view: not found, not the nearest one
        rows = [(d["page"], d["reason"]) for d in report["review"] if d["kind"] == "stamp"]
        self.assertIn(("лист «3»", rows[0][1]), rows)
        self.assertIn(("модель", "штампов в модели: 1, к листам не привязаны"), rows)  # only the frame «ДР»
        self.assertIn("12-34-ДР", review)
        self.assertEqual(len(report["model_stamps"]), 3)

    def test_blank_sheets_showing_the_whole_model_get_no_stamp(self):
        u = 100
        frames = ((E + 2_000 * u, "КОД-3", "3"), (E, "КОД-1", "1"), (E + 1_000 * u, "КОД-2", "2"))
        def fill(doc, msp):
            for x, code, number in frames:
                self.form3(msp, x, N, u, code=code, sheet=number, sheets="3")
            for name in ("Лист1", "Лист2"):  # blank tabs: both look at the whole model
                self.sheet(doc, name).add_viewport(center=(420, 297), size=(191534, 143650.5),
                                                  view_center_point=(E + 1_000 * u, N), view_height=3_000 * u)
        report, md, review, _ = self.run_convert(self.build(fill))
        self.assertEqual([s["stamp"] for s in report["sheets"] if s["name"].startswith("Лист")], [None, None])
        self.assertEqual([m["fields"]["шифр"] for m in report["model_stamps"]], ["КОД-1", "КОД-2", "КОД-3"])
        for m in report["model_stamps"]:  # every frame is a sheet of this drawing: all its fields
            self.assertEqual((m["fields"]["стадия"], m["fields"]["листов"]), ("П", "3"))
            self.assertNotIn("sheet", m)
        rows = [d["reason"] for d in report["review"] if d["kind"] == "stamp"]
        self.assertEqual(rows, ["листы Лист1, Лист2: видовой экран показывает несколько штампов модели — "
                                "штамп не сопоставлен", "штампов в модели: 3, к листам не привязаны"])
        self.assertIn("несколько штампов модели", self.stamp_rows(md, "Лист1"))

    def test_block_attributes_by_form3_graph_numbers(self):
        tags = {"ГРАФА_1Ф3": "12-34-ОВ", "ГРАФА_2Ф3": "Котельная", "ГРАФА_3Ф3": "Отопление",
                "ГРАФА_4Ф3": "План", "ГРАФА_5Ф3": "Схема", "ГРАФА_6Ф3": "Р", "ГРАФА_7Ф3": "2",
                "ГРАФА_8Ф3": "4", "графа_1ф5": "ЧУЖОЙ", "ФОРМАТ": "А2"}
        def fill(doc, msp):
            block = doc.blocks.new("ШТАМП_Ф3")
            for i, tag in enumerate(tags):
                block.add_attdef(tag, (0, i * 5))
            self.sheet(doc, "1", (420, 297)).add_blockref("ШТАМП_Ф3", (230, 5)).add_auto_attribs(tags)
        report, _, _, _ = self.run_convert(self.build(fill))
        self.assertEqual(report["sheets"][-1]["stamp"]["fields"],
                         {"шифр": "12-34-ОВ", "объект": "Котельная", "раздел": "Отопление", "название": "План",
                          "стадия": "Р", "лист": "2", "листов": "4", "формат": "А2"})  # form 5 and graph 5: none

    def test_scale_never_from_listov_of_a_neighbour_frame(self):
        u = 100
        def fill(doc, msp):
            self.form3(msp, E, N, u, code="12-34-ВК", sheet="1", captions=2)  # no caption «Листов»
            self.form3(msp, E + 841 * u, N, u, code="КОД-Б", sheet="2")  # the next frame on the same row
            self.look_at(self.sheet(doc, "1"), E - 100 * u, N + 100 * u, u)
        report, _, _, _ = self.run_convert(self.build(fill))
        stamp = report["sheets"][-1]["stamp"]
        self.assertEqual((stamp["fields"]["шифр"], stamp["fields"]["лист"]), ("12-34-ВК", "1"))
        self.assertEqual(len(report["model_stamps"]), 2)

    def test_stamp_of_plain_texts_inside_a_block_keeps_every_field(self):
        def fill(doc, msp):
            self.form3(doc.blocks.new("РАМКА"), 0, 0)
            msp.add_blockref("РАМКА", (E, N), dxfattribs={"xscale": 100, "yscale": 100})
            self.look_at(self.sheet(doc, "1"), E - 10_000, N + 10_000, 100)
        report, _, review, _ = self.run_convert(self.build(fill))
        self.assertEqual(report["sheets"][-1]["stamp"]["fields"],
                         {"шифр": "12-34-ГП", "объект": "Наружные сети водопровода", "раздел": "Водоснабжение",
                          "название": "План сетей М 1:500", "стадия": "П", "лист": "2", "листов": "5", "формат": "А1"})
        self.assertNotIn("stamp", [d["kind"] for d in report["review"]])

    def test_block_stamp_with_attributes_and_captions_is_one_stamp(self):
        def fill(doc, msp):
            block = doc.blocks.new("ШТАМП")
            self.form3(block, 0, 0)
            block.add_attdef("ШИФР", (0, -60))
            block.add_attdef("СТАДИЯ", (10, -60))
            msp.add_blockref("ШТАМП", (E, N)).add_auto_attribs({"ШИФР": "АТР-1", "СТАДИЯ": "Р"})
            self.look_at(self.sheet(doc, "1"), E - 100, N + 100, 1)
        report, md, review, _ = self.run_convert(self.build(fill))
        self.assertEqual(len(report["model_stamps"]), 1)
        stamp = report["sheets"][-1]["stamp"]
        self.assertIn("с атрибутами", stamp["source"])
        self.assertEqual((stamp["fields"]["шифр"], stamp["fields"]["стадия"]), ("АТР-1", "Р"))  # attributes first
        self.assertEqual(stamp["fields"]["листов"], "5")  # the cells fill what the attributes lack
        self.assertNotIn("stamp", [d["kind"] for d in report["review"]])

    def table_widths(self, md, title):
        """Cells in each row of the first table after the heading title."""
        rows = [l for l in md.split(title)[1].split("\n\n## ")[0].splitlines() if l.startswith("|")]
        return [l.count("|") - 1 for l in rows], rows[0]

    def test_model_stamps_table_has_as_many_cells_in_every_row(self):
        u = 100
        def fill(doc, msp):
            self.form3(msp, E, N, u, code="КОД-1", sheet="1")
            self.form3(msp, E + 1_000 * u, N, u, code="КОД-2", sheet="2")
            if bound:
                self.look_at(self.sheet(doc, "1"), E - 100 * u, N + 100 * u, u)
        for bound in (False, True):
            report, md, _, _ = self.run_convert(self.build(fill, f"plan{bound}.dxf"))
            widths, head = self.table_widths(md, "## Штампы в модели")
            self.assertEqual(len(widths), 4)  # head, separator, two stamps
            self.assertEqual(len(set(widths)), 1, widths)  # the separator and each row match the head
            self.assertEqual(head.startswith("| Лист |"), bound)  # the column only when some stamp has a sheet

    def test_captions_with_no_values_are_no_stamp(self):
        def fill(doc, msp):
            layout = self.sheet(doc, "1")
            for dx, text in ((0, "Стадия"), (16.6, "Лист"), (32.5, "Листов")):
                layout.add_text(text, height=2.5, dxfattribs={"insert": (700 + dx, 40)})
        report, _, _, _ = self.run_convert(self.build(fill))
        self.assertIsNone(report["sheets"][-1]["stamp"])
        self.assertIn("лист «1»", [d["page"] for d in report["review"] if d["kind"] == "stamp"])

    def test_sheet_without_stamp_is_a_doubt_and_empty_sheet_is_not(self):
        def fill(doc, msp):
            self.sheet(doc, "Лист 1").add_text("Примечание", dxfattribs={"insert": (10, 10)})
            self.sheet(doc, "Пустой")
        report, md, review, _ = self.run_convert(self.build(fill))
        self.assertIn("Штамп не найден.", self.stamp_rows(md, "Лист 1"))
        self.assertIn("Лист пуст.", self.stamp_rows(md, "Пустой"))
        rows = [d for d in report["review"] if d["kind"] == "stamp"]
        self.assertEqual([d["page"] for d in rows], ["лист «Лист 1»"])

    def test_far_objects_fold_to_one_row_per_layer_at_most_twenty(self):
        def fill(doc, msp):
            for i in range(500):  # the bulk: far more objects than the far frames
                msp.add_line((i, 0), (i, 1))
            for k in range(30):  # 30 layers of far frames, 5 objects each
                for j in range(5):
                    msp.add_line((1e6 * (k + 1) + j, 0), (1e6 * (k + 1) + j, 1), dxfattribs={"layer": f"Р{k}"})
        report, md, review, _ = self.run_convert(self.build(fill))
        rows = [d for d in report["review"] if d["kind"] == "outside"]
        self.assertEqual(len(rows), 20)
        self.assertIn("объектов: 5", rows[0]["reason"])
        self.assertIn("ещё слоёв: 11", rows[-1]["reason"])


if __name__ == "__main__":
    unittest.main()
