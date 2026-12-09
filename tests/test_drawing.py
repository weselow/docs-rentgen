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

    def test_outputs_and_report_fields(self):
        def fill(doc, msp):
            msp.add_text("а")
        report, md, review, out = self.run_convert(self.build(fill), name="Чертёж.dxf")
        self.assertEqual(sorted(p.name for p in out.iterdir()),
                         ["blocks.jsonl", "document.md", "report.json", "review.md"])
        self.assertTrue(md.startswith("# Чертёж.dxf"))
        self.assertIn("# Проверить по файлу: Чертёж.dxf", review)
        saved = json.loads((out / "report.json").read_text(encoding="utf-8"))
        self.assertEqual((saved["pages"], saved["counts"], saved["source"]), (1, {"TEXT": 1}, "Чертёж.dxf"))
        self.assertIn("review", saved)


if __name__ == "__main__":
    unittest.main()
