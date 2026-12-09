"""docs_rentgen.drawing_images: PNG pictures of sheets, frames and the model of a DXF drawing."""
from __future__ import annotations

import contextlib
import io
import re
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

try:
    import ezdxf
    import matplotlib  # noqa: F401
    from PIL import Image
except ImportError:  # ezdxf and matplotlib live in the "service" group
    ezdxf = None
if ezdxf:  # outside the try: a broken module must fail the tests, not skip them
    from docs_rentgen import drawing, drawing_images
    from tests import test_drawing


def dark_pixels(path):
    """Pixels that are not white: a picture with a drawing has some."""
    with Image.open(path) as im:
        return sum(im.convert("L").histogram()[:250])


@unittest.skipUnless(ezdxf, "ezdxf or matplotlib is not installed (pip install -e .[service])")
class ImageTests(unittest.TestCase):
    build, run_convert, sheet, form3, look_at = (test_drawing.DrawingTests.__dict__[n] for n in (
        "build", "run_convert", "sheet", "form3", "look_at"))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_formats_are_read_in_mm_of_paper(self):
        for text, size in (("А1 (841х594)", (841, 594)), ("А4", (210, 297)), ("А2", (594, 420)), ("А3 (420x297)", (420, 297)),
                           # a multiple: the short side K times, lies flat (ГОСТ 2.301); the size in brackets wins
                           ("А3х3 (420х891)", (891, 420)), ("A3x3", (891, 420)), ("А4х3", (630, 297)),
                           ("А2х3", (1260, 594)), ("А4х5 (297х1051)", (1051, 297)),
                           # the forms of the real title blocks: the word, the slash, the orientation
                           ("Формат А4 / Книжная", (210, 297)), ("Формат А3 / Альбомная", (420, 297)),
                           ("Формат А4 / А4х3 (297х630)", (630, 297)), ("Формат А4 / Альбомная", (297, 210)),
                           ("Формат А4х3 / Книжная", (297, 630)), ("Формат А1", (841, 594))):
            self.assertEqual(drawing_images.paper_of(text), size, text)
        for text in ("", "свободный", "А5", "Формат", None):
            self.assertIsNone(drawing_images.paper_of(text), text)

    def test_sheet_picture_is_made_and_linked_in_its_section(self):
        def fill(doc, msp):
            layout = self.sheet(doc, "Лист 1", (420, 297))
            layout.add_line((10, 10), (400, 280))
            layout.add_circle((200, 150), 50)
        report, md, review, out = self.run_convert(self.build(fill))
        png = out / "images" / "sheet-2.png"  # numbered in tab order: the blank Layout1 is the first
        self.assertTrue(png.is_file())
        self.assertGreater(dark_pixels(png), 100)  # not an empty white page
        part = md.split("<!-- лист «Лист 1» -->")[1].split("<!--")[0]
        self.assertIn("(images/sheet-2.png)", part)  # in the section of the sheet
        self.assertEqual(report["sheets"][1]["image"], "images/sheet-2.png")  # in the sheet itself, by tab number
        self.assertNotIn("image", report["sheets"][0])  # the blank Layout1
        with Image.open(png) as im:  # the paper, not the content: 420 x 297 mm at 150 dpi
            self.assertAlmostEqual(im.width, 420 / 25.4 * 150, delta=3)
            self.assertAlmostEqual(im.height, 297 / 25.4 * 150, delta=3)

    def test_frame_of_a_model_title_block_is_drawn_by_its_format(self):
        def fill(doc, msp):
            self.form3(msp, 1000, 500)  # «Формат А1»: 841 x 594 mm, 1 unit per mm
            msp.add_line((300, 600), (900, 900))
        report, md, review, out = self.run_convert(self.build(fill))
        stamp = report["model_stamps"][0]
        self.assertEqual(stamp["box"], [863, 464, 1049, 528])  # FORM3_BOX is the one source of the corner
        self.assertEqual(drawing_images.frame_of(stamp), [208, 464, 1049, 1058])
        self.assertEqual(stamp["units_per_mm"], 1.0)
        self.assertEqual(stamp["image"], "images/frame-1.png")  # the path sits in the stamp itself
        png = out / "images" / "frame-1.png"
        self.assertGreater(dark_pixels(png), 100)
        with Image.open(png) as im:  # the proportions of A1 (841 x 594), landscape
            self.assertAlmostEqual(im.width / im.height, 841 / 594, delta=0.02)
        self.assertIn("(images/frame-1.png)", md.split("## Штампы в модели")[1])

    def test_frame_with_unread_format_has_no_picture_and_a_row_in_review(self):
        def fill(doc, msp):
            self.form3(msp, 1000, 500)
            msp.add_text("Формат А1", height=2.5, dxfattribs={"insert": (1018, 470)})
        stamp = {"fields": {"формат": "свободный"}, "box": [0, 0, 185, 64], "at": [137, 36]}
        self.assertIsNone(drawing_images.frame_of(stamp))
        path = self.build(lambda doc, msp: self.form3(msp, 1000, 500))
        with mock.patch.object(drawing_images, "paper_of", return_value=None):
            report, md, review, out = self.run_convert(path)
        self.assertFalse((out / "images" / "frame-1.png").exists())
        self.assertIn("формат не прочитан", review)
        self.assertIn("| image |", review)

    def test_overview_follows_the_main_part_not_far_objects(self):
        def fill(doc, msp):
            for i in range(30):
                msp.add_line((i * 10, 0), (i * 10 + 5, 50))
            msp.add_line((2_000_000, 2_000_000), (2_000_010, 2_000_010))  # far: not in the picture
        report, md, review, out = self.run_convert(self.build(fill))
        with Image.open(out / "images" / "model.png") as im:
            self.assertLess(im.width / im.height, 10)  # the far object would make it a thin strip, or empty
        self.assertGreater(dark_pixels(out / "images" / "model.png"), 100)
        self.assertIn("(images/model.png)", md.split("<!-- модель -->")[-1])

    def test_big_model_gets_fragments(self):
        def fill(doc, msp):
            for i in range(120):
                msp.add_line((i, 0), (i, 100 + i))
        with mock.patch.object(drawing_images, "GRID_AFTER", 50), mock.patch.object(drawing_images, "CELL_OBJECTS", 30):
            report, md, review, out = self.run_convert(self.build(fill))
        names = sorted(p.name for p in (out / "images").glob("model-*.png"))
        self.assertEqual(names[0], "model-1-1.png")
        self.assertGreater(len(names), 1)

    def test_over_the_object_limit_there_is_no_picture_but_a_row_in_review(self):
        def fill(doc, msp):
            for i in range(10):
                msp.add_line((i, 0), (i, 5))
        with mock.patch.object(drawing_images, "MAX_OBJECTS", 5):
            report, md, review, out = self.run_convert(self.build(fill))
        self.assertFalse((out / "images" / "model.png").exists())
        self.assertIn("| image |", review)
        self.assertIn("объектов в картинке: 10", review)

    def test_over_the_time_limit_there_is_no_picture_but_a_row_in_review(self):
        def fill(doc, msp):
            msp.add_line((0, 0), (5, 5))
            msp.add_line((0, 1), (5, 6))
        with mock.patch.object(drawing_images, "MAX_SECONDS", -1):
            report, md, review, out = self.run_convert(self.build(fill))
        self.assertFalse((out / "images" / "model.png").exists())
        self.assertIn("дольше", review)

    def test_raster_links_are_not_drawn_on_any_level(self):
        def fill(doc, msp):
            msp.add_line((0, 0), (5, 5))
            image = doc.add_image_def("Z:/нет/снимок.png", (100, 100))
            msp.add_image(image, (1, 1), (4, 4))
            doc.blocks.new("С_РАСТРОМ").add_image(image, (1, 1), (4, 4))
            msp.add_blockref("С_РАСТРОМ", (10, 10))
        with mock.patch("ezdxf.addons.drawing.pipeline.RenderPipeline2d.draw_solid_lines") as outline:  # a raster's frame
            report, md, review, out = self.run_convert(self.build(fill))
        outline.assert_not_called()  # neither at the top nor inside a block (the model has only LINEs)
        self.assertTrue((out / "images" / "model.png").is_file())

    def block_model(self, lines):
        def fill(doc, msp):
            block = doc.blocks.new("БОЛЬШОЙ")
            for i in range(lines):
                block.add_line((i, 0), (i, 5))
            msp.add_blockref("БОЛЬШОЙ", (0, 0))
            msp.add_line((0, 0), (5, 5))
        return self.build(fill)

    def test_time_limit_holds_inside_a_big_block(self):
        path = self.block_model(20000)  # one INSERT: one object at the top level
        started = time.monotonic()
        with mock.patch.object(drawing_images, "MAX_SECONDS", 0.05):
            report, md, review, out = self.run_convert(path)
        self.assertFalse((out / "images" / "model.png").exists())
        self.assertIn("дольше", review)
        self.assertLess(time.monotonic() - started, 5)  # it took over 10 s before the limit reached blocks

    def test_drawn_objects_are_counted_with_blocks_opened(self):
        with mock.patch.object(drawing_images, "MAX_DRAWN", 50):
            report, md, review, out = self.run_convert(self.block_model(200))
        self.assertFalse((out / "images" / "model.png").exists())
        self.assertIn("нарисованных объектов", review)

    def test_total_time_limit_stops_all_pictures_with_one_row(self):
        def fill(doc, msp):
            self.form3(msp, 1000, 500)
            msp.add_line((300, 600), (900, 900))
        with mock.patch.object(drawing_images, "TOTAL_SECONDS", -1):
            report, md, review, out = self.run_convert(self.build(fill))
        self.assertFalse(list((out / "images").glob("*.png")) if (out / "images").exists() else [])
        self.assertEqual(review.count("общий предел"), 1)

    def test_sheet_looking_at_the_model_is_counted_with_the_model(self):
        def fill(doc, msp):
            for i in range(10):
                msp.add_line((i, 0), (i, 5))
            self.look_at(self.sheet(doc, "Лист 1", (420, 297)), 5, 2, 1)
        with mock.patch.object(drawing_images, "MAX_OBJECTS", 5):
            report, md, review, out = self.run_convert(self.build(fill))
        self.assertFalse((out / "images" / "sheet-2.png").exists())  # 10 model objects through the viewport
        self.assertIn("объектов в картинке: 12", review)
        self.assertNotIn("image", report["sheets"][1])

    def test_model_is_drawn_once_for_the_overview_fragments_and_frames(self):
        def fill(doc, msp):
            self.form3(msp, 1000, 500)
            for i in range(120):
                msp.add_line((i * 10, 600), (i * 10, 700 + i))
        with mock.patch.object(drawing_images, "GRID_AFTER", 50), mock.patch.object(drawing_images, "CELL_OBJECTS", 30), \
                mock.patch.object(drawing_images, "drawn", wraps=drawing_images.drawn) as drawn:
            report, md, review, out = self.run_convert(self.build(fill))
        self.assertEqual(drawn.call_count, 1)  # all pictures are cut from one drawing
        names = {p.name for p in (out / "images").glob("*.png")}
        self.assertTrue({"model.png", "frame-1.png"} <= names)
        self.assertTrue(any(n.startswith("model-") for n in names))

    def test_cutting_a_part_leaves_the_same_pixels_as_drawing_it_whole(self):
        def fill(doc, msp):
            for i in range(60):
                msp.add_line((i * 5, 0), (i * 5 + 40, 90))
            msp.add_circle((150, 50), 30)
            msp.add_text("Колодец", height=6, dxfattribs={"insert": (40, 40)})
        doc = ezdxf.readfile(self.build(fill))
        canvas = drawing_images.drawn(doc, doc.modelspace(), None, time.monotonic() + 60)
        region, inches = [0, 0, 150, 100], drawing_images.figsize(150, 100)
        drawing_images.saved(canvas, self.dir / "whole.png", region, inches)
        drawing_images.saved(canvas, self.dir / "cut.png", region, inches, cull=True)
        self.assertTrue(any(not a.get_visible() for a, _ in canvas.boxes))  # something lay off the region
        with Image.open(self.dir / "whole.png") as whole, Image.open(self.dir / "cut.png") as cut:
            self.assertEqual(whole.tobytes(), cut.tobytes())

    def test_warnings_in_stderr_are_english_and_carry_no_drawing_text(self):
        def fill(doc, msp):
            self.form3(msp, 1000, 500)
            msp.add_line((0, 0), (5, 5))
        err = io.StringIO()
        with mock.patch.object(drawing_images, "paper_of", return_value=None), mock.patch.object(drawing_images, "MAX_SECONDS", -1), \
                contextlib.redirect_stderr(err):
            report, md, review, out = self.run_convert(self.build(fill))
        lines = [l for l in err.getvalue().splitlines() if "picture" in l]
        self.assertGreaterEqual(len(lines), 2)
        for line in lines:
            self.assertRegex(line, r"^WARNING: drawing picture not made: [a-z ]+$")
        self.assertIn("формат не прочитан", review)  # the details are in review.md


if __name__ == "__main__":
    unittest.main()
