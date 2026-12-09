"""docs_rentgen.drawing_images: PNG pictures of sheets, frames and the model of a DXF drawing."""
from __future__ import annotations

import tempfile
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
    build, run_convert, sheet, form3 = (test_drawing.DrawingTests.__dict__[n] for n in ("build", "run_convert", "sheet", "form3"))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_formats_are_read_in_mm_of_paper(self):
        for text, size in (("А1 (841х594)", (841, 594)), ("А3х3 (420х891)", (420, 891)), ("A3x3", (1260, 297)),
                           ("А4", (210, 297)), ("А2", (594, 420)), ("А3 (420x297)", (420, 297))):
            self.assertEqual(drawing_images.paper_of(text), size, text)
        for text in ("", "свободный", "А5", None):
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
        self.assertIn("images/sheet-2.png", report["images"])

    def test_frame_of_a_model_title_block_is_drawn_by_its_format(self):
        def fill(doc, msp):
            self.form3(msp, 1000, 500)  # «Формат А1»: 841 x 594 mm, 1 unit per mm
            msp.add_line((300, 600), (900, 900))
        report, md, review, out = self.run_convert(self.build(fill))
        self.assertEqual(drawing_images.frame_of(report["model_stamps"][0]), [208, 465, 1049, 1059])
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

    def test_raster_links_are_not_drawn(self):
        def fill(doc, msp):
            msp.add_line((0, 0), (5, 5))
            msp.add_image(doc.add_image_def("Z:/нет/снимок.png", (100, 100)), (1, 1), (4, 4))
        report, md, review, out = self.run_convert(self.build(fill))
        self.assertTrue((out / "images" / "model.png").is_file())  # drawn without the missing raster


if __name__ == "__main__":
    unittest.main()
