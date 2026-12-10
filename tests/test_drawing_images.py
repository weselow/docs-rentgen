"""docs_rentgen.drawing_images: PNG pictures of sheets, frames and the model of a DXF drawing."""
from __future__ import annotations

import contextlib
import io
import itertools
import re
import tempfile
import time
import types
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
    if ezdxf:  # the class body runs before skipUnless: without ezdxf there is no test_drawing
        build, run_convert, sheet, form3, look_at = (test_drawing.DrawingTests.__dict__[n] for n in (
            "build", "run_convert", "sheet", "form3", "look_at"))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_formats_are_read_in_mm_of_paper(self):
        for text, size in (("А1 (841х594)", (841, 594)), ("А4", (210, 297)),
                           # the size in brackets says nothing of the orientation: the longer side is the width
                           ("А1 (594х841)", (841, 594)), ("А4 (210х297)", (297, 210)), ("А3 (297х420) / Книжная", (297, 420)), ("А2", (594, 420)), ("А3 (420x297)", (420, 297)),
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

    def test_frame_of_a_stamp_in_the_box_shows_all_objects_inside_it_even_outside_the_box(self):
        def fill(doc, msp):
            self.form3(msp, 1000, 500)
            msp.add_line((300, 600), (900, 900))  # inside the frame, outside the box
        path = self.build(fill)
        drawing.convert(path, self.dir / "plain")
        drawing.convert(path, self.dir / "boxed", box=[860, 460, 1050, 530])
        whole = dark_pixels(self.dir / "plain" / "images" / "frame-1.png")
        self.assertEqual(dark_pixels(self.dir / "boxed" / "images" / "frame-1.png"), whole)

    def test_overview_of_the_box_does_not_draw_objects_off_it_in_its_margin(self):
        def fill(near):
            def go(doc, msp):
                self.form3(msp, 1000, 500)
                if near:
                    msp.add_line((858, 470), (858, 520))  # in the frame, off the box, but in the margin of the overview
            return go
        box = [860, 460, 1050, 530]  # the title block: its frame is drawn with the overview
        drawing.convert(self.build(fill(False)), self.dir / "alone", box=box)
        drawing.convert(self.build(fill(True)), self.dir / "near", box=box)
        with Image.open(self.dir / "alone" / "images" / "model.png") as alone, \
                Image.open(self.dir / "near" / "images" / "model.png") as near:
            self.assertTrue(alone.tobytes() == near.tobytes())  # the line off the box is not drawn

    def test_overview_without_a_box_keeps_a_line_at_the_edge_of_the_model(self):
        def fill(edge):
            def go(doc, msp):
                msp.add_line((5, 0), (100, 0))
                msp.add_line((5, 100), (100, 100))
                msp.add_line((x, 0), (x, 100))
            x = 0.0006 if edge else 50  # the box of the record is rounded to 0.001: the line lies off it
            return go
        drawing.convert(self.build(fill(True)), self.dir / "edge")
        drawing.convert(self.build(fill(False)), self.dir / "middle")
        self.assertAlmostEqual(dark_pixels(self.dir / "edge" / "images" / "model.png"),
                         dark_pixels(self.dir / "middle" / "images" / "model.png"), delta=100)  # drawn: the line is thousands of pixels

    def test_overview_of_the_box_keeps_a_line_just_off_it_by_rounding(self):
        def fill(edge):
            def go(doc, msp):
                msp.add_line((0, 0), (100, 100))
                msp.add_line((x, 0), (x, 100))
            x = -0.0004 if edge else 50  # rounded, the record meets the box at x = 0
            return go
        box = [0, 0, 100, 100]
        drawing.convert(self.build(fill(True)), self.dir / "edge", box=box)
        drawing.convert(self.build(fill(False)), self.dir / "middle", box=box)
        self.assertAlmostEqual(dark_pixels(self.dir / "edge" / "images" / "model.png"),
                         dark_pixels(self.dir / "middle" / "images" / "model.png"), delta=100)  # drawn: the line is thousands of pixels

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
        # A fake clock: every look at it is 1 ms later, whatever the machine. Alone on the real clock the test
        # would not notice the check inside the block missing: the first picture of a process spends some 0.3 s
        # on preparation, more than MAX_SECONDS, so the limit fires at the first object, before the block.
        ticks = itertools.count(0, 0.001)
        with mock.patch.object(drawing_images, "MAX_SECONDS", 0.05), \
                mock.patch.object(drawing_images, "time", types.SimpleNamespace(monotonic=lambda: next(ticks))), \
                mock.patch.object(drawing_images, "tamed", wraps=drawing_images.tamed) as through:  # called for every entity right after the limits
            report, md, review, out = self.run_convert(path)
        self.assertGreater(through.call_count, 1)  # the drawing got inside the block: more than its one INSERT
        self.assertLess(through.call_count, 2000)  # and the limit stopped it there: about 50 entities, not 20000 lines
        self.assertFalse((out / "images" / "model.png").exists())
        self.assertIn("дольше", review)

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

    def curves(self):
        """A model of curves, fills, texts and linetypes: what matplotlib draws as patches, lines and collections."""
        doc = ezdxf.new("R2018", setup=True)
        msp = doc.modelspace()
        msp.add_circle((50, 40), 30)
        msp.add_arc((120, 40), 25, 10, 200)
        msp.add_ellipse((60, 90), (30, 0), 0.5)
        msp.add_lwpolyline([(0, 0, 0, 0, 0.8), (40, 10), (80, 0, 0, 0, -1), (100, 30)])
        hatch = msp.add_hatch(color=3)
        hatch.paths.add_polyline_path([(10, 10), (40, 10), (40, 30), (10, 30)])
        msp.add_text("Колодец", height=6, dxfattribs={"insert": (40, 60)})
        msp.add_mtext("Труба\\Pдве строки", dxfattribs={"insert": (100, 90), "char_height": 5})
        for i in range(40):
            msp.add_line((i * 5, -20), (i * 5 + 40, 110), dxfattribs={"linetype": "DASHED" if i % 2 else "CONTINUOUS"})
        return doc

    def test_model_is_drawn_without_widening_the_axes_by_every_patch_and_looks_the_same(self):
        from matplotlib.axes import Axes
        doc = self.curves()
        with mock.patch.object(Axes, "_update_patch_limits", autospec=True, side_effect=Axes._update_patch_limits) as widen:
            fast = drawing_images.drawn(doc, doc.modelspace(), None, time.monotonic() + 60)
        self.assertEqual(widen.call_count, 0)  # saved() sets the limits: the exact extents of each curve are not needed
        exact = drawing_images.drawn(doc, doc.modelspace(), None, time.monotonic() + 60, fit=True)
        for name, canvas in (("fast", fast), ("exact", exact)):
            drawing_images.saved(canvas, self.dir / f"{name}.png", [-10, -30, 250, 120], drawing_images.figsize(260, 150))
        with Image.open(self.dir / "fast.png") as a, Image.open(self.dir / "exact.png") as b:
            self.assertEqual(a.tobytes(), b.tobytes())

    def test_sheet_with_no_paper_is_drawn_by_what_it_holds(self):
        def fill(doc, msp):
            self.sheet(doc, "Лист 1", (420, 297)).add_circle((200, 150), 50)  # a circle is a patch: no limits from it, no picture
        with mock.patch.object(drawing_images, "sheet_view", return_value=None):
            report, md, review, out = self.run_convert(self.build(fill))
        self.assertGreater(dark_pixels(out / "images" / "sheet-2.png"), 100)  # the axes fit the circle

    def test_boxes_for_culling_skip_exact_curve_extents_and_hold_the_exact_ones(self):
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        from matplotlib.path import Path as MplPath
        doc = self.curves()
        canvas = drawing_images.drawn(doc, doc.modelspace(), None, time.monotonic() + 60)
        with mock.patch.object(MplPath, "get_extents", side_effect=AssertionError("exact extents of curves are slow")):
            drawing_images.show_only(canvas, [0, 0, 50, 50])
        boxes = dict(canvas.boxes)
        shapes = [a for a in (*canvas.ax.lines, *canvas.ax.patches) if isinstance(a, (Line2D, Patch))]
        self.assertTrue(shapes)
        for a in shapes:
            exact = a.get_path().get_extents(None if isinstance(a, Line2D) else a.get_patch_transform())
            x0, y0, x1, y1 = boxes[a]  # every line and patch has a box: none is drawn on every picture
            self.assertTrue(x0 <= exact.x0 + 1e-9 and y0 <= exact.y0 + 1e-9 and x1 >= exact.x1 - 1e-9 and y1 >= exact.y1 - 1e-9)
        self.assertTrue(any(b for a, b in canvas.boxes if a in canvas.ax.collections))  # collections keep their boxes

    def test_cutting_curves_and_texts_leaves_the_same_pixels_as_drawing_them_whole(self):
        doc = self.curves()
        canvas = drawing_images.drawn(doc, doc.modelspace(), None, time.monotonic() + 60)
        for i, region in enumerate(([0, 0, 60, 50], [90, 20, 160, 100], [30, 50, 130, 100])):
            inches = drawing_images.figsize(region[2] - region[0], region[3] - region[1])
            drawing_images.saved(canvas, self.dir / f"whole{i}.png", region, inches)
            drawing_images.saved(canvas, self.dir / f"cut{i}.png", region, inches, cull=True)
            self.assertTrue(any(not a.get_visible() for a, _ in canvas.boxes))  # something lay off the region
            with Image.open(self.dir / f"whole{i}.png") as whole, Image.open(self.dir / f"cut{i}.png") as cut:
                self.assertEqual(whole.tobytes(), cut.tobytes(), region)
            for a, _ in canvas.boxes:
                a.set_visible(True)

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

    def ink_box(self, path):
        """Box of the not white pixels of a picture: (left, top, right, bottom)."""
        with Image.open(path) as im:
            return im.convert("L").point(lambda v: 255 if v < 200 else 0).getbbox()

    def drawn_text(self, add, size=(6, 3)):
        """A model of one line 0..100 and a text added by add(msp), drawn as 100 x 50 units; the ink box of its picture."""
        doc = ezdxf.new("R2010")
        add(doc, doc.modelspace())
        canvas = drawing_images.drawn(doc, doc.modelspace(), None, time.monotonic() + 60)
        drawing_images.saved(canvas, self.dir / "t.png", [0, 0, 100, 50], size, dpi=50)
        return self.ink_box(self.dir / "t.png")

    def test_attribute_with_a_huge_embedded_mtext_is_drawn_at_its_own_height(self):
        def add(doc, msp):
            block = doc.blocks.new("ШТАМП")
            block.add_attdef("НАЗВАНИЕ", (10, 10), "Название листа", dxfattribs={"height": 2.5})
            attrib = msp.add_blockref("ШТАМП", (0, 0)).add_attrib("НАЗВАНИЕ", "Название листа", (10, 10), dxfattribs={"height": 2.5})
            mtext = ezdxf.entities.MText.new(dxfattribs={"insert": (10, 10), "char_height": 100})
            mtext.text = "Название листа"
            attrib.embed_mtext(mtext)
            attrib.dxf.height = 2.5  # as dwg2dxf writes it: the attribute 2.5, its MTEXT 100
        box = self.drawn_text(add)
        self.assertIsNotNone(box)
        self.assertLess(box[2], 300 * 0.6)  # a text of 2.5 units lies at 10..40 of 100; the huge one covered the right half
        self.assertLess(box[3] - box[1], 150 * 0.3)

    def test_text_fitted_to_a_second_point_that_cannot_be_is_drawn_left_aligned(self):
        for halign, point in ((5, (0, 0)), (5, (5000, 10)), (3, (5000, 60)), (3, (0, 0))):
            def add(doc, msp):
                msp.add_text("Название листа", height=3, dxfattribs={"insert": (10, 10), "halign": halign, "valign": 0, "align_point": point})
            box = self.drawn_text(add)
            self.assertLess(box[2], 300 * 0.6, (halign, point))
            self.assertLess(box[3] - box[1], 150 * 0.3, (halign, point))
            self.assertGreater(box[0], 300 * 0.05, (halign, point))  # not turned about the origin

    def test_fit_to_a_sound_second_point_is_left_as_it_was(self):
        def add(doc, msp):
            msp.add_text("Название", height=3, dxfattribs={"insert": (10, 10), "halign": 5, "valign": 0, "align_point": (40, 10)})
        box = self.drawn_text(add)
        self.assertGreater(box[2], 300 * 0.3)  # stretched to x = 40 of 100

    def masked_line(self, scale):
        """A model of one line 0..100 at y 25 and an MTEXT over it with a background mask of box_fill_scale scale;
        drawn as 100 x 50 units; the ink box of its picture, the drawn MTEXT and the MTEXT of the model."""
        doc = ezdxf.new("R2010")
        msp = doc.modelspace()
        msp.add_line((0, 25), (100, 25))
        mtext = msp.add_mtext("\\LПримечание", dxfattribs={"insert": (10, 40), "char_height": 2.5})
        mtext.set_bg_color((255, 255, 255), scale=1.5)  # ezdxf draws the mask of an MTEXT with formatting codes only
        mtext.dxf.box_fill_scale = scale  # as dwg2dxf wrote it in a drawing: 2.6e9
        canvas = drawing_images.drawn(doc, msp, None, time.monotonic() + 60)
        drawing_images.saved(canvas, self.dir / "m.png", [0, 0, 100, 50], (6, 3), dpi=50)
        return self.ink_box(self.dir / "m.png"), drawing_images.tamed(mtext), mtext

    def test_mtext_with_a_huge_mask_scale_does_not_cover_the_picture(self):
        box, drawn, mtext = self.masked_line(2.6e9)
        self.assertGreater(box[2] - box[0], 300 * 0.9)  # the line 0..100 is seen: the mask of the huge scale whited out all but the text
        self.assertLessEqual(drawn.dxf.box_fill_scale, drawing_images.BOX_FILL_MAX)
        self.assertEqual(mtext.dxf.box_fill_scale, 2.6e9)  # the document itself is not changed

    def test_attribute_with_a_huge_embedded_mtext_mask_scale_does_not_cover_the_picture(self):
        doc = ezdxf.new("R2010")
        msp = doc.modelspace()
        msp.add_line((0, 25), (100, 25))
        doc.blocks.new("ШТАМП").add_attdef("ПРИМЕЧАНИЕ", (10, 40), "Примечание", dxfattribs={"height": 2.5})
        attrib = msp.add_blockref("ШТАМП", (0, 0)).add_attrib("ПРИМЕЧАНИЕ", "Примечание", (10, 40), dxfattribs={"height": 2.5})
        mtext = ezdxf.entities.MText.new(dxfattribs={"insert": (10, 40), "char_height": 2.5})  # the usual height
        mtext.text = "\\LПримечание"  # ezdxf draws the mask of an MTEXT with formatting codes only
        mtext.set_bg_color((255, 255, 255), scale=1.5)
        mtext.dxf.box_fill_scale = 2.6e9  # as dwg2dxf wrote it in a drawing
        attrib.embed_mtext(mtext)
        canvas = drawing_images.drawn(doc, msp, None, time.monotonic() + 60)
        drawing_images.saved(canvas, self.dir / "a.png", [0, 0, 100, 50], (6, 3), dpi=50)
        box = self.ink_box(self.dir / "a.png")
        self.assertGreater(box[2] - box[0], 300 * 0.9)  # the line 0..100 is seen: the mask of the huge scale whited out all but the text
        drawn = drawing_images.tamed(attrib).virtual_mtext_entity()
        self.assertLessEqual(drawn.dxf.box_fill_scale, drawing_images.BOX_FILL_MAX)
        self.assertEqual(attrib.virtual_mtext_entity().dxf.box_fill_scale, 2.6e9)  # the document itself is not changed

    def test_mtext_with_a_usual_mask_scale_is_left_as_it_was(self):
        box, drawn, mtext = self.masked_line(1.5)
        self.assertGreater(box[2] - box[0], 300 * 0.9)  # a mask around the text, not over the line
        self.assertIs(drawn, mtext)

    def no_fonts(self):
        """ezdxf with no font at all, as in an image without fonts: an empty font manager that stays empty."""
        from ezdxf.fonts import font_manager, fonts
        drawing_images.fonts_ready.cache_clear()
        self.addCleanup(drawing_images.fonts_ready.cache_clear)
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(fonts, "font_manager", font_manager.FontManager()))
        stack.enter_context(mock.patch.object(fonts, "build_system_font_cache"))
        return stack

    def test_text_with_no_font_at_all_is_skipped_and_the_picture_is_drawn(self):
        def add(doc, msp):
            msp.add_line((0, 0), (100, 50))
            msp.add_mtext("\\fArial|b1;Название\\Pлиста", dxfattribs={"insert": (10, 40), "char_height": 2.5})
        err = io.StringIO()
        with self.no_fonts(), contextlib.redirect_stderr(err):
            box = self.drawn_text(add)  # an MTEXT with inline codes asks for a font file: FontNotFoundError
        self.assertIsNotNone(box)  # the line is in the picture
        warnings = [l for l in err.getvalue().splitlines() if l.startswith("WARNING:")]
        self.assertEqual(warnings, ["WARNING: no font with Cyrillic for drawing texts",  # once per process
                                    "WARNING: drawing texts not drawn: no font"])  # once per picture, no drawing text

    def test_text_with_no_font_inside_a_block_is_skipped_and_the_picture_is_drawn(self):
        def add(doc, msp):
            msp.add_line((0, 0), (100, 50))
            block = doc.blocks.new("ШТАМП")
            block.add_mtext("\\fArial|b1;Название\\Pлиста", dxfattribs={"insert": (10, 40), "char_height": 2.5})
            block.add_line((0, 10), (100, 10))
            msp.add_blockref("ШТАМП", (0, 0))
        with self.no_fonts(), contextlib.redirect_stderr(io.StringIO()):
            box = self.drawn_text(add)  # the entity stack of ezdxf is left as it was: no "entity stack mismatch"
        self.assertIsNotNone(box)

    def test_font_cache_with_no_fonts_is_rebuilt_once(self):
        from ezdxf.fonts import fonts
        real = fonts.font_manager

        def rebuild():  # what build_system_font_cache does once fonts are installed
            fonts.font_manager.clear()
            fonts.font_manager.loads(real.dumps())
        with self.no_fonts():
            with mock.patch.object(fonts, "build_system_font_cache", side_effect=rebuild) as build:
                self.assertTrue(drawing_images.fonts_ready())  # the cache on the volume was written before the fonts
                self.assertTrue(drawing_images.fonts_ready())
        self.assertEqual(build.call_count, 1)

    def test_lines_are_not_thinner_than_one_and_a_half_pixels_of_the_picture(self):
        doc = ezdxf.new("R2010")
        doc.modelspace().add_line((0, 0), (100, 50))
        canvas = drawing_images.drawn(doc, doc.modelspace(), None, time.monotonic() + 60, 60)
        widths = [a.get_linewidth() for a in canvas.ax.lines]
        self.assertTrue(widths)
        self.assertTrue(all(w >= 1.5 * 72 / 60 - 1e-9 for w in widths), widths)  # points: 1.5 px at 60 dpi

    def viewport_sheet(self, status, flags=0, main="first"):
        """A sheet with one viewport on a model of 10 lines, the statuses of its viewports set to status
        (a sheet never opened in CAD keeps 0 in all of them), flags added to the viewport on the model.
        main: where the viewport of the paper itself (id 1) is - "first", "last" or "none"; "unnumbered" -
        first, but all ids are 0 (as a sheet never opened in CAD may keep them)."""
        doc = ezdxf.new("R2010")
        for i in range(10):
            doc.modelspace().add_line((i * 10, 0), (i * 10, 100))
        layout = doc.layouts.get("Layout1")
        layout.page_setup(size=(420, 297), margins=(0, 0, 0, 0), units="mm")
        view = layout.add_viewport(center=(210, 148), size=(400, 280), view_center_point=(50, 50), view_height=120)
        view.dxf.flags |= flags
        paper = next(v for v in layout.viewports() if v.dxf.id == 1)
        if main in ("last", "none"):
            layout.delete_entity(paper)
        if main == "last":  # a viewport of the paper after the one on the model, looking off the model
            layout.add_viewport(center=(210, 148.5), size=(420, 297), view_center_point=(10000, 10000),
                                view_height=297).dxf.id = 1
        for v in layout.viewports():
            v.dxf.status = status
            if main == "unnumbered":
                v.dxf.id = 0
        return doc, layout

    def test_viewport_of_a_sheet_never_opened_in_cad_shows_the_model(self):
        for status in (0, -1):  # -1: on, but off the screen or over $MAXACTVP - CAD plots it
            with self.subTest(status=status):
                doc, layout = self.viewport_sheet(status)
                canvas = drawing_images.drawn(doc, layout, None, time.monotonic() + 60)
                self.assertEqual(len(canvas.ax.lines), 10)  # the lines of the model through the viewport, not an empty sheet
                self.assertEqual([v.dxf.status for v in layout.viewports()], [status] * 2)  # the file is left as it was

    def test_viewport_shows_the_model_when_the_paper_viewport_is_missing_or_not_first(self):
        for main in ("none", "last", "unnumbered"):
            with self.subTest(main=main):
                doc, layout = self.viewport_sheet(0, main=main)
                canvas = drawing_images.drawn(doc, layout, None, time.monotonic() + 60)
                self.assertEqual(len(canvas.ax.lines), 10)  # the paper viewport is told by id 1, by place only with no ids
                self.assertTrue(all(v.dxf.status == 0 for v in layout.viewports()))  # left as it was

    def test_viewport_passes_only_the_model_objects_it_can_show(self):
        doc, layout = self.viewport_sheet(0)
        for i in range(50):  # far off the viewport: drawing them through it only to be clipped costs the time
            doc.modelspace().add_line((10000 + i, 0), (10000 + i, 100))
        with mock.patch.object(drawing_images, "tamed", wraps=drawing_images.tamed) as through:
            canvas = drawing_images.drawn(doc, layout, None, time.monotonic() + 60)
        far = [c for c in through.call_args_list if c.args[0].dxftype() == "LINE" and c.args[0].dxf.start.x >= 10000]
        self.assertEqual(far, [])  # the bounding boxes tell they are off the viewport
        self.assertEqual(len(canvas.ax.lines), 10)  # the lines inside it are all drawn

    def shapes(self, canvas):
        """What a drawn figure holds: lines, patches and collections (texts are drawn as patches)."""
        return len(canvas.ax.lines) + len(canvas.ax.patches) + len(canvas.ax.collections)

    def test_text_drawn_bigger_than_its_box_is_not_lost_off_the_view(self):
        def inline_height(msp):  # the box of ezdxf takes char_height 2.5, the letters are 8 high and reach the view
            msp.add_mtext("\\H8x;ABCDEFGH", dxfattribs={"insert": (-70, 50), "char_height": 2.5})

        def fit(msp):  # FIT to a second point that cannot be: drawn left aligned at full length by fit_fixed
            msp.add_text("ABCDEFGHIJKLMNOP", height=5, dxfattribs={"insert": (-60, 50), "halign": 5, "valign": 0,
                                                                      "align_point": (-59.5, 50)})
        def attribute(msp):  # the same FIT text as an attribute of a block reference: the box of the block holds it
            msp.add_blockref("ПУСТОЙ", (0, 0)).add_attrib("ИМЯ", "ABCDEFGHIJKLMNOP", (-60, 50), dxfattribs={
                "height": 5, "halign": 5, "valign": 0, "align_point": (-59.5, 50)})
        def block_text(msp):  # the same MTEXT inside a block: the box of the reference is the line at the block origin
            msp.add_blockref("ТЕКСТ", (-70, 50))
        def indent(msp):  # a left indent of the paragraph moves the letters right of the box (width 20) into the view
            msp.add_mtext("\\pxl30;ABCDEFGH", dxfattribs={"insert": (-80, 50), "char_height": 2.5, "width": 20})
        def long_word(msp):  # a word longer than the width is drawn on one line past it, into the view
            msp.add_mtext("A" * 34, dxfattribs={"insert": (-80, 50), "char_height": 2.5, "width": 20})
        for name, add in (("inline height", inline_height), ("fit", fit), ("attribute", attribute),
                          ("block text", block_text), ("paragraph indent", indent), ("long word", long_word)):
            with self.subTest(name):
                doc, layout = self.viewport_sheet(0)
                doc.blocks.new("ПУСТОЙ")
                block = doc.blocks.new("ТЕКСТ")
                block.add_line((0, 0), (0, -1))
                block.add_mtext("\\H8x;ABCDEFGH", dxfattribs={"insert": (0, 0), "char_height": 2.5})
                bare = self.shapes(drawing_images.drawn(doc, layout, None, time.monotonic() + 60))
                add(doc.modelspace())
                canvas = drawing_images.drawn(doc, layout, None, time.monotonic() + 60)
                self.assertGreater(self.shapes(canvas), bare)  # the text inside the viewport is drawn

    def test_plain_text_off_the_view_is_still_not_passed(self):
        doc, layout = self.viewport_sheet(0)
        doc.modelspace().add_mtext("Труба", dxfattribs={"insert": (10000, 50), "char_height": 2.5})
        doc.modelspace().add_text("Колодец", height=5, dxfattribs={"insert": (10000, 70)})
        doc.modelspace().add_mtext("\\A1;\\C1;\\pxqc;Труба", dxfattribs={"insert": (10000, 90), "char_height": 2.5})  # codes that keep the size
        doc.modelspace().add_mtext("\\pxql,sm3;Труба Колодец", dxfattribs={"insert": (10000, 110), "char_height": 2.5,
                                                                        "width": 30})  # alignment, spacing, words within the width
        with mock.patch.object(drawing_images, "tamed", wraps=drawing_images.tamed) as through:
            drawing_images.drawn(doc, layout, None, time.monotonic() + 60)
        self.assertNotIn("MTEXT", [c.args[0].dxftype() for c in through.call_args_list])  # its box is sound
        self.assertNotIn("TEXT", [c.args[0].dxftype() for c in through.call_args_list])

    def test_boxes_of_a_big_model_are_counted_within_the_time_limit(self):
        doc, layout = self.viewport_sheet(0)
        block = doc.blocks.new("ДАЛЕКО")
        block.add_line((0, 0), (1, 1))
        for i in range(2000):  # far off the viewport: their boxes are counted before any is drawn
            doc.modelspace().add_blockref("ДАЛЕКО", (10000 + i, 0))
        ticks = itertools.count(0, 0.001)  # a fake clock: every look at it is 1 ms later
        boxes = drawing_images.Boxes()
        with mock.patch.object(drawing_images, "time", types.SimpleNamespace(monotonic=lambda: next(ticks))):
            with self.assertRaises(drawing_images.PictureTimeout):
                drawing_images.drawn(doc, layout, None, 0.1, boxes=boxes)
        self.assertLess(len(boxes._boxes), 500)  # stopped at about 100 boxes, not after all 2000

    def test_box_of_one_big_block_reference_is_counted_within_the_time_limit(self):
        doc, layout = self.viewport_sheet(0)
        doc.blocks.new("ДАЛЕКО").add_line((0, 0), (1, 1))
        plan = doc.blocks.new("ПЛАН")  # the whole plan in one block, as an attached drawing
        for i in range(2000):
            plan.add_blockref("ДАЛЕКО", (i, 0))
        doc.modelspace().add_blockref("ПЛАН", (10000, 0))
        ticks = itertools.count(0, 0.001)  # a fake clock: every look at it is 1 ms later
        parts = mock.Mock(wraps=ezdxf.disassemble.make_primitive)  # ezdxf's own count of boxes goes through it too
        with mock.patch.object(drawing_images, "time", types.SimpleNamespace(monotonic=lambda: next(ticks))), \
                mock.patch("ezdxf.disassemble.make_primitive", parts):
            with self.assertRaises(drawing_images.PictureTimeout):
                drawing_images.drawn(doc, layout, None, 0.1)
        self.assertLess(parts.call_count, 500)  # stopped at about 100 parts of the reference, not after all 2000

    def test_sheet_with_no_viewport_on_the_model_does_not_count_its_boxes(self):
        for name, flags, model_view in (("no viewport", 0, False), ("switched off", drawing_images.VIEWPORT_OFF, True)):
            with self.subTest(name):
                doc, layout = self.viewport_sheet(0, flags=flags)
                if not model_view:
                    layout.delete_entity(next(v for v in layout.viewports() if v.dxf.id != 1))
                layout.add_line((10, 10), (100, 10))
                for i in range(2000):
                    doc.modelspace().add_line((10000 + i, 0), (10000 + i, 1))
                ticks = itertools.count(0, 0.001)
                boxes = drawing_images.Boxes()
                with mock.patch.object(drawing_images, "time", types.SimpleNamespace(monotonic=lambda: next(ticks))):
                    canvas = drawing_images.drawn(doc, layout, None, 0.1, boxes=boxes)  # no PictureTimeout
                self.assertEqual(len(canvas.ax.lines), 1)  # the line of the sheet itself
                self.assertFalse(boxes.has_data)  # the model was not looked at

    def test_sheets_of_one_drawing_share_the_boxes_and_each_shows_its_own_part(self):
        doc, layout = self.viewport_sheet(0)
        for i in range(30):
            doc.modelspace().add_line((10000 + i, 0), (10000 + i, 100))
        other = doc.layouts.new("Лист 2")
        other.page_setup(size=(420, 297), margins=(0, 0, 0, 0), units="mm")
        other.add_viewport(center=(210, 148), size=(400, 280), view_center_point=(10015, 50), view_height=120)
        pics = drawing_images.Pictures(doc, self.dir)
        canvases = []
        real = drawing_images.drawn

        def kept(*args, **kwargs):
            canvases.append((kwargs["boxes"], real(*args, **kwargs)))
            return canvases[-1][1]
        with mock.patch.object(drawing_images, "drawn", side_effect=kept):
            for number, sheet in enumerate((layout, other), 1):
                self.assertTrue(pics.sheet(sheet, number, {"name": sheet.name, "records": [], "viewports": []}, []))
        (first, a), (second, b) = canvases
        self.assertIs(first, second)  # one cache for both sheets
        self.assertEqual(len(a.ax.lines), 10)  # the first sheet: the 10 lines near the origin
        self.assertEqual(len(b.ax.lines), 30)  # the second: the 30 far ones, from the boxes counted for the first

    def test_viewport_switched_off_shows_nothing(self):
        doc, layout = self.viewport_sheet(0, flags=drawing_images.VIEWPORT_OFF)
        canvas = drawing_images.drawn(doc, layout, None, time.monotonic() + 60)
        self.assertEqual(len(canvas.ax.lines), 0)

    def test_sheet_with_no_limits_takes_the_paper_size(self):
        def fill(doc, msp):
            layout = doc.layouts.new("Лист 1")  # no page_setup: no limits in the file
            layout.dxf_layout.dxf.paper_width, layout.dxf_layout.dxf.paper_height = 594, 420
            layout.dxf_layout.dxf.discard("limmin"), layout.dxf_layout.dxf.discard("limmax")
            layout.add_line((10, 10), (500, 400))
        report, md, review, out = self.run_convert(self.build(fill))
        self.assertEqual(report["sheets"][1]["paper"], [594.0, 420.0])
        with Image.open(out / "images" / "sheet-2.png") as im:  # A2, not the default 420 x 297 of ezdxf
            self.assertAlmostEqual(im.width, 594 / 25.4 * 150, delta=3)
            self.assertAlmostEqual(im.height, 420 / 25.4 * 150, delta=3)

    def test_sheet_with_no_limits_in_inches_takes_the_paper_size_in_inches(self):
        layout = ezdxf.new("R2018", setup=True).layouts.new("Лист 1")  # no page_setup: no limits in the file
        plot = layout.dxf_layout.dxf
        plot.paper_width, plot.paper_height, plot.plot_paper_units = 420, 297, 0  # the paper is in mm, the sheet is in inches
        plot.discard("limmin"), plot.discard("limmax")
        limits, inches = drawing_images.sheet_view(layout)
        self.assertAlmostEqual(inches[0], 420 / 25.4, places=2)  # 16.54 inches, not 420
        self.assertAlmostEqual(inches[1], 297 / 25.4, places=2)  # 11.69 inches, not 297
        self.assertEqual([round(v, 2) for v in limits], [0, 0, 16.54, 11.69])  # the paper in the units the sheet is drawn in

    def test_sheet_with_limits_keeps_them_in_the_units_of_the_sheet(self):
        for units, size in (("mm", (594, 420)), ("inch", (16.54, 11.69))):
            layout = ezdxf.new("R2018", setup=True).layouts.new("Лист 1")
            layout.page_setup(size=size, margins=(0, 0, 0, 0), units=units)  # the limits are the paper, in the units of the sheet
            limits, inches = drawing_images.sheet_view(layout)
            per_unit = 1 if units == "inch" else 1 / 25.4  # inches per unit of the sheet
            self.assertEqual([round(v, 2) for v in limits], [0, 0, *size], units)  # as they are in the file
            self.assertEqual([round(v, 2) for v in inches], [round(v * per_unit, 2) for v in size], units)

    def test_sheet_drawn_at_a_plot_scale_takes_the_paper_size_by_that_scale(self):
        for units, per_unit in (("mm", 1 / 25.4), ("inch", 1)):  # inches per unit of the paper
            layout = ezdxf.new("R2018", setup=True).layouts.new("Лист 1")
            layout.page_setup(size=(841, 594) if units == "mm" else (33.11, 23.39), margins=(0, 0, 0, 0), units=units)
            plot = layout.dxf_layout.dxf
            plot.scale_numerator, plot.scale_denominator = 1, 100  # the sheet is drawn 100 units to a unit of paper
            size = (plot.paper_width, plot.paper_height) if units == "mm" else (33.11, 23.39)
            plot.limmin, plot.limmax = (0, 0), (size[0] * 100, size[1] * 100)
            limits, inches = drawing_images.sheet_view(layout)
            self.assertEqual([round(v) for v in limits], [0, 0, round(size[0] * 100), round(size[1] * 100)], units)
            self.assertEqual([round(v, 2) for v in inches], [round(v * per_unit, 2) for v in size], units)  # not 100 times wider

    def test_plot_scale_that_does_not_match_the_paper_is_not_applied(self):
        for units, per_unit in (("mm", 1 / 25.4), ("inch", 1)):  # inches per unit of the paper
            for scale in ((1, 100), (1, 10000), (0, 1), (1, 0), (-1, 100)):
                layout = ezdxf.new("R2018", setup=True).layouts.new("Лист 1")
                size = (841, 594) if units == "mm" else (33.11, 23.39)
                layout.page_setup(size=size, margins=(0, 0, 0, 0), units=units)  # the limits are the paper already
                plot = layout.dxf_layout.dxf
                plot.scale_numerator, plot.scale_denominator = scale
                limits, inches = drawing_images.sheet_view(layout)
                self.assertEqual([round(v, 2) for v in inches], [round(v * per_unit, 2) for v in size], (units, scale))  # not 100 times smaller

    def test_plot_scale_holds_when_the_limits_are_of_another_paper(self):
        layout = ezdxf.new("R2018", setup=True).layouts.new("Лист 1")
        layout.page_setup(size=(420, 297), margins=(0, 0, 0, 0), units="mm")  # paper A3
        plot = layout.dxf_layout.dxf
        plot.scale_numerator, plot.scale_denominator = 1, 100
        plot.limmin, plot.limmax = (0, 0), (21000, 29700)  # limits of an A4 sheet it was copied from, at 1:100
        limits, inches = drawing_images.sheet_view(layout)
        self.assertEqual([round(v, 2) for v in inches], [round(210 / 25.4, 2), round(297 / 25.4, 2)])  # nearer A3 by the scale than without

    def test_sheet_with_no_limits_at_a_plot_scale_takes_the_paper_size(self):
        layout = ezdxf.new("R2018", setup=True).layouts.new("Лист 1")  # no page_setup: no limits in the file
        plot = layout.dxf_layout.dxf
        plot.paper_width, plot.paper_height = 841, 594
        plot.scale_numerator, plot.scale_denominator = 1, 100
        limits, inches = drawing_images.sheet_view(layout)
        self.assertEqual([round(v, 2) for v in inches], [round(841 / 25.4, 2), round(594 / 25.4, 2)])  # the paper size is in mm of paper: no scale

    def test_when_the_whole_model_hits_its_limit_the_frames_are_drawn_one_by_one(self):
        def fill(doc, msp):
            self.form3(msp, 1000, 500)
            msp.add_line((300, 600), (900, 900))
        real = drawing_images.drawn
        calls = []

        def once(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise drawing_images.PictureTimeout
            return real(*args, **kwargs)
        with mock.patch.object(drawing_images, "drawn", side_effect=once):
            report, md, review, out = self.run_convert(self.build(fill))
        self.assertGreater(len(calls), 2)  # the whole model once, then each part
        names = {p.name for p in (out / "images").glob("*.png")}
        self.assertTrue({"model.png", "frame-1.png"} <= names)
        self.assertNotIn("дольше", review)  # the row of the failed whole figure is gone: the parts are drawn


if __name__ == "__main__":
    unittest.main()
