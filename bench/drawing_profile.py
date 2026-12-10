"""Where the time of the pictures of a drawing goes: python bench/drawing_profile.py <file.dxf> [--limits]

Runs what the service runs for a DXF (drawing.load, place, model_part, sheets_of, drawing_images.make)
and prints, with no text or names of the drawing: the time of each stage; for each picture the
time of drawing (ezdxf Frontend into a matplotlib figure) and of savefig apart, its size in pixels and
the entities drawn by type (nested ones in blocks and viewports too) with the time spent in each type
apart from its children; the entities of the model and of each sheet by type; cProfile top 20 by
cumulative time and top 15 by own time. --text and --hatch draw texts and hatches by another
ezdxf policy (TextPolicy, HatchPolicy names) to see what a simpler drawing would save. Two trials of
cheaper code: --no-patch-limits stops matplotlib from widening the data limits by the exact extents of
every patch added (Axes._update_patch_limits; the axes limits are set by hand anyway), --rough-boxes
takes the boxes of the artists for culling from the min and max of their vertices instead of the exact
Bezier extents (Path.get_extents). --limits keeps the limits of the service (MAX_SECONDS, TOTAL_SECONDS); without it
they are lifted so that the whole cost is seen. Pictures go to a temporary folder, removed at the end."""
from __future__ import annotations

import argparse
import collections
import cProfile
import io
import math
import pstats
import sys
import tempfile
import time
from pathlib import Path

from ezdxf.addons.drawing import config as ezconfig
from ezdxf.addons.drawing import frontend as ezfront

from docs_rentgen import drawing, drawing_images as di

TOP_TYPES = 8  # entity types shown per picture
PROFILE_ROWS = 20  # rows of the cProfile table


class Meter:
    """Counts and times the entities drawn by ezdxf: exclusive seconds per type (children taken off)."""

    def __init__(self):
        self.count, self.seconds, self.stack = collections.Counter(), collections.Counter(), []
        self.original = ezfront.Frontend.draw_entity

    def install(self):
        meter, original = self, self.original

        def draw_entity(front, entity, properties):
            kind = entity.dxftype()
            meter.count[kind] += 1
            meter.stack.append(0.0)
            start = time.perf_counter()
            try:
                return original(front, entity, properties)
            finally:
                spent = time.perf_counter() - start
                children = meter.stack.pop()
                meter.seconds[kind] += spent - children
                if meter.stack:
                    meter.stack[-1] += spent
        ezfront.Frontend.draw_entity = draw_entity

    def take(self):
        """Counts and seconds since the last take."""
        out = (self.count, self.seconds)
        self.count, self.seconds = collections.Counter(), collections.Counter()
        return out


class Pictures:
    """Wraps drawing_images.drawn and saved: one row per figure drawn and per picture saved."""

    def __init__(self, meter):
        self.meter, self.rows = meter, []
        self.drawn, self.saved = di.drawn, di.saved

    def install(self):
        def drawn(doc, layout, keep, until, dpi=di.DPI):
            self.meter.take()
            start = time.perf_counter()
            canvas = self.drawn(doc, layout, keep, until, dpi)
            count, seconds = self.meter.take()
            kind = "model" if layout.is_modelspace else "sheet"
            self.rows.append({"what": f"draw {kind}", "seconds": time.perf_counter() - start,
                              "objects": "all" if keep is None else len(keep), "count": count, "by_type": seconds,
                              "artists": len(canvas.ax.lines) + len(canvas.ax.patches) + len(canvas.ax.collections)})
            return canvas

        def saved(canvas, path, region, inches, dpi=di.DPI, cull=False, keep=None):
            start = time.perf_counter()
            self.saved(canvas, path, region, inches, dpi, cull, keep)
            self.rows.append({"what": f"save {Path(path).name}", "seconds": time.perf_counter() - start,
                              "pixels": f"{round(inches[0] * dpi)}x{round(inches[1] * dpi)}", "dpi": round(dpi),
                              "kb": Path(path).stat().st_size // 1024})
        di.drawn, di.saved = drawn, saved
        culled = di.show_only

        def show_only(canvas, region, margin=0.02):
            start = time.perf_counter()
            fresh = canvas.boxes is None
            culled(canvas, region, margin)
            self.rows.append({"what": "  boxes of artists" if fresh else "  hide off region",
                              "seconds": time.perf_counter() - start, "pixels": "-", "dpi": "-", "kb": "-"})
        di.show_only = show_only


def policies(text, hatch):
    """Makes drawing_images.drawn use the given text and hatch policies of ezdxf."""
    if not text and not hatch:
        return
    original = ezconfig.Configuration
    extra = {**({"text_policy": ezconfig.TextPolicy[text]} if text else {}),
             **({"hatch_policy": ezconfig.HatchPolicy[hatch]} if hatch else {})}
    ezconfig.Configuration = lambda **kw: original(**{**kw, **extra})


def types_of(entities):
    return collections.Counter(e.dxftype() for e in entities)


def short(counter, n=TOP_TYPES):
    return ", ".join(f"{k} {v}" for k, v in counter.most_common(n))


def short_seconds(counter, n=TOP_TYPES):
    return ", ".join(f"{k} {v:.1f}" for k, v in counter.most_common(n) if v >= 0.05)


def timed(stages, name, fn, *args):
    start = time.perf_counter()
    value = fn(*args)
    stages.append((name, time.perf_counter() - start))
    return value


def print_entities(doc, sheets):
    print("\n## Entities (top level)\n")
    print(f"- model: {len(doc.modelspace())}: {short(types_of(doc.modelspace()), 12)}")
    blocks = sum(len(b) for b in doc.blocks if not b.name.startswith("*") or b.name.upper().startswith(("*U", "*D")))
    print(f"- block definitions: {len(doc.blocks)} blocks, {blocks} entities in them")
    for i, s in enumerate(sheets, 1):
        layout = doc.layouts.get(s["name"])
        print(f"- sheet {i}: {len(layout)}: {short(types_of(layout))}; drawn: {drawing.drawn(s)}")


def print_pictures(rows):
    print("\n## Pictures\n")
    print("| step | seconds | objects / pixels | entities drawn | seconds by type (exclusive) |")
    print("|---|---|---|---|---|")
    for r in rows:
        if r["what"].startswith("draw"):
            print(f"| {r['what']} | {r['seconds']:.1f} | {r['objects']} objects, {r['artists']} artists |"
                  f" {sum(r['count'].values())}: {short(r['count'])} | {short_seconds(r['by_type'])} |")
        else:
            print(f"| {r['what']} | {r['seconds']:.1f} | {r['pixels']} at {r['dpi']} dpi, {r['kb']} KB | | |")


def trials(no_patch_limits, rough_boxes):
    """Swaps in the cheaper code of the trials asked for."""
    if no_patch_limits:
        from matplotlib.axes import Axes
        Axes._update_patch_limits = lambda self, patch: None
    if rough_boxes:
        di.artist_box = rough_box


def rough_box(a):
    """artist_box from the min and max of the vertices (control points of curves included): a box a bit
    wider than the exact one, which is enough to cull."""
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.path import Path as MplPath
    try:
        if isinstance(a, Line2D):
            path, transform = a.get_path(), None
        elif isinstance(a, Patch):
            path, transform = a.get_path(), a.get_patch_transform()
        else:
            return di.artist_box(a)
        v = path.vertices if path.codes is None else path.vertices[path.codes != MplPath.CLOSEPOLY]
        v = v if transform is None else transform.transform(v)
    except Exception:  # as artist_box: an artist with no box is always drawn
        return None
    if not len(v):
        return None
    (x0, y0), (x1, y1) = np.nanmin(v, axis=0), np.nanmax(v, axis=0)
    values = [float(x0), float(y0), float(x1), float(y1)]
    return values if all(math.isfinite(x) for x in values) else None


def run(path, out, limits, text=None, hatch=None):
    if not limits:
        di.MAX_SECONDS, di.TOTAL_SECONDS = 10 ** 6, 10 ** 6
    policies(text, hatch)
    meter = Meter()
    meter.install()
    pictures = Pictures(meter)
    pictures.install()
    stages = []
    doc, _auditor, _notes = timed(stages, "load (ezdxf recover)", drawing.load, path)
    every = timed(stages, "place (inventory of the model)", drawing.place, doc.modelspace(), drawing.SPACE)
    records, _found, _all, model_stamps = timed(stages, "model_part (texts, stamps)", drawing.model_part, every, None)
    sheets = timed(stages, "sheets_of", drawing.sheets_of, doc, _all)
    profile = cProfile.Profile()
    start = time.perf_counter()
    profile.enable()
    pics = di.make(doc, out, every, [(i, s) for i, s in enumerate(sheets, 1) if drawing.drawn(s)],
                   model_stamps, drawing.main_box(records), records, None)
    profile.disable()
    stages.append(("pictures (drawing_images.make)", time.perf_counter() - start))
    return doc, sheets, stages, pictures.rows, pics, profile


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dxf")
    parser.add_argument("--text", help="ezdxf TextPolicy: FILLING (as the service), OUTLINE, REPLACE_RECT, IGNORE")
    parser.add_argument("--hatch", help="ezdxf HatchPolicy: NORMAL (as the service), SHOW_OUTLINE, IGNORE")
    parser.add_argument("--no-patch-limits", action="store_true", help="trial: no Axes._update_patch_limits")
    parser.add_argument("--rough-boxes", action="store_true", help="trial: boxes for culling by min/max of vertices")
    parser.add_argument("--limits", action="store_true", help="keep MAX_SECONDS and TOTAL_SECONDS of the service")
    args = parser.parse_args()
    trials(args.no_patch_limits, args.rough_boxes)
    with tempfile.TemporaryDirectory() as out:
        doc, sheets, stages, rows, pics, profile = run(args.dxf, out, args.limits, args.text, args.hatch)
    print("## Stages\n")
    for name, seconds in stages:
        print(f"- {name}: {seconds:.1f} s")
    print(f"- pictures made: {len(pics.sheets)} sheets, {len(pics.frames)} frames, {len(pics.model)} model;"
          f" not made: {len(pics.problems)}")
    print_entities(doc, sheets)
    print_pictures(rows)
    stream = io.StringIO()
    pstats.Stats(profile, stream=stream).sort_stats("cumulative").print_stats(PROFILE_ROWS)
    print("\n## cProfile, top by cumulative time\n\n```")
    print("\n".join(line for line in stream.getvalue().splitlines() if line.strip()))
    print("```")
    stream = io.StringIO()
    pstats.Stats(profile, stream=stream).sort_stats("tottime").print_stats(15)
    print("\n## cProfile, top by own time\n\n```")
    print("\n".join(line for line in stream.getvalue().splitlines() if line.strip()))
    print("```")
    return 0


if __name__ == "__main__":
    sys.exit(main())
