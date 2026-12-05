"""Builds the sets of the OCR comparison from sources.json in BENCH_DATA.

  python -m bench.build a --server http://gpu-host:8080   # scans: pages, MinerU blocks, drafts
  python -m bench.build b                                 # text layer: bad scans and references
  python -m bench.build sheets                            # set A crops to check references by eye

sources.json: {"a": [{"path": "<файл>.pdf", "pages": [3, 4]}], "b": [...]}, pages from 1.
The service key comes from RENTGEN_KEY; the job is deleted on the service after download."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pymupdf as fitz

from bench.files import data_dir, read_jsonl, write_jsonl
from docs_rentgen import core

SCAN_SOURCES = {"ocr", "ocr-vl"}  # blocks.jsonl: scan text blocks read by OCR
B_DPI, B_BLUR, B_NOISE, B_JPEG = 200, 0.7, 14, 35  # a bad scan: dpi, blur px, noise sigma, quality
B_SEED = 7  # the same noise on every build
SHEET_DPI, SHEET_WIDTH, SHEET_BLOCKS = 150, 1400, 8  # contact sheets of set A


def extract(src, pages, dest):
    """A PDF of the chosen pages (from 1) of src."""
    with fitz.open(src) as doc, fitz.open() as out:
        for n in pages:
            out.insert_pdf(doc, from_page=n - 1, to_page=n - 1)
        dest.parent.mkdir(parents=True, exist_ok=True)
        out.save(dest)


def parse_on_service(pdfs, server, out):
    """One job with all the PDFs, its zip unpacked into out, then DELETE on the service."""
    key = os.environ.get(core.KEY_ENV)
    if not key:
        sys.exit(f"нет ключа сервиса: задайте {core.KEY_ENV}")
    client = core.Client(server, key)
    job = client.submit(pdfs, {"tier": "advanced", "text_ocr": "paddle-vl"})
    try:
        job = core.wait_job(client, job)
        if job["state"] != "done":
            sys.exit(core.job_error(job))
        core.unpack(client, job["id"], out)
    finally:
        client.ask("DELETE", f"/jobs/{job['id']}")
        print(f"Задание {job['id']} удалено на сервисе", flush=True)


def scan_items(name, records):
    """Set A blocks of one PDF: scan text blocks with a box, the service's text as a draft."""
    items, seen = [], {}
    for r in records:
        if r.get("source") in SCAN_SOURCES and r.get("bbox"):
            key = block_key(name, r["page"], r["bbox"])
            seen[key] = seen.get(key, 0) + 1  # two blocks in one box: told apart by order
            items.append({"id": key if seen[key] == 1 else f"{key}-{seen[key]}",
                          "pdf": f"a/pdf/{name}.pdf", "page": r["page"], "bbox": r["bbox"],
                          "draft": r["text"]})
    return items


def block_key(name, page, bbox):
    """Id of a block from its page and box (not from its place in the answer): the same block
    keeps its id when the set is rebuilt. The box is rounded to 0.1% of the page."""
    box = ",".join(f"{v:.3f}" for v in bbox)
    return f"{name}-p{page}-{hashlib.sha1(box.encode()).hexdigest()[:8]}"


def merge_references(items, old):
    """(rows for reference.jsonl, checked old rows with no block now). A block with an old row
    keeps it (the checked text); a new one gets the draft, unchecked."""
    have = {r["id"]: r for r in old}
    rows = [have.get(it["id"]) or {"id": it["id"], "text": it["draft"], "checked": False}
            for it in items]
    ids = {it["id"] for it in items}
    return rows, [r for r in old if r.get("checked") and r["id"] not in ids]


def build_a(sources, server):
    root = data_dir()
    pdfs = []
    for i, src in enumerate(sources):
        pdfs.append(root / "a" / "pdf" / f"a{i}.pdf")
        extract(src["path"], src["pages"], pdfs[-1])
    with tempfile.TemporaryDirectory() as tmp:
        parse_on_service(pdfs, server, Path(tmp))
        items = []
        for pdf in pdfs:
            items += scan_items(pdf.stem, read_jsonl(Path(tmp) / pdf.stem / "blocks.jsonl"))
            shutil.copyfile(Path(tmp) / pdf.stem / "mineru.zip", root / "a" / f"{pdf.stem}.zip")
    write_jsonl(root / "a" / "items.jsonl", items)
    ref_path = root / "a" / "reference.jsonl"
    rows, lost = merge_references(items, read_jsonl(ref_path))
    write_jsonl(ref_path, rows)
    if lost:
        write_jsonl(root / "a" / "reference.lost.jsonl", lost)
        print(f"ВНИМАНИЕ: {len(lost)} сверенных эталонов без блока в новой сборке, "
              f"сохранены в a/reference.lost.jsonl: {', '.join(r['id'] for r in lost)}",
              flush=True)
    print(f"Набор А: {len(pdfs)} файлов, {len(items)} блоков", flush=True)


def bad_scan(page, rng):
    """JPEG bytes of the page as a poor scan: grey, blurred, noisy, low quality."""
    pix = page.get_pixmap(dpi=B_DPI, colorspace=fitz.csGRAY, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    img = cv2.GaussianBlur(img, (0, 0), B_BLUR).astype(np.float32)
    img = np.clip(img + rng.normal(0, B_NOISE, img.shape), 0, 255).astype(np.uint8)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, B_JPEG])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return jpg.tobytes()


def text_lines(page):
    """[(bbox in shares of the page, text)] of the text layer, a line each: a crop of a whole
    paragraph is too long for one VLM answer. Lines with broken characters (\\ufffd, control
    ones) are left out: their reference is not the printed text."""
    w, h = page.rect.width, page.rect.height
    found = []
    for block in page.get_text("dict", sort=True)["blocks"]:
        for line in block.get("lines", []):
            text = " ".join("".join(s["text"] for s in line["spans"]).split())
            broken = any(c == "\ufffd" or ord(c) < 32 for c in text)
            if text and not broken and any(c.isalnum() for c in text):
                x0, y0, x1, y1 = line["bbox"]
                found.append(([x0 / w, y0 / h, x1 / w, y1 / h], text))
    return found


def build_b(sources):
    root, rng = data_dir(), np.random.default_rng(B_SEED)
    items, refs = [], []
    for i, src in enumerate(sources):
        name = f"b{i}"
        with fitz.open(src["path"]) as doc, fitz.open() as out:
            for k, n in enumerate(src["pages"], 1):
                page = doc[n - 1]
                if page.rotation:
                    sys.exit(f"{name}: страница {n} повёрнута, возьмите другую")
                new = out.new_page(width=page.rect.width, height=page.rect.height)
                new.insert_image(new.rect, stream=bad_scan(page, rng))
                for j, (bbox, text) in enumerate(text_lines(page)):
                    key = f"{name}-p{k}-{j}"
                    items.append({"id": key, "pdf": f"b/pdf/{name}.pdf", "page": k, "bbox": bbox})
                    refs.append({"id": key, "text": text, "checked": True})
            (root / "b" / "pdf").mkdir(parents=True, exist_ok=True)
            out.save(root / "b" / "pdf" / f"{name}.pdf")
    write_jsonl(root / "b" / "items.jsonl", items)
    write_jsonl(root / "b" / "reference.jsonl", refs)
    print(f"Набор Б: {len(sources)} файлов, {len(items)} блоков", flush=True)


def build_sheets():
    """Contact sheets of set A: SHEET_BLOCKS crops a picture, each under its id, and a text
    file with the drafts to compare (a/review/NN.png and NN.txt)."""
    root = data_dir()
    items = read_jsonl(root / "a" / "items.jsonl")
    drafts = {r["id"]: r for r in read_jsonl(root / "a" / "reference.jsonl")}
    out = root / "a" / "review"
    out.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(items), SHEET_BLOCKS):
        chunk = items[start:start + SHEET_BLOCKS]
        tiles = [tile(root, it) for it in chunk]
        cv2.imwrite(str(out / f"{start // SHEET_BLOCKS:02d}.png"), np.vstack(tiles))
        (out / f"{start // SHEET_BLOCKS:02d}.txt").write_text(
            "".join(f"== {it['id']}\n{drafts.get(it['id'], {}).get('text', '')}\n"
                    for it in chunk), encoding="utf-8")
    print(f"Листы сверки: {out}", flush=True)


def tile(root, item):
    """One crop on a white strip SHEET_WIDTH wide, its id written above it."""
    with fitz.open(root / item["pdf"]) as doc:
        png = core.crop_png(doc[item["page"] - 1], item["bbox"], SHEET_DPI)
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if img.shape[1] > SHEET_WIDTH:
        img = cv2.resize(img, (SHEET_WIDTH, img.shape[0] * SHEET_WIDTH // img.shape[1]))
    strip = np.full((img.shape[0] + 30, SHEET_WIDTH, 3), 255, np.uint8)
    cv2.putText(strip, item["id"], (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
    strip[30:, :img.shape[1]] = img
    cv2.line(strip, (0, strip.shape[0] - 1), (SHEET_WIDTH, strip.shape[0] - 1), (0, 0, 0), 2)
    return strip


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bench.build", description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["a", "b", "sheets"])
    ap.add_argument("--server", help="адрес сервиса docs-rentgen для набора А")
    args = ap.parse_args(argv)
    if args.what == "sheets":
        return build_sheets()
    sources = json.loads((data_dir() / "sources.json").read_text(encoding="utf-8"))[args.what]
    if args.what == "b":
        return build_b(sources)
    if not args.server:
        ap.error("для набора А нужен --server")
    return build_a(sources, args.server)


if __name__ == "__main__":
    main()
