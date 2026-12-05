"""Runs one engine over one set and saves its answers to results/<set>-<engine>.jsonl.

  python -m bench.run a rapid   # RapidOCR as in docs-rentgen: Cyrillic PP-OCRv5, whole page
  python -m bench.run a rapid-tight  # RapidOCR with the tight detector boxes of V6_DET (a check, not the service)
  python -m bench.run a v6      # the same RapidOCR with PP-OCRv6 medium Cyrillic recognition
  python -m bench.run a vl      # PaddleOCR-VL through Ollama, a crop per block

vl needs BENCH_OLLAMA_URL (the Ollama of the service, e.g. http://gpu-host:11434);
BENCH_VL_MODEL changes the model. v6 needs the model in models/pp-ocrv6-medium-cyrillic/
(inference.onnx and inference.yml from metrika-labs/PP-OCRv6_medium_rec_cyrillic_onnx)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from itertools import groupby

import pymupdf as fitz
import yaml

from bench.files import data_dir, read_jsonl, write_jsonl
from docs_rentgen import core
from docs_rentgen.ocr import rapid_params
from docs_rentgen.service.engines import OllamaVL

DPI = 240  # pages for RapidOCR and crops for the VLM, as in docs-rentgen
VL_MODEL = "hf.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF"  # the service default
VL_THREADS, VL_BUDGET = 8, 3600  # parallel requests; s for the whole set
V6_DIR = "models/pp-ocrv6-medium-cyrillic"
V6_SHAPE = [3, 48, 640]  # RecResizeImg of the model's inference.yml
# Tight detector boxes for v6: with RapidOCR's dilation and unclip 1.6 a line crop catches the
# strokes of its neighbours, and PP-OCRv6 medium drops spaces and most letters of such a line
# (set B: 23.2% CER -> 1.1%, docs-rentgen-7tm.3). PP-OCRv5 mobile does not care.
V6_DET = {"Det.use_dilation": False, "Det.unclip_ratio": 1.2}


def v6_keys(model):
    """The model's alphabet (inference.yml) as RapidOCR's keys file, written once."""
    keys = model / "keys.txt"
    if not keys.is_file():
        spec = yaml.safe_load((model / "inference.yml").read_text(encoding="utf-8"))
        chars = spec["PostProcess"]["character_dict"]
        keys.write_text("\n".join(str(c) for c in chars) + "\n", encoding="utf-8")
    return keys


def v6_engine():
    """RapidOCR with docs-rentgen's settings (ocr.rapid_params), PP-OCRv6 recognition, V6_DET."""
    from rapidocr import RapidOCR
    from rapidocr.utils.typings import LangRec
    model = data_dir() / V6_DIR
    if not (model / "inference.onnx").is_file():
        sys.exit(f"нет модели {model / 'inference.onnx'}: скачайте её (bench/README.md)")
    params = rapid_params()
    for k in ("Rec.ocr_version", "Rec.model_type"):  # the model comes from a file, not a version
        del params[k]
    params.update({"Rec.lang_type": LangRec.CYRILLIC, "Rec.model_path": str(model / "inference.onnx"),
                   "Rec.rec_keys_path": str(v6_keys(model)), "Rec.rec_img_shape": V6_SHAPE,
                   **V6_DET})
    return RapidOCR(params=params)


def pages_of(items):
    """[((pdf, page), [items])] in file order."""
    key = lambda it: (it["pdf"], it["page"])  # noqa: E731
    return [(k, list(g)) for k, g in groupby(sorted(items, key=key), key=key)]


def run_ocr(items, ocr):
    """Whole page through RapidOCR, block text = its lines inside the box (core.Page)."""
    rows, seconds, pages = [], 0.0, pages_of(items)
    for (pdf, page_no), its in pages:
        with fitz.open(data_dir() / pdf) as doc:
            pg = core.Page(doc[page_no - 1], ocr, DPI)
            start = time.monotonic()
            pg.lines  # noqa: B018 - one OCR pass of the page, timed alone
            seconds += time.monotonic() - start
            rows += [{"id": it["id"], "text": pg.ocr_in(it["bbox"]),
                      "conf": pg.ocr_confidence(it["bbox"])} for it in its]
    return rows, seconds, len(pages)


def run_vl(items):
    """A crop per block to PaddleOCR-VL; raw answers (score.py applies clean_vl)."""
    url = os.environ.get("BENCH_OLLAMA_URL")
    if not url:
        sys.exit("нет адреса Ollama: задайте BENCH_OLLAMA_URL")
    crops, pages = {}, pages_of(items)
    for (pdf, page_no), its in pages:
        with fitz.open(data_dir() / pdf) as doc:
            for it in its:
                png = core.crop_png(doc[page_no - 1], it["bbox"], DPI)  # default pad, as read_blocks
                if png is not None:
                    crops[it["id"]] = png
    vl = OllamaVL(url, os.environ.get("BENCH_VL_MODEL") or VL_MODEL, threads=VL_THREADS,
                  budget=VL_BUDGET)
    start = time.monotonic()
    texts = vl.read(crops)
    seconds = time.monotonic() - start
    return [{"id": it["id"], "text": texts.get(it["id"])} for it in items], seconds, len(pages)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bench.run", description=__doc__.splitlines()[0])
    ap.add_argument("set", choices=["a", "b"])
    ap.add_argument("engine", choices=["rapid", "rapid-tight", "v6", "vl"])
    args = ap.parse_args(argv)
    items = read_jsonl(data_dir() / args.set / "items.jsonl")
    if not items:
        sys.exit(f"набор {args.set} пуст: сначала python -m bench.build {args.set}")
    if args.engine == "vl":
        rows, seconds, pages = run_vl(items)
    else:
        ocr = core.OCR()
        if args.engine == "v6":
            ocr.engine = v6_engine()  # OCR.run builds its own engine only when there is none
        elif args.engine == "rapid-tight":
            from rapidocr import RapidOCR
            ocr.engine = RapidOCR(params={**rapid_params(), **V6_DET})
        rows, seconds, pages = run_ocr(items, ocr)
    out = data_dir() / "results" / f"{args.set}-{args.engine}"
    write_jsonl(out.with_suffix(".jsonl"), rows)
    meta = {"set": args.set, "engine": args.engine, "pages": pages, "blocks": len(rows),
            "answered": sum(r["text"] is not None for r in rows), "seconds": round(seconds, 1)}
    out.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
