"""Runs one engine over one set and saves its answers to results/<set>-<engine>.jsonl.

  python -m bench.run a rapid   # RapidOCR as in docs-rentgen: Cyrillic PP-OCRv5, whole page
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
from docs_rentgen.ocr import model_dir
from docs_rentgen.service.engines import OllamaVL

DPI = 240  # pages for RapidOCR and crops for the VLM, as in docs-rentgen
VL_PAD_PT = 6 * 72 / DPI  # 6 px margins around a crop
VL_MODEL = "hf.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF"  # the service default
VL_THREADS, VL_BUDGET = 8, 3600  # parallel requests; s for the whole set
V6_DIR = "models/pp-ocrv6-medium-cyrillic"
V6_SHAPE = [3, 48, 640]  # RecResizeImg of the model's inference.yml


def v6_keys(model):
    """The model's alphabet (inference.yml) as RapidOCR's keys file, written once."""
    keys = model / "keys.txt"
    if not keys.is_file():
        spec = yaml.safe_load((model / "inference.yml").read_text(encoding="utf-8"))
        chars = spec["PostProcess"]["character_dict"]
        keys.write_text("\n".join(str(c) for c in chars) + "\n", encoding="utf-8")
    return keys


def v6_engine():
    """RapidOCR with docs-rentgen's settings (docs_rentgen/ocr.py), PP-OCRv6 recognition."""
    from rapidocr import RapidOCR
    from rapidocr.utils.typings import LangRec, ModelType, OCRVersion
    model = data_dir() / V6_DIR
    if not (model / "inference.onnx").is_file():
        sys.exit(f"нет модели {model / 'inference.onnx'}: скачайте её (bench/README.md)")
    root = model_dir()
    root.mkdir(parents=True, exist_ok=True)
    return RapidOCR(params={
        "Rec.lang_type": LangRec.CYRILLIC, "Rec.model_path": str(model / "inference.onnx"),
        "Rec.rec_keys_path": str(v6_keys(model)), "Rec.rec_img_shape": V6_SHAPE,
        "Det.ocr_version": OCRVersion.PPOCRV4, "Det.model_type": ModelType.MOBILE,
        "Global.text_score": 0.0, "Det.mean": [0.485, 0.456, 0.406],
        "Det.std": [0.229, 0.224, 0.225], "Det.limit_side_len": 1600, "Det.limit_type": "max",
        "Rec.rec_batch_num": 1, "Global.use_cls": False, "Global.log_level": "warning",
        "Global.max_side_len": 4000, "EngineConfig.onnxruntime.intra_op_num_threads": 4,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1, "Global.model_root_dir": str(root),
    })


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
                png = core.crop_png(doc[page_no - 1], it["bbox"], DPI, pad=VL_PAD_PT)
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
    ap.add_argument("engine", choices=["rapid", "v6", "vl"])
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
        rows, seconds, pages = run_ocr(items, ocr)
    out = data_dir() / "results" / f"{args.set}-{args.engine}"
    write_jsonl(out.with_suffix(".jsonl"), rows)
    meta = {"set": args.set, "engine": args.engine, "pages": pages, "blocks": len(rows),
            "answered": sum(r["text"] is not None for r in rows), "seconds": round(seconds, 1)}
    out.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
