"""Scores the saved answers against the references: a table per set to the screen and to
results/summary.md, a row per block and engine to results/<set>-blocks.tsv.

  python -m bench.score

Engines: rapid, v6, vl (after clean_vl) and combo (RapidOCR, PaddleOCR-VL where the weakest
RapidOCR line is below VL_BELOW, as docs-rentgen does). A second table per set scores combo at
the thresholds of THRESHOLDS: blocks sent to VL, answers vl_suspect rejected, an estimate of the
time. Set A counts only blocks whose reference is checked by eye (reference.jsonl, "checked": true)."""
from __future__ import annotations

import json

from bench import metrics
from bench.files import data_dir, read_jsonl, references
from docs_rentgen.core import VL_BELOW, clean_vl, vl_suspect

NAMES = {"rapid": "RapidOCR, Cyrillic PP-OCRv5", "rapid-tight": "RapidOCR, тесные рамки (V6_DET)", "v6": "PP-OCRv6 medium Cyrillic",
         "vl": "PaddleOCR-VL-1.6 (после clean_vl)", "combo": "RapidOCR + PaddleOCR-VL ниже 0,85"}
THRESHOLDS = (0.85, 0.90, 0.95, 1.01)  # combo thresholds to compare; 1.01 sends every block
HEAD = ("| Движок | Блоков | Ошибки в символах | Числа | Блоков без ошибки в числах "
        "| Слов не из эталона | Время, с/стр. |\n|---|---|---|---|---|---|---|")
LEVEL_HEAD = ("| Порог | В VL, блоков | Отброшено vl_suspect | Ошибки в символах | Числа "
              "| Блоков без ошибки в числах | Слов не из эталона | Время, с/стр. (оценка) |\n"
              "|---|---|---|---|---|---|---|---|")


def rows_of(set_name, engine):
    return {r["id"]: r for r in read_jsonl(data_dir() / "results" / f"{set_name}-{engine}.jsonl")}


def combo_answers(rapid, vl, below=VL_BELOW):
    """{block id: text} of combo at a threshold from the rapid and vl rows."""
    return {k: metrics.combo(r["text"], r["conf"], (vl.get(k) or {}).get("text"), below)
            for k, r in rapid.items()}


def answers(set_name, engine):
    """{block id: text} of an engine, None when its results are missing."""
    if engine == "combo":
        rapid, vl = rows_of(set_name, "rapid"), rows_of(set_name, "vl")
        return combo_answers(rapid, vl) if rapid and vl else None
    rows = rows_of(set_name, engine)
    if not rows:
        return None
    if engine == "vl":
        return {k: clean_vl(r["text"]) if r["text"] is not None else "" for k, r in rows.items()}
    return {k: r["text"] for k, r in rows.items()}


def meta_of(set_name, engine):
    path = data_dir() / "results" / f"{set_name}-{engine}.meta.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def seconds_per_page(set_name, engine):
    meta = None if engine == "combo" else meta_of(set_name, engine)
    if meta is None:
        return "—"
    return f"{meta['seconds'] / max(1, meta['pages']):.1f}".replace(".", ",")


def sent_to_vl(rapid, vl, below):
    """(blocks sent to VL, of them rejected by vl_suspect) at a threshold, over all blocks."""
    sent = [k for k, r in rapid.items()
            if r["conf"] < below and (vl.get(k) or {}).get("text") is not None]
    rejected = sum(bool(vl_suspect(clean_vl(vl[k]["text"]), rapid[k]["text"])) for k in sent)
    return len(sent), rejected


def combo_seconds(set_name, share):
    """Estimated seconds per page of combo: the RapidOCR pass plus the share of blocks sent
    to VL times the VL time of all blocks (VL time grows with the blocks it reads)."""
    rapid, vl = meta_of(set_name, "rapid"), meta_of(set_name, "vl")
    if rapid is None or vl is None:
        return "—"
    seconds = rapid["seconds"] / max(1, rapid["pages"]) + share * vl["seconds"] / max(1, vl["pages"])
    return f"{seconds:.1f}".replace(".", ",")


def level_table(set_name, refs, tsv):
    """Combo scored at every threshold of THRESHOLDS."""
    rapid, vl = rows_of(set_name, "rapid"), rows_of(set_name, "vl")
    if not rapid or not vl:
        return []
    lines = [LEVEL_HEAD]
    for below in THRESHOLDS:
        hyps = combo_answers(rapid, vl, below)
        s = metrics.summary(refs, hyps)
        sent, rejected = sent_to_vl(rapid, vl, below)
        label = "все блоки" if below > 1 else f"{below:.2f}".replace(".", ",")
        lines.append(f"| {label} | {sent}/{len(rapid)} | {rejected} | {percent(s['cer'], 1)} "
                     f"| {percent(s['num_right'], s['num_total'])} "
                     f"| {s['num_blocks_ok']}/{s['num_blocks']} | {s['unknown']} "
                     f"| {combo_seconds(set_name, sent / len(rapid))} |")
        tsv += ["\t".join([set_name, k, f"combo@{below:.2f}", f"{metrics.cer([(ref, hyps.get(k) or '')]):.4f}",
                           ref.replace("\n", " "), (hyps.get(k) or "").replace("\n", " ")])
                for k, ref in refs.items()]
    return lines


def percent(part, whole):
    return f"{100 * part / whole:.2f}%".replace(".", ",") if whole else "—"


def table(set_name, refs, tsv):
    lines = [HEAD]
    for engine, name in NAMES.items():
        hyps = answers(set_name, engine)
        if hyps is None:
            continue
        s = metrics.summary(refs, hyps)
        lines.append(f"| {name} | {s['blocks']} | {percent(s['cer'], 1)} "
                     f"| {percent(s['num_right'], s['num_total'])} "
                     f"| {s['num_blocks_ok']}/{s['num_blocks']} | {s['unknown']} "
                     f"| {seconds_per_page(set_name, engine)} |")
        for k, ref in refs.items():
            hyp = hyps.get(k) or ""
            tsv.append("\t".join([set_name, k, engine, f"{metrics.cer([(ref, hyp)]):.4f}",
                                  ref.replace("\n", " "), hyp.replace("\n", " ")]))
    return lines


def main():
    out, tsv = [], {}
    for set_name, title in (("a", "Набор А — сканы"), ("b", "Набор Б — текстовый слой, плохой скан")):
        refs = references(set_name)
        unchecked = sum(not r.get("checked") for r in
                        read_jsonl(data_dir() / set_name / "reference.jsonl"))
        out += [f"## {title}", "", f"Блоков с эталоном: {len(refs)}; не сверено: {unchecked}.", ""]
        tsv[set_name] = ["set\tid\tengine\tcer\treference\tanswer"]
        out += table(set_name, refs, tsv[set_name]) + [""]
        levels = level_table(set_name, refs, tsv[set_name])
        if levels:
            out += ["Связка RapidOCR + PaddleOCR-VL при разных порогах:", ""] + levels + [""]
    text = "\n".join(out)
    results = data_dir() / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "summary.md").write_text(text, encoding="utf-8")
    for set_name, rows in tsv.items():
        (results / f"{set_name}-blocks.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
