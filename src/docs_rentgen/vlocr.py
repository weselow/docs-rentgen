"""Runs ON THE GPU SERVER: read text-block crops with PaddleOCR-VL under a short-lived vLLM.

    python vlocr.py <crops_dir> <out.json> [--port 8118] [--util 0.5]

Starts `vllm serve`, sends every PNG with the "OCR:" prompt, writes {stem: text},
stops the server. The GPU is chosen by CUDA_VISIBLE_DEVICES from the caller.
Standard library only: runs with the MinerU venv's python.
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "PaddlePaddle/PaddleOCR-VL-1.6"


def post(port, png, max_tokens):
    body = {"model": MODEL, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + base64.b64encode(png).decode()}},
                {"type": "text", "text": "OCR:"}]}]}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("crops", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--port", type=int, default=8118)
    ap.add_argument("--util", default="0.5")  # 12 GB card: 1.8 GB weights + KV cache
    args = ap.parse_args()
    env = dict(os.environ, HF_HUB_OFFLINE="1", VLLM_USE_FLASHINFER_SAMPLER="0",
               VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1")
    log = open(args.out.with_suffix(".log"), "w")
    server = subprocess.Popen(
        [str(Path(sys.executable).parent / "vllm"), "serve", MODEL, "--trust-remote-code",
         "--host", "127.0.0.1", "--port", str(args.port), "--gpu-memory-utilization", args.util,
         "--max-model-len", "4096", "--max-num-batched-tokens", "8192",
         "--no-enable-prefix-caching", "--mm-processor-cache-gb", "0"],
        env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            if server.poll() is not None:
                sys.exit(f"vllm exited {server.returncode}, see {log.name}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{args.port}/v1/models", timeout=5)
                break
            except OSError:
                time.sleep(3)
        else:
            sys.exit("vllm did not start in 6 min")
        crops = sorted(args.crops.glob("*.png"))
        start = time.time()

        def read(p):
            # a text block crop holds at most a few hundred characters
            return p.stem, post(args.port, p.read_bytes(), 1024)

        with ThreadPoolExecutor(8) as ex:
            texts = dict(ex.map(read, crops))
        args.out.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"blocks": len(crops), "seconds": round(time.time() - start, 1)}))
    finally:
        server.terminate()
        try:
            server.wait(60)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    main()
