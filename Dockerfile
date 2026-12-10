# syntax=docker/dockerfile:1
# docs-rentgen service image: MinerU 4.3.0 (GPU) + the docs_rentgen package.
# Build: docker build -t docs-rentgen:dev .
# Driver 535 = CUDA 12.2: the base matches it and has no nvcc; torch and vLLM
# bring their own CUDA 12.9 libraries as wheels (12.x builds run on driver 535,
# CUDA 13 builds do not). MinerU and RapidOCR models are not baked in: they go
# to the /models volume on first run.
# LibreDWG 0.14 (GPL-3, a separate program): built in its own stage; only dwg2dxf and
# libredwg.so.0 go to the final image. The release tarball ships a generated configure.
FROM nvidia/cuda:12.2.2-base-ubuntu22.04@sha256:1a8a738e81d4adbef0c709241f5238cec5bb77186dcb5b2103db293315ed42d1 AS libredwg
ARG LIBREDWG_VERSION=0.14
ARG LIBREDWG_SHA256=62ebb73b984f865960f20ed26619ea5f8789d5e3fd088fa40a2598384da81275
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl xz-utils gcc g++ make libc6-dev pkg-config python3 \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL -o /tmp/libredwg.tar.xz \
      "https://github.com/LibreDWG/libredwg/releases/download/${LIBREDWG_VERSION}/libredwg-${LIBREDWG_VERSION}.tar.xz" \
 && echo "${LIBREDWG_SHA256}  /tmp/libredwg.tar.xz" | sha256sum -c - \
 && tar -xJf /tmp/libredwg.tar.xz -C /tmp \
 && cd "/tmp/libredwg-${LIBREDWG_VERSION}" \
 && ./configure --prefix=/opt/libredwg --disable-bindings --disable-static --disable-docs --disable-werror \
 && make -j"$(nproc)" \
 && make install-strip

FROM nvidia/cuda:12.2.2-base-ubuntu22.04@sha256:1a8a738e81d4adbef0c709241f5238cec5bb77186dcb5b2103db293315ed42d1

COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /usr/local/bin/uv

# gcc + libc6-dev: Triton (under vLLM) compiles a small C launcher at run time.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*

# LibreDWG: dwg2dxf and its shared library, built in the stage above.
COPY --from=libredwg /opt/libredwg/bin/dwg2dxf /usr/local/bin/dwg2dxf
COPY --from=libredwg /opt/libredwg/lib/libredwg.so.0 /usr/local/lib/
RUN ldconfig

# Build-time only. UV_EXCLUDE_NEWER freezes the resolution of unpinned
# dependencies to what was on PyPI on that date.
ARG UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_EXCLUDE_NEWER=2026-12-04T00:00:00Z
RUN uv python install 3.12

# MinerU in its own venv: its OpenCV, onnxruntime and torch pins do not mix
# with those of docs_rentgen, so the service calls it as a separate process.
ARG VLLM_WHEEL=https://github.com/vllm-project/vllm/releases/download/v0.30.0/vllm-0.30.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv --python 3.12 /opt/mineru \
 && uv pip install --python /opt/mineru/bin/python --torch-backend cu129 \
      "mineru[full]==4.3.0" \
      torch==2.13.0 torchvision==0.28.0 torchaudio==2.11.0 torchcodec==0.16.0 \
      transformers==5.25.0 \
      "vllm @ ${VLLM_WHEEL}"

# Fonts for the texts of drawing pictures (ezdxf): with none every text in a font of its own
# (MTEXT with inline codes, say) fails the whole picture. Both have Cyrillic; DejaVuSans and
# LiberationSans are on ezdxf's list of fallback fonts.
RUN apt-get update \
 && apt-get install -y --no-install-recommends fonts-dejavu-core fonts-liberation \
 && rm -rf /var/lib/apt/lists/*

# docs_rentgen in a second venv, with the optional group "service" (the HTTP API).
COPY pyproject.toml README.md LICENSE /src/docs-rentgen/
COPY src /src/docs-rentgen/src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv --python 3.12 /opt/rentgen \
 && uv pip install --python /opt/rentgen/bin/python "/src/docs-rentgen[service]" \
 && rm -rf /src

# Build check: ezdxf finds a fallback font with Cyrillic. Its font cache is written at run time to
# XDG_CACHE_HOME (the models volume); a cache there that lists no font is rebuilt by fonts_ready().
RUN /opt/rentgen/bin/python -c "import sys; from docs_rentgen.drawing_images import fonts_ready; sys.exit(0 if fonts_ready() else 'no font with Cyrillic for ezdxf')" \
 && rm -rf /root/.cache/ezdxf

# Non-root user; /data and /models are created here so that fresh named
# volumes take this owner.
RUN useradd --create-home --uid 1000 rentgen \
 && mkdir -p /data /models \
 && chown rentgen:rentgen /data /models

# Keep the image version after package installs and user creation to preserve their cache.
ARG RENTGEN_VERSION=dev
ENV RENTGEN_VERSION=$RENTGEN_VERSION

# rentgen venv first: "python" is the service; mineru-kit comes from /opt/mineru.
# CUDA_DEVICE_ORDER: CUDA numbers cards as nvidia-smi does (free_gpu picks by that index).
# XDG_CACHE_HOME holds Hugging Face, vLLM and torch caches: the volume keeps
# them between containers. FlashInfer's sampler needs nvcc, absent here.
# Xet downloads from Hugging Face crawl on the test server (about 1 MB/s against
# 11 MB/s over plain HTTPS), so the first run uses plain HTTPS.
ENV PATH=/opt/rentgen/bin:/opt/mineru/bin:$PATH \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    PYTHONUNBUFFERED=1 \
    MINERU_TELEMETRY_DISABLED=1 \
    MINERU_HOME=/models/mineru \
    MINERU_MODEL_SOURCE=huggingface \
    XDG_CACHE_HOME=/models/cache \
    HF_HUB_DISABLE_XET=1 \
    TRITON_CACHE_DIR=/models/cache/triton \
    VLLM_USE_FLASHINFER_SAMPLER=0 \
    RENTGEN_MODELS=/models/rapidocr \
    RENTGEN_DATA=/data

USER rentgen
WORKDIR /data
CMD ["python", "-m", "docs_rentgen.service"]
