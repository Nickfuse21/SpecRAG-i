# SpecRAG API + web UI.
#
#   docker build -t specrag .
#   docker run -p 8000:8000 -v "$PWD/data:/app/data" --env-file .env specrag
#
# Demo mode needs no index, no models and no key:
#   docker build --build-arg WITH_MODELS=0 -t specrag-demo .
#   docker run -p 8000:8000 -e SPECRAG_DEMO=1 specrag-demo
#
# CPU image. For a GPU host, start from an nvidia/cuda runtime image and swap
# the torch index URL for the matching CUDA wheel (see SETUP.md).
FROM python:3.12-slim

ARG WITH_MODELS=1
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SPECRAG_HOST=0.0.0.0 \
    SPECRAG_PORT=8000 \
    SPECRAG_DEVICE=cpu \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app
COPY pyproject.toml README.md ./
RUN pip install uv \
 && if [ "$WITH_MODELS" = "1" ]; then \
      uv pip install --system torch --index-url https://download.pytorch.org/whl/cpu \
      && uv pip install --system -r pyproject.toml --extra models --extra mcp ; \
    else \
      uv pip install --system -r pyproject.toml --extra mcp ; \
    fi

COPY src ./src
COPY web ./web
COPY eval/calibration.json ./eval/calibration.json
COPY data/raw/manifest.tsv ./data/raw/manifest.tsv

RUN useradd --create-home --uid 1000 app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["sh", "-c", "uvicorn src.api.main:app --host $SPECRAG_HOST --port $SPECRAG_PORT"]
