# IMPKR-AGENT backend (FastAPI + GraphCodeBERT, DeBERTa NLI, reader, FAISS).
# Runs on Hugging Face Spaces (Docker SDK, free CPU basic: 2 vCPU, 16 GB) or any Docker host.
# CodeLlama is NOT in this image: it is reached over HTTP at OLLAMA_URL (a Space secret).
FROM python:3.13-slim

# Spaces run the container as user 1000; the app writes its caches to /app/data and /app/artifacts
RUN useradd -m -u 1000 user
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PORT=7860
WORKDIR /app
RUN chown user:user /app

# CPU-only torch (the CUDA wheels are ~2.5 GB larger)
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch
COPY requirements.txt .
RUN pip install -r requirements.txt

USER user
COPY --chown=user scripts/download_models.py scripts/download_models.py
RUN python scripts/download_models.py

COPY --chown=user . .

EXPOSE 7860
# PORT: 7860 on Spaces (app_port in README.md); other hosts may set their own
CMD ["sh", "-c", "uvicorn backend.api.server:app --host 0.0.0.0 --port ${PORT:-7860}"]
