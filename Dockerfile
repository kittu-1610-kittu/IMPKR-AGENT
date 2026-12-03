# IMPKR-AGENT backend (FastAPI + GraphCodeBERT, DeBERTa NLI, reader, FAISS) for Render.
# CodeLlama is NOT in this image: it is reached over HTTP at OLLAMA_URL (see render.yaml).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
WORKDIR /app

# CPU-only torch (the CUDA wheels are ~2.5 GB larger)
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY scripts/download_models.py scripts/download_models.py
RUN python scripts/download_models.py

COPY . .

EXPOSE 10000
# Render sets PORT; 0.0.0.0 so the service is reachable from outside the container
CMD ["sh", "-c", "uvicorn backend.api.server:app --host 0.0.0.0 --port ${PORT:-10000}"]
