FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt

# The embedding weights (~1.3 GB) are a build-time asset. Downloading them at request time
# meant every `--reload` restart and every recreated container re-pulled them from the
# Hugging Face hub. Baked here instead, into /opt (NOT /app — compose bind-mounts ./:/app
# and would shadow it). Only the download script is copied first, so editing application
# code does not invalidate this layer. The hub cache is discarded in the same layer: the
# saved model is the copy that gets used, so keeping both would double the image size.
ENV EMBEDDING_MODEL_DIR=/opt/models
ENV HF_HOME=/opt/hf-cache
COPY scripts/download_embedding_model.py scripts/download_embedding_model.py
RUN HF_HOME=/tmp/hf-build-cache python scripts/download_embedding_model.py \
    && rm -rf /tmp/hf-build-cache

COPY . .

EXPOSE 8001

CMD ["python", "rag_api_server.py", "8001", "0.0.0.0"]
