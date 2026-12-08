# One image for every service in docker-compose.yml (init, api, ui): same code, different command.
#   docker build -t genai-inventory .
#   docker run -p 8000:8000 genai-inventory              # API only, with SQLite inside the container
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# libgomp1: OpenMP runtime that XGBoost needs. curl: used by the container health checks.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first: this layer is reused as long as requirements.txt does not change.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Run as a normal user, not root (a container escape then has fewer rights).
RUN useradd --create-home appuser && mkdir -p /app/data/synthetic /app/models && chown -R appuser /app
USER appuser

# Download Chroma's embedding model (all-MiniLM-L6-v2, ~80 MB) at build time, so a running
# container never needs the internet for policy search. Up to 5 tries: the first real build
# failed with a read timeout halfway through this download, and one slow network moment
# should not fail a 15-minute build. A half-downloaded file is deleted before each retry.
RUN for try in 1 2 3 4 5; do \
        python -c "from chromadb.utils.embedding_functions import DefaultEmbeddingFunction as E; E()(['warm up'])" \
        && exit 0; \
        echo "Model download failed (try $try of 5), retrying in 10 s"; \
        rm -rf /home/appuser/.cache/chroma; sleep 10; \
    done; exit 1

COPY --chown=appuser inventory_ai ./inventory_ai
COPY --chown=appuser api ./api
COPY --chown=appuser app ./app
COPY --chown=appuser scripts ./scripts

EXPOSE 8000 8501

# Default: the API. On first start with an empty database it seeds and trains (about 2 minutes).
CMD ["sh", "-c", "python scripts/bootstrap.py && uvicorn api.main:app --host 0.0.0.0 --port 8000"]
