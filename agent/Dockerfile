FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/models/fastembed

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY voxrag ./voxrag

RUN useradd --create-home --uid 1000 voxrag \
    && mkdir -p /models /app/data/index \
    && chown -R voxrag /models /app/data
USER voxrag

# Download model files at build time so the first call does not wait on a download:
# LiveKit plugin files (Silero VAD) and the default embedding and reranking models.
RUN python -m voxrag.agent download-files \
    && python -c "from fastembed import TextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; TextEmbedding('BAAI/bge-small-en-v1.5'); TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2')"

# The same image runs two services (see docker-compose.yml):
#   agent: python -m voxrag.agent start
#   web:   uvicorn voxrag.web:app --host 0.0.0.0 --port 8090
CMD ["python", "-m", "voxrag.agent", "start"]
