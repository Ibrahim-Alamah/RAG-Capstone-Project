FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.hf_cache \
    HF_HUB_DISABLE_XET=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    LOW_MEMORY_MODE=1 \
    OMP_NUM_THREADS=2 \
    MALLOC_TRIM_THRESHOLD_=100000 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    PORT=7860

WORKDIR /app

# Install minimal system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first for smaller image & faster Railway builds
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download both Hugging Face models into /app/.hf_cache during image build
# so the first live query on Railway has ZERO network download delay or 502 timeout.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
    SentenceTransformer('intfloat/multilingual-e5-small', device='cpu'); \
    CrossEncoder('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1', device='cpu'); \
    print('[Docker Build] Pre-cached embedding and reranker models successfully.')"

# Enforce offline cache usage at runtime so queries never stall on HF Hub network calls
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY . .

EXPOSE 7860

CMD ["python", "app.py"]
