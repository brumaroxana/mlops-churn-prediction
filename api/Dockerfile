FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/model \
    DATABASE_URL=sqlite:////data/predictions.db

WORKDIR /app

# Dependencies first, so this layer is cached when only code/model change
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
# The model downloaded from the Azure ML model registry (see .github/workflows/mlops.yml)
COPY model ./model

ARG MODEL_VERSION=local
ARG GIT_SHA=local
ENV MODEL_VERSION=${MODEL_VERSION} \
    GIT_SHA=${GIT_SHA}
LABEL org.opencontainers.image.title="churn-api" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.version="model-v${MODEL_VERSION}"

RUN useradd --create-home --uid 1000 appuser && mkdir /data && chown appuser /data
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
