# Two targets from one file (build with --target):
#   lite (default)  offline demo: the 14-document fixture, BM25 only, no ML libraries, no downloads.
#   ml              CPU PyTorch + sentence-transformers so real neural search can run. It contains NO
#                   models or indexes: mount them read-only (see docs/deploy.md). Nothing is downloaded at start.
FROM python:3.12-slim AS lite
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY docs/report.md ./docs/report.md
RUN pip install . \
 && useradd --create-home --uid 10001 app \
 && mkdir -p /app/feedback && chown app /app/feedback
USER app
ENV EVIDENCE_REPORT=/app/docs/report.md EVIDENCE_FEEDBACK_DIR=/app/feedback \
    MAX_CONCURRENCY=2 MAX_QUEUE=8 TIMEOUT_S=5
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health/live', timeout=2)"
CMD ["uvicorn", "--factory", "evidence_search.api:create_app", "--host", "0.0.0.0", "--port", "8000"]

FROM lite AS ml
USER root
COPY requirements/constraints-ml.txt ./requirements/constraints-ml.txt
COPY configs ./configs
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu \
      -c requirements/constraints-ml.txt ".[ml]" \
 && chown -R app /app/configs
USER app
# Real profile: variants come from the config; models, indexes and data are mounted read-only:
#   -v $PWD/models:/app/models:ro -v $PWD/artifacts:/app/artifacts:ro
ENV EVIDENCE_VARIANTS_CONFIG=/app/configs/variants.scifact.json HF_HUB_OFFLINE=1 \
    EVIDENCE_DATA_VERSION=scifact TIMEOUT_S=30
