# CPU image. Two profiles share one image:
#   offline demo (default): 14 invented fixture abstracts, BM25 only, no model downloads.
#   real-model: mount prepared artifacts (see docs/deploy.md); nothing is downloaded at start.
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY fixtures ./fixtures
RUN pip install . && useradd --create-home --uid 10001 app && mkdir -p /app/feedback && chown app /app/feedback
USER app
ENV EVIDENCE_CORPUS=/app/fixtures/tiny/corpus.jsonl MAX_CONCURRENCY=2 MAX_QUEUE=8 TIMEOUT_S=5
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health/live', timeout=2)"
CMD ["uvicorn", "--factory", "evidence_search.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
