# syntax=docker/dockerfile:1
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.19 /uv /uvx /usr/local/bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 airlock \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin airlock \
    && mkdir -p /app /data /models/ner \
    && chown root:root /app /models/ner \
    && chmod 755 /app /models/ner \
    && chown airlock:airlock /data \
    && chmod 1777 /data

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project \
    && chmod -R a+rX /app/.venv

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED="1" \
    PYTHONDONTWRITEBYTECODE="1" \
    SQLITE_PATH="/data/airlock.db" \
    ENABLE_ONNX_NER="true" \
    ONNX_MODEL_DIR="/models/ner"

COPY scripts/download_ner_model.py ./scripts/download_ner_model.py
RUN python scripts/download_ner_model.py --out /models/ner \
    && chown -R root:root /models/ner \
    && chmod -R a+rX /models/ner

COPY main.py ./main.py
COPY core ./core
COPY modules ./modules
RUN chown -R root:root /app \
    && chmod -R a+rX /app

USER airlock

VOLUME ["/data"]

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
