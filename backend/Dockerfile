# syntax=docker/dockerfile:1
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.19 /uv /uvx /usr/local/bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 airlock \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin airlock \
    && mkdir -p /app /data /models/ner /models/injection \
    && chown root:root /app /models/ner /models/injection \
    && chmod 755 /app /models/ner /models/injection \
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
    ONNX_MODEL_DIR="/models/ner" \
    ENABLE_ONNX_INJECTION="true" \
    INJECTION_MODEL_DIR="/models/injection"

COPY scripts/download_ner_model.py scripts/download_injection_model.py ./scripts/
RUN python scripts/download_ner_model.py --out /models/ner \
    && python scripts/download_injection_model.py --out /models/injection \
    && chown -R root:root /models/ner /models/injection \
    && chmod -R a+rX /models/ner /models/injection

COPY main.py ./main.py
COPY core ./core
COPY modules ./modules
RUN chown -R root:root /app \
    && chmod -R a+rX /app

USER airlock

VOLUME ["/data"]

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
