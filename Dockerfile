# Imagen reproducible de API + worker (TRL 8)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/root/.cargo/bin:$PATH \
    DATABASE_URL=sqlite:////data/evolucionia.db

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl ca-certificates libpq-dev \
    && rm -rf /var/lib/apt/lists/* \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY migrations ./migrations
COPY alembic.ini ./
COPY data ./data

RUN python -m venv /opt/venv \
    && pip install --no-cache-dir --upgrade pip setuptools wheel \
    && pip install --no-cache-dir -e . \
    && maturin develop --release --manifest-path src/evolucionia/_rust/Cargo.toml \
    && useradd --create-home --uid 10001 app \
    && mkdir -p /data \
    && chown -R app:app /app /data

USER app
EXPOSE 8000 8501

CMD ["evolucionia", "serve", "--host", "0.0.0.0", "--port", "8000"]
