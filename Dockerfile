FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    BRINE_DB_PATH=/data/chlor_policy.db

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY tests ./tests
COPY docs ./docs

RUN mkdir -p /data

EXPOSE 8000

CMD ["python3", "-m", "brine_cell_align.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
