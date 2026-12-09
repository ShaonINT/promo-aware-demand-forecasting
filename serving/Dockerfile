# API image for the Hugging Face Space (Docker SDK). Build from the repo root:
#   docker build -f serving/Dockerfile -t promo-forecast-api .
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY serving/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user pyproject.toml README.md LICENSE ./
COPY --chown=user src ./src
COPY --chown=user serving/data ./serving/data
COPY --chown=user docs/model_card.md docs/data_notes.md ./docs/
RUN pip install --no-cache-dir --no-deps .

USER user
ENV PF_SERVING_DATA=/home/user/app/serving/data \
    PF_DOCS_DIR=/home/user/app \
    PYTHONUNBUFFERED=1
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD curl -fs http://127.0.0.1:7860/api/health || exit 1
CMD ["uvicorn", "promo_api.main:app", "--host", "0.0.0.0", "--port", "7860", "--no-proxy-headers"]
