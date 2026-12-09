# Read-only Streamlit app. Build context: this app/ folder (it is also the
# Hugging Face Space root). The image holds the app code and pre-computed
# results only: no raw data, no model code.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Hugging Face Spaces runs containers as user 1000
RUN useradd --create-home --uid 1000 app
WORKDIR /home/app/app

COPY --chown=app:app requirements.txt .
RUN pip install --requirement requirements.txt

COPY --chown=app:app . .
USER app

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/_stcore/health', timeout=4)"

CMD ["streamlit", "run", "streamlit_app.py"]
