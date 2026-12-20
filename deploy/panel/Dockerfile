FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /app
COPY requirements.txt requirements-demo.txt ./
RUN python -m pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir -r requirements.txt -r requirements-demo.txt \
    && useradd --create-home --uid 10001 panel \
    && mkdir /state && chown panel:panel /state

COPY --chown=panel:panel outputs/demo-models /models
COPY --chown=panel:panel data/demo_validation /dataset
COPY app ./app
COPY src ./src
COPY scripts ./scripts
USER panel
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '7860') + '/config', timeout=4)"
CMD ["python", "-m", "app.main", "--host", "0.0.0.0", "--runs", "/models", "--root", "/dataset", "--db", "/state/review.sqlite"]
