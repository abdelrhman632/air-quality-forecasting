FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_PORT=8080 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements-app.txt

# Only the files needed by the demo (data/ and model binaries are not required at runtime).
COPY app.py ./
COPY aqf ./aqf
COPY artifacts/forecasts.json ./artifacts/forecasts.json
COPY artifacts/heatmaps.npz ./artifacts/heatmaps.npz
COPY artifacts/metrics ./artifacts/metrics
COPY artifacts/figures ./artifacts/figures

EXPOSE 8080

CMD ["streamlit", "run", "app.py", "--server.port=8080", "--server.address=0.0.0.0", "--server.headless=true"]
