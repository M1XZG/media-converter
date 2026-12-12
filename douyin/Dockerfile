FROM python:3.13-slim-bookworm

WORKDIR /srv
COPY requirements.txt .
RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 \
    && pip install --no-cache-dir -r requirements.txt \
    && PLAYWRIGHT_BROWSERS_PATH=/opt/browsers playwright install --with-deps --only-shell chromium \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home browser

ENV PLAYWRIGHT_BROWSERS_PATH=/opt/browsers HOME=/tmp PYTHONDONTWRITEBYTECODE=1
COPY server.py .
USER browser
CMD ["gunicorn", "--bind=0.0.0.0:8080", "--workers=1", "--timeout=120", "server:app"]
