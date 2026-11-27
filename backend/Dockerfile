FROM python:3.11-slim

# ── 1. System dependencies (OpenCV headless needs libgl1 + libglib2.0-0) ─────
COPY requirements/system-debian.txt ./requirements/system-debian.txt
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get -o Acquire::Retries=3 update \
    && xargs apt-get install -y --no-install-recommends < requirements/system-debian.txt \
    && rm -rf /var/lib/apt/lists/*

# ── 2. Verify Tesseract language packs are present ───────────────────────────
RUN tesseract --list-langs 2>&1 | grep -qx "ara" \
    && tesseract --list-langs 2>&1 | grep -qx "eng"

# ── 3. Python dependencies ────────────────────────────────────────────────────
WORKDIR /app
COPY requirements/base.txt requirements/backend.txt ./requirements/
RUN pip install --no-cache-dir -r requirements/backend.txt

# ── 4. Application code & assets ─────────────────────────────────────────────
COPY backend ./backend
COPY models ./models
COPY config.yaml .env.example ./

# ── 5. Runtime directories (DB, annotated images, crops, frames) ──────────────
RUN mkdir -p data/annotated data/crops data/frames data/videos

# ── 6. Defaults (overridden by docker-compose environment) ───────────────────
ENV MOCK_MODELS=false \
    TESSERACT_CMD="" \
    DATABASE_URL="sqlite:///./data/alpr.db" \
    VEHICLE_MODEL_PATH="models/vehicle_detector.pt" \
    PLATE_MODEL_PATH="models/plate_detector.pt"

EXPOSE 8008
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8008"]
