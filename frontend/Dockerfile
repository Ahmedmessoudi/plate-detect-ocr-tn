FROM python:3.11-slim

# ── 1. Python dependencies ────────────────────────────────────────────────────
WORKDIR /app
COPY requirements/base.txt requirements/frontend.txt ./requirements/
RUN pip install --no-cache-dir -r requirements/frontend.txt

# ── 2. Application code ───────────────────────────────────────────────────────
# Copy frontend package (gradio_app.py, api_client.py, assets/)
COPY frontend ./frontend
# .env.example is used as fallback by python-dotenv if .env is not mounted
COPY .env.example .env.example

# ── 3. Working directory for the Gradio app ───────────────────────────────────
WORKDIR /app/frontend

EXPOSE 7860

# ── 4. Defaults (overridden by docker-compose environment) ───────────────────
ENV GRADIO_SERVER_NAME="0.0.0.0" \
    GRADIO_SERVER_PORT="7860" \
    ALPR_API_URL="http://backend:8008"

CMD ["python", "gradio_app.py"]
