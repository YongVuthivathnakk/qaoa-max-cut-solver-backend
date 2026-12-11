FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

# Run as a non-root user (uid 1000 is also what Hugging Face Spaces expects)
RUN useradd --create-home --uid 1000 app
WORKDIR /app

# Install dependencies first so code changes don't reinstall numpy/scipy
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=app:app . .
USER app

EXPOSE 8000
# sh -c reads $PORT at start-up (hosts like Render and Cloud Run set it); exec then hands over to uvicorn,
# so it receives the stop signal from `docker stop` and shuts down cleanly instead of being killed
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT}"]
