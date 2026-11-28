FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements-backend.lock ./
RUN pip install --no-cache-dir -r requirements-backend.lock
# Retrieval runs on CPU in the container: CPU-only torch first, then the pinned closure.
COPY requirements-rag.lock ./
RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu     && pip install --no-cache-dir -r requirements-rag.lock
COPY pyproject.toml matlab_builtins.py CP_ofdm_mainV6.py DFT_ofdm_mainV2.py ./
COPY rf_copilot ./rf_copilot
COPY PAmodel ./PAmodel
COPY Checks ./Checks
COPY plots ./plots
COPY alembic.ini ./
COPY migrations ./migrations
# The corpus and the demo script are read at runtime; evaluation runs stay out of the image.
COPY data/knowledge ./data/knowledge
COPY data/demo ./data/demo
COPY data/models ./data/models
RUN pip install --no-cache-dir --no-deps --no-build-isolation .
# Model weights are mounted read-only by compose; the directory must exist for that mount.
RUN mkdir -p /app/models
# Run as an unprivileged user: the worker executes simulation code.
RUN useradd --system --uid 10001 --no-create-home app && chown -R app /app
USER app
EXPOSE 8000
CMD ["python", "-m", "rf_copilot.jobs.worker"]
