# The demo UI is a separate image: it needs Streamlit, and it must not import the backend.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements-demo.lock ./
RUN pip install --no-cache-dir -r requirements-demo.lock
COPY demo ./demo
# Run as an unprivileged user: the worker executes simulation code.
RUN useradd --system --uid 10001 --no-create-home app && chown -R app /app
USER app
EXPOSE 8501
CMD ["streamlit", "run", "demo/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
