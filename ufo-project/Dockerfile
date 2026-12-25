FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt

COPY ufo_backend.py ufo_app.py ./
COPY src ./src
COPY artifacts ./artifacts
COPY data/processed ./data/processed

EXPOSE 8001 8502

CMD ["uvicorn", "ufo_backend:app", "--host", "0.0.0.0", "--port", "8001"]
