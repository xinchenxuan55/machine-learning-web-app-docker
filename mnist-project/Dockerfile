FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt

COPY backend.py app.py ./
COPY src ./src
COPY artifacts ./artifacts

EXPOSE 8000 8501

# Default command runs the API. docker-compose overrides the command for the UI.
CMD ["uvicorn", "backend:app", "--host", "0.0.0.0", "--port", "8000"]
