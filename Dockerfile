# HotPotato - Microservicio de inspección en dos etapas (YOLO11n + ResNet18)
FROM python:3.13-slim

LABEL maintainer="Grupo 1 - Percepcion Computacional"
LABEL description="Microservicio de deteccion (YOLO11n) y clasificacion (ResNet18) de defectos en tuberculos de papa (HotPotato)"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cpu

COPY servicio/requirements.txt /app/servicio/requirements.txt
RUN pip install --no-cache-dir -r /app/servicio/requirements.txt

COPY servicio/ /app/servicio/
COPY src/ /app/src/
COPY models/defectos_v1.pt /app/models/defectos_v1.pt
COPY models/detector_papa.pt /app/models/detector_papa.pt

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -f "http://localhost:${PORT:-8000}/health" || exit 1

CMD ["sh", "-c", "uvicorn servicio.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
