# ==============================================================================
# Production Dockerfile — YOLO11x Plant Leaf Detector for Render / Cloud Run
# ==============================================================================
FROM python:3.10-slim

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    YOLO_AUTOINSTALL=0 \
    ULTRALYTICS_AUTOINSTALL=0 \
    PORT=10000

# Install essential system dependencies for OpenCV and PyTorch
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python requirements
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY app.py .
COPY web/ ./web/
COPY configs/ ./configs/

# Pre-create output directories
RUN mkdir -p /app/weights /app/outputs/captures/raw /app/outputs/captures/annotated /app/outputs/captures/crops /app/outputs/captures/metadata

# Expose port (Render sets $PORT dynamically)
EXPOSE 10000

# Start FastAPI server using dynamic $PORT
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
