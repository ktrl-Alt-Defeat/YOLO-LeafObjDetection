# ==============================================================================
# Production Dockerfile — YOLO11x Plant Leaf Detector for Railway / Cloud Run
# ==============================================================================
FROM python:3.10-slim

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    YOLO_AUTOINSTALL=0 \
    ULTRALYTICS_AUTOINSTALL=0 \
    PORT=8000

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

# Expose default port (Railway injects $PORT dynamically)
EXPOSE 8000

# Start server using python app.py (reads $PORT dynamically and binds to 0.0.0.0)
CMD ["python", "app.py"]
