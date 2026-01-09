# Use Python 3.11 slim image for smaller size
# Specify platform for multi-arch support
FROM --platform=linux/amd64 python:3.11-slim

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .
COPY requirements-api.txt .
COPY requirements-train.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt
#Install Open Telemetry
RUN pip install opentelemetry-distro opentelemetry-exporter-otlp
RUN opentelemetry-bootstrap --action=install 


# Copy project files
COPY . .

# Create necessary directories
RUN mkdir -p data/raw data/processed data/models logs

# Expose port for FastAPI
EXPOSE 80

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:80/api/v1/health').read()"

# Default command (production uses port 80)
CMD ["opentelemetry-instrument", "uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "80"]
