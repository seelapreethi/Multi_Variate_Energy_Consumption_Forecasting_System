FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Add app root to PYTHONPATH
ENV PYTHONPATH=/app

# System dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source and data
COPY src ./src
COPY data ./data

# Create output directories
RUN mkdir -p results logs

# Run full pipeline
CMD python src/preprocess.py && \
    python src/feature_engineering.py && \
    python src/train.py && \
    python src/evaluate.py
