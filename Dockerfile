# Use a lightweight, official Python runtime as a parent image
FROM python:3.11-slim

# Set environment system variables 
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV WORKDIR=/app

# Setup application folder
WORKDIR ${WORKDIR}

# Install essential system utilities needed for building wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy configuration targets and install modules
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy over the rest of the application codebase
COPY . .

# Create persistent mounts for models and data storage allocations
RUN mkdir -p data models

# Expose port 8001 for external api traffic
EXPOSE 8001

# Run the FastAPI app via standard production configuration worker arrays
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "2"]