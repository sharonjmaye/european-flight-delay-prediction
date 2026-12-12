# Base Python environment
FROM python:3.13-slim

# Set working directory
WORKDIR /app

# Install inference dependencies
COPY inference_service/requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy inference service code
COPY inference_service/ ./inference_service/

# Configure model bundle location
ENV MODEL_BUNDLE_DIR=/app/model_bundle

# Expose inference service port
EXPOSE 8000

# Start FastAPI inference service
CMD ["python", "-m", "uvicorn", "inference_service.app:app", "--host", "0.0.0.0", "--port", "8000"]