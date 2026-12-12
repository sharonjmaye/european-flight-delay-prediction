import json
import hashlib
from pathlib import Path
import os

import joblib
import numpy as np
import pandas as pd
import torch
import mlflow
from fastapi import FastAPI

# Configure deployment bundle location
BUNDLE_DIR = Path(
    os.environ.get(
        "MODEL_BUNDLE_DIR",
        "/content/flight_inference/model_bundle"
    )
)

# Load artifact checksums
with open(BUNDLE_DIR / "checksums.json") as f:
    checksums = json.load(f)

# Verify artifact integrity
for relative_path, expected_checksum in checksums.items():

    file_path = BUNDLE_DIR / relative_path

    actual_checksum = hashlib.sha256(
        file_path.read_bytes()
    ).hexdigest()

    if actual_checksum != expected_checksum:
        raise ValueError(f"Checksum mismatch: {relative_path}")

# Load model metadata
with open(BUNDLE_DIR / "metadata.json") as f:
    metadata = json.load(f)

# Load fitted preprocessing pipeline
preprocessor = joblib.load(
    BUNDLE_DIR / "preprocessor.joblib"
)

# Load packaged model
model = mlflow.pytorch.load_model(
    str(BUNDLE_DIR / "model"),
    map_location="cpu"
)

# Retrieve model configuration
input_features = metadata["input_features"]
threshold = metadata["classification_threshold"]

# Initialize FastAPI application
app = FastAPI(
    title="European Flight Delay Prediction API",
    description="Predict whether a flight delay exceeds 15 minutes.",
    version="1.0.0"
)