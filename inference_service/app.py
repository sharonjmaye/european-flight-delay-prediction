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
from pydantic import BaseModel, Field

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

# Define expected flight input schema, None = None allows missing data
class FlightInput(BaseModel):

    adep: str
    ades: str
    route: str

    typecode: str | None = None
    model: str | None = None
    icao_aircraft_class: str | None = None
    icao_operator: str | None = None

    source_year: int
    source_month: str = Field(pattern=r"^\d{4}(0[1-9]|1[0-2])$")
    expected_duration_min: float = Field(gt=0)
    day_of_week: int = Field(ge=0, le=6)

# Health check endpoint
@app.get("/health")
def health():
    return {"status": "healthy"}

# Model information endpoint
@app.get("/model")
def model_info():
    return metadata

# Prediction endpoint
@app.post("/predict")
def predict(flight: FlightInput):

    # Convert request into a DataFrame - model_dump converts it to python dictionary, then its converted to single row Dataframe
    flight_df = pd.DataFrame([flight.model_dump()])

    # Arrange features in expected order
    flight_df = flight_df[input_features]

    # Apply fitted preprocessing pipeline = transform 11 input features into 501 model features
    processed = preprocessor.transform(flight_df)

    # Convert processed features to PyTorch tensor
    tensor = torch.from_numpy(
        processed.toarray().astype(np.float32)
    )

    # Generate prediction score
    with torch.no_grad():
        logits = model(tensor)
        score = torch.sigmoid(logits).item()

    # Apply classification threshold
    prediction = int(score >= threshold)

    # Return prediction response
    return {
        "prediction_score": score,
        "predicted_delay": prediction,
        "classification_threshold": threshold
    }

class BatchFlightInput(BaseModel):
    flights: list[FlightInput] = Field(
        min_length=1,
        max_length=100
    )


@app.post("/predict_batch")
def predict_batch(batch: BatchFlightInput):

    flight_df = pd.DataFrame([
        flight.model_dump()
        for flight in batch.flights
    ])

    flight_df = flight_df[input_features]

    processed = preprocessor.transform(flight_df)

    tensor = torch.from_numpy(
        processed.toarray().astype(np.float32)
    )

    with torch.no_grad():

        logits = model(tensor)

        scores = (
            torch.sigmoid(logits)
            .cpu()
            .numpy()
            .reshape(-1)
        )

    predictions = [
        {
            "prediction_score": float(score),
            "predicted_delay": int(score >= threshold),
            "classification_threshold": threshold
        }
        for score in scores
    ]

    return {
        "batch_size": len(predictions),
        "predictions": predictions
    }