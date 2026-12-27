# European Flight Delay Prediction

## Project Overview

This project develops a machine learning classification system to predict whether a European commercial flight is likely to have an estimated delay of **more than 15 minutes**, using features such as departure and destination airports, aircraft type, operator and date.

The project uses the [European Flight Delays 2023–2025 dataset](https://huggingface.co/datasets/345rf4gt56t4r3e3/flight-delays-europe-2023-2025) from Hugging Face, derived from the Open Performance Data Initiative (OPDI) flight-list data published by Eurocontrol.

A reproducible sample of 100,000 flights is used for model development and evaluation, split into 80,000 training, 10,000 development and 10,000 independent test records.

The project also demonstrates model serving, performance testing and continuous training using an additional 20,000 historical flight records, while retaining the original development and test datasets.

The binary target variable is `delayed_15min`:

- `1`: `delay_min > 15`
- `0`: `delay_min <= 15`

The target represents the dataset's estimated delay, rather than a verified delay against a published flight schedule.

## Project Status

| Milestone | Scope | Status |
|---|---|---|
| 1 | Data storage, versioning and splitting | Complete |
| 2 | Exploratory data analysis, preprocessing and data quality | Complete |
| 3 | Model training, optimization, experiment tracking and evaluation | Complete |
| 4 | Inference service and continuous training | Complete |

## Technology Stack

| Technology | Purpose |
|---|---|
| Python and Google Colab | Development and notebook execution |
| Google Cloud Storage (GCS) | Dataset, preprocessing and model artifact storage |
| GitHub | Source code and version control |
| Pandas, NumPy and PyArrow | Data processing and Parquet files |
| Scikit-learn | Preprocessing, classification and evaluation |
| Apache Beam and pytest | Data quality pipeline and automated testing |
| PyTorch | Neural network training |
| MLflow | Experiment tracking and model persistence |
| Matplotlib | Data visualization |
| FastAPI, Pydantic and Uvicorn | Validated REST inference service |
| Docker | Portable inference service packaging |
| Locust and HTTPX | Load testing, latency measurement and API verification |

## Repository Structure

Key repository components:

```text
notebooks/
    Project notebooks 01–11

pipeline/
    flight_pipeline.py        Apache Beam validation and quarantine
    tests/
        test_pipeline.py      Automated data validation tests

model_utils/
    __init__.py
    evaluation.py             Classification metrics
    prediction.py             Model prediction helpers
    tracking.py               MLflow database backup
    training.py               Reusable MLP training

inference_service/
    __init__.py
    app.py                    FastAPI endpoints and bundle loading
    service_utils.py          Service startup and shutdown helpers
    load_test_utils.py        Performance testing helpers
    locustfile.py             Concurrent load testing
    Dockerfile                Containerised inference service
    requirements.txt          Inference-specific dependencies

requirements.txt              Project dependencies
SamplingAllocation.csv        Stratified sampling allocation
MODEL_CARD.md                 Model configuration, results and limitations
ProjectReport.docx            Final project report
README.md                     Project setup and reproduction instructions
.gitignore                    Git exclusion rules
```

## Environment Setup

### Prerequisites

- Access to Google Colab and this GitHub repository.
- Access to a Google Cloud project with Cloud Storage enabled.
- Appropriate permissions to read the project bucket and write artifacts when executing data processing or training steps.
- A GPU-enabled Colab runtime is recommended for PyTorch training in Notebook 07. CPU is sufficient for Notebook 08 evaluation, Notebooks 09–10 inference experiments and Notebook 11 retraining and lifecycle demonstration.
- Docker is required only for the optional local container deployment demonstration in Notebook 09.

### Repository and Dependencies

Open the required notebook from the `notebooks/` directory in Google Colab. The later notebooks include repository setup and dependency installation cells. Where setup is not already included, execute the following in a Colab code cell:

```python
%cd /content
!git clone https://github.com/sharonjmaye/european-flight-delay-prediction.git
%cd /content/european-flight-delay-prediction
%pip install -r requirements.txt
```

If the repository has already been cloned, navigate to the repository directory and use `!git pull` instead of cloning again.

### Google Cloud Authentication

Authenticate using an authorized Google account:

```python
from google.colab import auth
auth.authenticate_user()
```

Authentication does not automatically grant access to the project bucket. The account must have the appropriate Google Cloud IAM permissions.

## Configuration

The following configuration values are used in the project notebooks. Review the configuration cells before execution.

| Variable | Project value | Purpose |
|---|---|---|
| `PROJECT_ID` | `setu-data-handling` | Google Cloud project |
| `BUCKET_NAME` | `european-flight-delay-prediction` | GCS bucket name |
| `SPLIT_RUN_ID` | `20261020T065554Z-cc2d29384141` | Versioned dataset splits |
| `PREPROCESS_RUN_ID` | `20261101T131729Z-55373d64b483` | Versioned preprocessing artifacts |
| `FINAL_MODEL_SELECTION_RUN_ID` | `e0f41c4927be4712b2a0c6e5f4bf5775` | Selected model experiment |
| `TARGET_COLUMN` | `delayed_15min` | Binary classification target |
| `REGISTERED_MODEL_NAME` | `European Flight Delay MLP` | MLflow model registry name |
| `ADDITIONAL_TRAINING_RECORDS` | `20000` | Extended training sample size |
| `RETRAINING_TRIGGER_RECORDS` | `20000` | Volume-based retraining trigger |
| `LATENCY_SLO_MS` | `100` | API p95 latency objective |

Recorded continuous training run: `20261220T110145Z-d923f9e0e7d0` (generated during execution, not a fixed input).

When using a different Google Cloud project or bucket, update the relevant configuration values. If new split, preprocessing or model-selection runs are generated, update the downstream run identifiers accordingly.

## Notebook Execution Order

Execute the notebooks in the following order when rebuilding the project from the raw dataset.

| Order | Notebook | Purpose |
|---|---|---|
| 01 | [Raw Data Ingestion](notebooks/01_raw_data_ingestion.ipynb) | Download the source dataset and store it in GCS. |
| 02 | [Analysis and Downsampling](notebooks/02_analysis_and_downsampling.ipynb) | Profile the raw dataset, validate the target and create the 100,000-record sample. |
| 03 | [Data Splitting](notebooks/03_data_splitting.ipynb) | Create versioned training, development and test datasets. |
| 04 | [Exploratory Data Analysis](notebooks/04_exploratory_data_analysis.ipynb) | Explore the data and inform preprocessing decisions. |
| 05 | [Preprocessing Pipeline](notebooks/05_preprocessing_pipeline.ipynb) | Fit preprocessing on training data and transform the datasets. Save the fitted preprocessor and versioned artifacts. |
| 06 | [Data Pipeline](notebooks/06_data_pipeline.ipynb) | Validate dataset quality using Apache Beam, quarantine invalid records and demonstrate automated testing. |
| 07 | [Model Training](notebooks/07_model_training.ipynb) | Train baseline and candidate models, optimize hyperparameters and classification thresholds, and select the final model using development data. |
| 08 | [Model Evaluation](notebooks/08_model_evaluation.ipynb) | Restore trained models, reproduce development metrics, benchmark computational performance and evaluate the selected model on the independent test dataset. |
| 09 | [Model Serving and Inference API](notebooks/09_inference_service.ipynb) | Restore the selected model, create an audited deployment bundle, validate API requests, verify prediction parity and demonstrate Docker deployment. |
| 10 | [Inference Performance and Scalability](notebooks/10_inference_performance.ipynb) | Measure latency and throughput, perform concurrent load testing, evaluate worker configurations and batch inference, and estimate capacity requirements. |
| 11 | [Continuous Training](notebooks/11_continuous_training.ipynb) | Validate additional data, assess drift, retrain and evaluate the model, register versions, apply promotion checks and demonstrate promotion and rollback. |

### Code Reusability

During Sprint 4, the MLP training functionality originally implemented in Notebook 07 was extracted into `model_utils/training.py` for reuse within the continuous training pipeline in Notebook 11. Notebook 07 retains its original implementation to preserve the historical training workflow and associated MLflow experiment lineage.

### Reproducing Existing Results

The original data splits, preprocessing artifacts and trained models are retained in GCS. With access to these artifacts, Notebook 08 can restore the selected models and reproduce their evaluation without rerunning the earlier training notebooks.

Review the notebook configuration and use the recorded run identifiers above. Avoid rerunning training and experiment-logging cells unnecessarily, as this can create additional MLflow runs. Use the existing recovery steps where appropriate.

- Notebook 09 restores the selected model and builds the deployment bundle; the saved bundle can also be reused for inference.
- Notebook 10 uses the existing bundle for performance testing without retraining.
- Notebook 11, Sections 4–9, documents data restoration, validation, retraining and evaluation. Sections 10–12 document registration, deployment, promotion, rollback and final verification.
- To inspect the completed continuous training run without repeating it, use the saved manifests, metrics, prediction files and lifecycle logs under the recorded GCS run prefix below.

**Important:** Notebook 11 is a state-changing workflow. Rerunning registration creates additional model versions, and rerunning promotion changes registry aliases. Use the actual version numbers returned by MLflow for new runs. Do not rerun these cells merely to inspect existing evidence. The SQLite tracking database backup assumes a single writer; avoid concurrent updates. Keep the recorded dataset generations and model artifacts available for reproduction.

## Data and Experiment Versioning

The main versioned artifacts are stored under the following GCS paths:

| Location relative to the bucket | Contents |
|---|---|
| `raw/` | Original dataset |
| `processed/splits/runs/` | Versioned dataset splits and provenance |
| `processed/preprocessing/runs/` | Transformed datasets, fitted preprocessor and provenance |
| `processed/mlflow/tracking/mlflow.db` | Persistent MLflow tracking database backup |
| `processed/mlflow/artifacts/` | Trained models and experiment artifacts |
| `processed/deployment/bundles/` | Original inference deployment bundle |
| `processed/performance/runs/` | API performance results, configurations and logs |
| `processed/continuous_training/runs/` | Extended datasets, manifests, retraining, evaluation and lifecycle evidence |

MLflow records model parameters, evaluation metrics, experiment artifacts and the dataset versions used. The tracking database is restored into the notebook environment and backed up to GCS.

The completed continuous training run is stored at:

```text
gs://european-flight-delay-prediction/processed/continuous_training/runs/20261220T110145Z-d923f9e0e7d0/
```

The run includes retraining, evaluation, registry, deployment, lifecycle and verification artifacts. Dataset fingerprints, Git commits, configurations and decisions are recorded in the associated manifests.

## Inference Service

The FastAPI service loads the trained model, fitted preprocessor and metadata from a deployment bundle and verifies its SHA-256 checksums at startup.

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Health check |
| `/model` | GET | Model metadata and lineage |
| `/predict` | POST | Single flight prediction |
| `/predict_batch` | POST | Batch prediction (1–100 records) |

### Run the Existing Champion Locally

From the repository root in an environment compatible with the inference dependencies, authenticate to Google Cloud using an authorized account and download the existing bundle (Google Cloud CLI required):

```bash
gcloud auth login
gcloud storage cp gs://european-flight-delay-prediction/processed/deployment/bundles/e0f41c4927be4712b2a0c6e5f4bf5775/model_bundle.tar.gz .
tar -xzf model_bundle.tar.gz
python -m pip install -r inference_service/requirements.txt
MODEL_BUNDLE_DIR="$PWD/model_bundle" python -m uvicorn inference_service.app:app --host 127.0.0.1 --port 8000
```

The bundle must be extracted before starting the service. In another terminal, verify the service:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/model
```

Use Notebook 09 for validated prediction examples and the tested Docker workflow. Interactive API documentation is available at `http://127.0.0.1:8000/docs` when its browser assets are accessible. Notebook 10 documents batch requests and performance testing. The local service is a demonstration, not a secured public production endpoint.

### Performance Summary

| Measurement | Result |
|---|---:|
| Single-request baseline p95 | 78.59 ms |
| Single-request baseline throughput | 20.59 predictions/s |
| Batch size 20 p95 | 69.66 ms |
| Batch size 20 throughput | 344.35 predictions/s |

Batch size 20 achieved the highest measured batch throughput within the 100 ms p95 objective. Results are specific to the Colab test environment and are not production capacity guarantees.

## Model Performance

Logistic Regression, Linear SVM and a PyTorch Multilayer Perceptron (MLP) were evaluated against a majority-class baseline. The MLP was selected based on development F1 score, with average precision as the secondary selection metric.

| Metric | Development | Independent Test |
|---|---:|---:|
| Accuracy | 0.8762 | 0.8756 |
| Precision | 0.3255 | 0.3125 |
| Recall | 0.4468 | 0.4067 |
| F1 score | 0.3766 | 0.3534 |
| Average precision | 0.2756 | 0.2662 |

The selected model and classification threshold were fixed before independent test evaluation. The model remains experimental and misses a substantial proportion of delayed flights. See the model card and project report for detailed limitations and error analysis.

## Continuous Training and Model Lifecycle

Notebook 11 simulates incoming labelled data using historical records not included in the original splits. The validated training dataset grows from 80,000 to 100,000 records. The development and test datasets remain unchanged, verified by fingerprints. Preprocessing is refitted on the extended training data and the MLP is retrained using the original hyperparameters and threshold.

| Test metric | Original | Retrained |
|---|---:|---:|
| F1 score | 0.3534 | 0.3622 |
| Average precision | 0.2662 | 0.2828 |
| Recall | 0.4067 | 0.4330 |

The retrained model identifies more delayed flights but also generates more false positives. Statistical testing does not establish a significant improvement in F1 or classification correctness. See the model card for confidence intervals and limitations.

Both models are registered in MLflow under `European Flight Delay MLP`:

| Version | Role | Final aliases |
|---|---|---|
| 1 | Original | `champion` |
| 2 | Retrained | `challenger`, `previous` |

The challenger passed all eight promotion checks. A controlled promotion and planned rollback were successfully verified; version 1 was restored as champion and version 2 retained for future evaluation. Both bundles and the lifecycle evidence are persisted. The services were stopped after testing; the aliases describe the final registry state, not a permanently running deployment.

The demonstration uses manual approval and service restarts, not automated production monitoring or zero-downtime traffic routing.

## Project Documentation

- [Project Report](ProjectReport.docx): Detailed methodology,
  technical decisions, experimental results and evaluation.
- [Model Card](MODEL_CARD.md): Model configuration, performance,
  intended use, deployment, continuous training, lifecycle
  decisions, limitations and reproducibility information.
- [Requirements](requirements.txt): Python dependencies.

## Author

**Sharon Maye - Student Number 20122716**

SETU AI & Machine Learning Certificate - Data Handling and Infrastructure Project

Academic Year: 2026

## Citation

This project uses the **Flight Delays Europe 2023–2025** dataset.

```bibtex
@dataset{flight_delays_europe_2023_2025,
  title  = {Flight Delays Europe 2023-2025},
  author = {Open-source community},
  year   = {2026},
  url    = {https://huggingface.co/datasets/345rf4gt56t4r3e3/flight-delays-europe-2023-2025}
}
```
