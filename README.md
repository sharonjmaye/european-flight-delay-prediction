# European Flight Delay Prediction

## Project Overview

This project develops a machine learning classification system to predict whether a European commercial flight is likely to have an estimated delay of **more than 15 minutes**, using features such as departure and destination airports, aircraft type, operator and date.

The project uses the [European Flight Delays 2023–2025 dataset](https://huggingface.co/datasets/345rf4gt56t4r3e3/flight-delays-europe-2023-2025) from Hugging Face, derived from the Open Performance Data Initiative (OPDI) flight-list data published by Eurocontrol.

A reproducible sample of 100,000 flights is used for model development and evaluation, split into 80,000 training, 10,000 development and 10,000 independent test records.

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
| 4 | Inference service and continuous training | Pending |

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

## Environment Setup

### Prerequisites

- Access to Google Colab and this GitHub repository.
- Access to a Google Cloud project with Cloud Storage enabled.
- Appropriate permissions to read the project bucket and write artifacts when executing data processing or training steps.
- A GPU-enabled Colab runtime is recommended for PyTorch training in Notebook 07. CPU is sufficient for the independent evaluation in Notebook 08.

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

### Reproducing Existing Results

The original data splits, preprocessing artifacts and trained models are retained in GCS. With access to these artifacts, Notebook 08 can restore the selected models and reproduce their evaluation without rerunning the earlier training notebooks.

Review the notebook configuration and use the recorded run identifiers above. Avoid rerunning training and experiment-logging cells unnecessarily, as this can create additional MLflow runs. Use the existing recovery steps where appropriate.

## Data and Experiment Versioning

The main versioned artifacts are stored under the following GCS paths:

| Location relative to the bucket | Contents |
|---|---|
| `raw/` | Original dataset |
| `processed/splits/runs/` | Versioned dataset splits and provenance |
| `processed/preprocessing/runs/` | Transformed datasets, fitted preprocessor and provenance |
| `processed/mlflow/tracking/mlflow.db` | Persistent MLflow tracking database backup |
| `processed/mlflow/artifacts/` | Trained models and experiment artifacts |

MLflow records model parameters, evaluation metrics, experiment artifacts and the dataset versions used. The tracking database is restored into the notebook environment and backed up to GCS.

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

## Project Documentation

- [Project Report](ProjectReport.docx): Detailed methodology, technical decisions, experimental results and evaluation.
- [Model Card](MODEL_CARD.md): Selected model configuration, performance, intended use, limitations and reproducibility information.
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
