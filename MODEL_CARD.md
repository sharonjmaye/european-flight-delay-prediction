# Model Card – European Flight Delay Prediction

## Model Overview

The selected model is a PyTorch Multilayer Perceptron (MLP) designed to predict whether a European flight will experience an estimated delay exceeding 15 minutes.

The original model (version 1) remains the registered champion following a controlled promotion and rollback of the retrained model (version 2).

## Model Architecture (Champion)

- Input features after preprocessing: 501
- Hidden layers: 64 and 32 neurons
- Activation function: ReLU
- Dropout: 0.2
- Learning rate: 0.0005
- Optimizer: Adam
- Loss function: BCEWithLogitsLoss
- Class weighting: None
- Classification threshold: 0.19277311861515045
- Trainable parameters: 34,241

## Training Data

The original modelling sample contains 100,000 European flight records from 2023–2025, selected from the full historical dataset.
| Dataset | Records |
|---|---:|
| Training | 80,000 |
| Development | 10,000 |
| Independent test | 10,000 |

Preprocessing was fitted on the training dataset. Hyperparameter optimization and threshold selection used the development dataset. The independent test dataset was reserved for final model evaluation.

## Model Performance (Champion)

| Metric | Development | Test |
|---|---:|---:|
| Accuracy | 0.8762 | 0.8756 |
| Precision | 0.3255 | 0.3125 |
| Recall | 0.4468 | 0.4067 |
| F1 | 0.3766 | 0.3534 |
| Average precision | 0.2756 | 0.2662 |

## Computational Performance

The selected model was trained using an NVIDIA Tesla T4 GPU and subsequently evaluated on CPU.

Median CPU inference time was 84.39 milliseconds for 10,000 preprocessed records, equivalent to approximately 118,495 predictions per second under the benchmark conditions.

These measurements exclude preprocessing, model loading and network overhead.

## Deployment and Inference

The FastAPI service uses Uvicorn and loads a deployment bundle containing the trained model, fitted preprocessor, metadata, classification threshold and SHA-256 checksums. Artifact integrity is checked at startup. The service was tested in Google Colab and packaged using Docker.

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Health verification |
| `/model` | GET | Model metadata and lineage |
| `/predict` | POST | Individual prediction |
| `/predict_batch` | POST | Batch predictions |

Notebook 09 verified prediction parity for 100 development records: all scores matched within tolerance (absolute 1e-6, relative 1e-5), and all classifications matched.

## Inference Service Performance

Notebook 10 evaluated individual requests, concurrent load and batch inference against a p95 latency SLO of 100 ms.

| Metric | Individual baseline | Batch size 20 |
|---|---:|---:|
| Mean request latency (ms) | 48.56 | 58.08 |
| p95 request latency (ms) | 78.59 | 69.66 |
| Predictions per second | 20.59 | 344.35 |

Batch size 20 achieved the highest measured throughput among tested batch sizes satisfying the SLO. Increasing Uvicorn workers did not improve throughput in the tested Colab environment. Capacity estimates assume linear scaling across independent instances and require production validation.

## Continuous Training

Notebook 11, Sections 5–8, demonstrates retraining triggered by 20,000 additional validated historical flight records, simulating incoming data.

| Dataset | Original | Retrained |
|---|---:|---:|
| Training | 80,000 | 100,000 |
| Development | 10,000 | 10,000 |
| Test | 10,000 | 10,000 |
| Transformed features | 501 | 591 |
| Trainable parameters | 34,241 | 40,001 |

Development and test datasets remained unchanged, verified using SHA-256 fingerprints. Preprocessing was refitted on extended training data only. The challenger retained the hidden-layer configuration, hyperparameters, seed and classification threshold, and was trained on CPU. Reusable training functionality is provided in `model_utils/training.py`.

## Comparative Evaluation

Notebook 11, Section 9, compares both models using identical development and test datasets and the same classification threshold.

| Metric | Champion dev | Challenger dev | Champion test | Challenger test |
|---|---:|---:|---:|---:|
| Accuracy | 0.8762 | 0.8676 | 0.8756 | 0.8725 |
| Precision | 0.3255 | 0.3069 | 0.3125 | 0.3113 |
| Recall | 0.4468 | 0.4624 | 0.4067 | 0.4330 |
| F1 | 0.3766 | 0.3689 | 0.3534 | 0.3622 |
| Average precision | 0.2756 | 0.2826 | 0.2662 | 0.2828 |

The challenger detected 22 additional delayed test flights but generated 53 additional false positives.

| Statistical comparison (test) | Result |
|---|---|
| F1 difference (95% paired bootstrap CI) | +0.0088 [-0.0071, 0.0230] |
| Average precision difference (95% paired bootstrap CI) | +0.0166 [0.0006, 0.0338] |
| McNemar exact p-value | 0.1122 |

The average precision interval narrowly excludes zero, suggesting improved ranking performance in this experiment. F1 and classification correctness did not show statistically significant improvement at the 5% level. These comparisons are exploratory, without multiple-testing adjustment or repeated training seeds.

## Model Registry and Lifecycle Management

MLflow registered model: `European Flight Delay MLP`.

| Version | Role | Final aliases |
|---|---|---|
| 1 | Original | champion |
| 2 | Retrained | challenger, previous |

All eight promotion checks passed (Notebook 11, Section 11.4): dataset integrity, artifact audit, development F1, development average precision, service health, prediction parity, relative latency and latency SLO. Development F1 and average precision tolerances were 0.02 below champion; challenger p95 latency had to remain within 1.5 times champion and within 100 ms. Human approval was required.

| Deployment check | Champion | Challenger |
|---|---:|---:|
| Prediction score matches | 100/100 | 100/100 |
| Classification matches | 100/100 | 100/100 |
| Mean latency (ms) | 55.50 | 56.89 |
| p95 latency (ms) | 88.20 | 92.36 |

Both models were tested side by side. Following manual approval, version 2 was promoted and the service restarted using its local deployment bundle. A planned rollback restored version 1. Model identity and prediction checks passed after both events.

| Event | From | To | Service cold start (seconds) | Verified |
|---|---:|---:|---:|---|
| Promotion | 1 | 2 | 8.83 | Yes |
| Rollback | 2 | 1 | 8.50 | Yes |

Cold-start measurements exclude the full manual promotion and rollback workflow. The original model remains champion following the rollback demonstration; version 2 remains eligible for promotion. Eligibility does not establish superiority. Both services were stopped after testing.

Implementation: Notebook 11, Sections 10–12.

## Intended Use

The model is an experimental decision-support tool for identifying flights with elevated delay risk. It is not intended to provide guaranteed delay predictions or support critical aviation operational decisions without further validation.

## Limitations

- The model missed 59.33% of delayed flights in the independent test dataset.
- Precision remains relatively low, resulting in frequent false-positive predictions.
- Performance varies across departure airports.
- Recall is lower for delays between 15 and 30 minutes.
- Weather, airport congestion and real-time operational information are not explicitly included.
- The derivation and prediction-time availability of expected flight duration require further verification.
- The target represents estimated delay and may differ from conventional scheduled arrival or departure delay.
- Generalization to future periods has not been independently established.

### Additional Deployment and Continuous Training Limitations

- Additional records were sampled from historical data, not a live feed; genuine temporal drift was not demonstrated.
- Retraining used a single seed and a different compute environment from original training.
- Promotion thresholds were defined retrospectively.
- API benchmarks were conducted in resource-constrained Colab; batch tests do not include queueing delays.
- Promotion and rollback used manual alias changes and service restarts with local bundles; automated artifact retrieval, traffic switching and zero-downtime deployment were not demonstrated.
- Final checks verified artifact availability and local dataset fingerprints, not an independent end-to-end rerun or remote byte-level verification of every artifact.

## Reproducibility

The preprocessing pipeline, trained model, experiment results and supporting artifacts are stored using Google Cloud Storage and MLflow.

- Random seed: 42
- Split run: `20261020T065554Z-cc2d29384141`
- Preprocessing run: `20261101T131729Z-55373d64b483`
- Model selection run: `e0f41c4927be4712b2a0c6e5f4bf5775`
- Original model URI: `models:/m-65886be22edf43d99b5eb7fbac630ccc`

- Retrained model URI: `models:/m-3f51f01207f54132b95efdb975e72115`
- Retraining run: `3299330cd0df44c0b914b2724d25d660`
- Continuous training run: `20261220T110145Z-d923f9e0e7d0`

Continuous training evidence is stored under:

`gs://european-flight-delay-prediction/processed/continuous_training/runs/20261220T110145Z-d923f9e0e7d0/`

Associated manifests record dataset fingerprints, Git commits, training configuration, evaluation metrics and lifecycle decisions. Both deployment bundles and the final MLflow database are retained in GCS.

Notebooks 05, 07 and 08 document preprocessing, model training, optimization and independent evaluation. Notebooks 09, 10 and 11 document inference, performance testing and continuous training respectively. Notebook 11, Section 12, records the final verification checks.

## Future Improvements

Future development should investigate additional predictive features, improved recall, temporal validation, repeated-seed experiments, live drift monitoring, automated deployment and rollback, and performance validation in a production-like environment.