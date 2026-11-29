# Model Card – European Flight Delay Prediction

## Model Overview

The selected model is a PyTorch Multilayer Perceptron (MLP) designed to predict whether a European flight will experience an estimated delay exceeding 15 minutes.

## Model Architecture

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

The dataset contains 100,000 European flight records from 2023–2025.

| Dataset | Records |
|---|---:|
| Training | 80,000 |
| Development | 10,000 |
| Independent test | 10,000 |

Preprocessing was fitted on the training dataset. Hyperparameter optimization and threshold selection used the development dataset. The independent test dataset was reserved for final model evaluation.

## Model Performance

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

## Reproducibility

The preprocessing pipeline, trained model, experiment results and supporting artifacts are stored using Google Cloud Storage and MLflow.

- Random seed: 42
- Split run: `20261020T065554Z-cc2d29384141`
- Preprocessing run: `20261101T131729Z-55373d64b483`
- Model selection run: `e0f41c4927be4712b2a0c6e5f4bf5775`
- Model URI: `models:/m-65886be22edf43d99b5eb7fbac630ccc`

Notebooks 05, 07 and 08 document preprocessing, model training, optimization and independent evaluation.

## Future Improvements

Future development should investigate additional predictive features, improved recall, temporal validation and deployment through an inference service.