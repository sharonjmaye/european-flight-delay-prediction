
import copy
import time
import numpy as np
import torch

from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score
from model_utils.evaluation import evaluate_model


# Configurable MLP architecture
class ConfigurableFlightDelayMLP(nn.Module):

    def __init__(self, input_size, hidden_layers, dropout):
        super().__init__()

        layers = []
        previous_size = input_size

        for hidden_size in hidden_layers:

            layers.append(
                nn.Linear(previous_size, hidden_size)
            )

            layers.append(nn.ReLU())

            if dropout > 0:
                layers.append(nn.Dropout(dropout))

            previous_size = hidden_size

        layers.append(nn.Linear(previous_size, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# Configure weighted or unweighted loss
def create_mlp_loss_function(
    class_weight,
    positive_class_weight,
    device
):

    if class_weight == "balanced":

        positive_weight = torch.tensor(
            [positive_class_weight],
            dtype=torch.float32,
            device=device
        )

        return nn.BCEWithLogitsLoss(
            pos_weight=positive_weight
        )

    elif class_weight is None:

        return nn.BCEWithLogitsLoss()

    else:

        raise ValueError("Unsupported class weight")


# Reusable MLP training and evaluation function
def train_mlp_configuration(
    config,
    input_size,
    train_dataset,
    dev_dataset,
    dev_loader,
    y_dev,
    device,
    positive_class_weight=1.0,
    seed=42,
    batch_size=256,
    max_epochs=30,
    patience=5,
    min_delta=0.0001,
    classification_threshold=0.5
):

    # Reset random seeds
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Initialize model
    model = ConfigurableFlightDelayMLP(
        input_size=input_size,
        hidden_layers=config["hidden_layers"],
        dropout=config["dropout"]
    ).to(device)

    # Configure loss function and optimizer
    criterion = create_mlp_loss_function(
        config["class_weight"],
        positive_class_weight,
        device
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["learning_rate"]
    )

    # Create reproducible training data loader
    generator = torch.Generator()
    generator.manual_seed(seed)

    configuration_train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator
    )

    # Initialize training history
    history = {
        "training_loss": [],
        "development_loss": [],
        "development_average_precision": []
    }

    # Initialize early stopping variables
    best_ap = -np.inf
    patience_reference_ap = -np.inf
    best_epoch = 0
    best_model_state = None
    epochs_without_improvement = 0

    # Start training timer
    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    for epoch in range(max_epochs):

        # Training phase
        model.train()
        total_train_loss = 0.0

        for features, targets in configuration_train_loader:

            features = features.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            outputs = model(features)
            loss = criterion(outputs, targets)

            loss.backward()
            optimizer.step()

            total_train_loss += (
                loss.item() * features.size(0)
            )

        train_loss = total_train_loss / len(train_dataset)

        # Development evaluation phase
        model.eval()

        total_dev_loss = 0.0
        development_probabilities = []

        with torch.no_grad():

            for features, targets in dev_loader:

                features = features.to(device)
                targets = targets.to(device)

                outputs = model(features)
                loss = criterion(outputs, targets)

                total_dev_loss += (
                    loss.item() * features.size(0)
                )

                probabilities = torch.sigmoid(outputs)

                development_probabilities.append(
                    probabilities.cpu().numpy().flatten()
                )

        dev_loss = total_dev_loss / len(dev_dataset)

        dev_probabilities = np.concatenate(
            development_probabilities
        )

        dev_ap = average_precision_score(
            y_dev,
            dev_probabilities
        )

        # Record epoch results
        history["training_loss"].append(train_loss)
        history["development_loss"].append(dev_loss)
        history["development_average_precision"].append(dev_ap)

        # Save best model weights
        if dev_ap > best_ap:

            best_ap = dev_ap
            best_epoch = epoch + 1

            best_model_state = copy.deepcopy(
                model.state_dict()
            )

        # Apply early stopping patience
        if dev_ap > patience_reference_ap + min_delta:

            patience_reference_ap = dev_ap
            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

    # Stop training timer
    if device.type == "cuda":
        torch.cuda.synchronize()

    training_time = time.perf_counter() - start_time

    # Restore best model weights
    model.load_state_dict(best_model_state)
    model.eval()

    # Evaluate restored model
    final_probabilities = []

    with torch.no_grad():

        for features, targets in dev_loader:

            outputs = model(features.to(device))

            probabilities = torch.sigmoid(outputs)

            final_probabilities.append(
                probabilities.cpu().numpy().flatten()
            )

    final_probabilities = np.concatenate(
        final_probabilities
    )

    final_predictions = (
        final_probabilities >= classification_threshold
    ).astype(int)

    results = evaluate_model(
        y_actual=y_dev,
        y_predicted=final_predictions,
        y_scores=final_probabilities,
        training_time=training_time
    )

    training_details = {
        "epochs_completed": len(history["training_loss"]),
        "best_epoch": best_epoch,
        "best_development_ap": best_ap,
        "early_stopped": (
            len(history["training_loss"]) < max_epochs
        ),
        "trainable_parameters": sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    }

    return (
        model,
        results,
        history,
        training_details,
        final_predictions,
        final_probabilities
    )
