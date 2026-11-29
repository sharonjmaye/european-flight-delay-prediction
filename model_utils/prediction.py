import numpy as np
import torch

def generate_model_predictions(
    model_type,
    model,
    X_processed,
    threshold,
    data_loader=None
):

    # Logistic Regression probability scores

    if model_type == "Logistic Regression":

        scores = model.predict_proba(
            X_processed
        )[:, 1]

    # Linear SVM decision scores

    elif model_type == "Linear SVM":

        scores = model.decision_function(
            X_processed
        )

    # PyTorch MLP probability scores

    elif model_type == "PyTorch MLP":

        if data_loader is None:
            raise ValueError(
                "PyTorch requires a data loader."
            )

        batch_scores = []

        with torch.no_grad():

            for X_batch, _ in data_loader:

                logits = model(X_batch)

                probabilities = torch.sigmoid(
                    logits
                )

                batch_scores.append(
                    probabilities.cpu().numpy().reshape(-1)
                )

        scores = np.concatenate(batch_scores)

    else:

        raise ValueError(
            f"Unsupported model type: {model_type}"
        )

    # Apply recorded classification threshold

    predictions = (
        scores >= threshold
    ).astype(int)

    return predictions, scores


print("Reusable prediction function defined.")
