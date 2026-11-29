from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)


def evaluate_model(
    y_actual,
    y_predicted,
    y_scores,
    training_time=None
):
    """Calculate classification performance metrics."""

    results = {
        "accuracy": accuracy_score(
            y_actual, y_predicted
        ),
        "precision": precision_score(
            y_actual, y_predicted, zero_division=0
        ),
        "recall": recall_score(
            y_actual, y_predicted, zero_division=0
        ),
        "f1": f1_score(
            y_actual, y_predicted, zero_division=0
        ),
        "average_precision": average_precision_score(
            y_actual, y_scores
        )
    }

    # Include training time when provided
    if training_time is not None:

        results["training_time_seconds"] = training_time

    return results