"""Classical Support Vector Machine (SVM) baseline model module."""

import os
import logging
from dataclasses import dataclass
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import f1_score, accuracy_score
import joblib

logger = logging.getLogger(__name__)


@dataclass
class SVMResults:
    """Container holding SVM model and prediction results."""
    model: SVC
    val_f1: float
    val_accuracy: float
    test_preds: np.ndarray
    model_name: str


def train_evaluate_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    model_name: str = "SVM-Primary (N=300)",
    save_path: str = "results/models/svm_primary_model.joblib",
    random_state: int = 42,
) -> SVMResults:
    """Train fixed RBF Support Vector Classifier without hyperparameter search.

    Configuration:
        SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)

    Args:
        X_train: Scaled training features.
        y_train: Binary training labels.
        X_val: Scaled validation features.
        y_val: Binary validation labels.
        X_test: Scaled test features.
        model_name: Human-readable model identifier.
        save_path: Location to save trained model artifact.
        random_state: Random seed for reproducibility.

    Returns:
        SVMResults: Container with model, validation metrics, and test predictions.
    """
    logger.info("Training %s on %d samples...", model_name, len(X_train))

    # Fixed SVM specification (no hyperparameter search)
    svm = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        random_state=random_state,
    )
    svm.fit(X_train, y_train)

    # Validation evaluation: Validation F1 is primary, accuracy is secondary
    val_preds = svm.predict(X_val)
    val_f1 = float(f1_score(y_val, val_preds, zero_division=0))
    val_acc = float(accuracy_score(y_val, val_preds))

    logger.info(
        "%s Validation Results: F1=%.4f (Primary), Accuracy=%.4f (Secondary)",
        model_name,
        val_f1,
        val_acc,
    )

    # Test predictions
    test_preds = svm.predict(X_test)

    # Save model artifact
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(svm, save_path)
        logger.info("%s saved to %s", model_name, save_path)

    return SVMResults(
        model=svm,
        val_f1=val_f1,
        val_accuracy=val_acc,
        test_preds=test_preds,
        model_name=model_name,
    )


if __name__ == "__main__":
    from src.data_loader import load_and_combine_data
    from src.feature_engineering import create_features_and_target
    from src.preprocessing import prepare_dataset_splits

    raw_df = load_and_combine_data()
    clean_df = create_features_and_target(raw_df)
    splits = prepare_dataset_splits(clean_df)

    # Train Primary SVM (N=300)
    svm_primary = train_evaluate_svm(
        X_train=splits.X_train_primary,
        y_train=splits.y_train_primary,
        X_val=splits.X_val_primary_scaled,
        y_val=splits.y_val,
        X_test=splits.X_test_primary_scaled,
        model_name="SVM-Primary (N=300)",
        save_path="results/models/svm_primary_model.joblib",
    )

    # Train Secondary SVM-Full (N=1962)
    svm_full = train_evaluate_svm(
        X_train=splits.X_train_full,
        y_train=splits.y_train_full,
        X_val=splits.X_val_full_scaled,
        y_val=splits.y_val,
        X_test=splits.X_test_full_scaled,
        model_name="SVM-Full (N=1962)",
        save_path="results/models/svm_full_model.joblib",
    )
