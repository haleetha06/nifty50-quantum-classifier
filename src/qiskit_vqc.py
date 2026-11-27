"""Quantum Variational Quantum Classifier (VQC) module using Qiskit 2.x and Qiskit Machine Learning."""

import os
import logging
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score

# Qiskit 2.x imports
from qiskit.circuit.library import zz_feature_map, real_amplitudes
from qiskit.circuit import QuantumCircuit
import qiskit_machine_learning
from qiskit_machine_learning.algorithms import VQC
from qiskit_algorithms.optimizers import COBYLA

logger = logging.getLogger(__name__)


class TrackedCOBYLA(COBYLA):
    """COBYLA optimizer wrapper that logs objective loss history per evaluation."""

    def __init__(self, maxiter: int = 80, tol: float = 1e-4):
        super().__init__(maxiter=maxiter, tol=tol)
        self.loss_history = []

    def minimize(self, fun, x0, jac=None, bounds=None):
        self.loss_history.clear()

        def tracked_fun(x):
            val = float(fun(x))
            self.loss_history.append(val)
            return val

        return super().minimize(tracked_fun, x0, jac=jac, bounds=bounds)


@dataclass
class VQCResults:
    """Container holding VQC training artifacts, metrics, and predictions."""
    vqc: VQC
    weights: np.ndarray
    loss_history: list
    val_f1: float
    val_accuracy: float
    test_preds: np.ndarray
    feature_map: QuantumCircuit
    ansatz: QuantumCircuit
    sampler_mode: str


def get_compatible_sampler() -> Tuple[object, str]:
    """Instantiate the compatible Qiskit Sampler primitive in exact simulation mode."""
    try:
        from qiskit_machine_learning.primitives import QMLSampler
        sampler = QMLSampler(shots=None)
        mode = "QMLSampler(shots=None) - Exact Statevector Mode"
        logger.info("Using %s", mode)
        return sampler, mode
    except Exception as exc:
        logger.warning("QMLSampler initialization failed (%s); trying StatevectorSampler", exc)
        try:
            from qiskit.primitives import StatevectorSampler
            sampler = StatevectorSampler()
            mode = "StatevectorSampler() - Reference Statevector Mode"
            logger.info("Using fallback %s", mode)
            return sampler, mode
        except Exception as exc2:
            raise RuntimeError(f"Could not initialize a supported Qiskit sampler: {exc2}") from exc2


def build_vqc_circuit() -> Tuple[QuantumCircuit, QuantumCircuit, int]:
    """Construct the 4-qubit feature map and ansatz circuits using Qiskit 2.x functional APIs."""
    # 4-feature ZZFeatureMap (reps=1, linear entanglement)
    fm = zz_feature_map(feature_dimension=4, reps=1, entanglement="linear")

    # 4-qubit RealAmplitudes ansatz (reps=1, linear entanglement)
    ansatz = real_amplitudes(num_qubits=4, reps=1, entanglement="linear")

    num_params = ansatz.num_parameters
    if num_params != 8:
        raise ValueError(f"Expected 8 ansatz parameters, but found {num_params}")

    return fm, ansatz, num_params


def train_evaluate_vqc(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    maxiter: int = 80,
    tol: float = 1e-4,
    random_seed: int = 42,
    save_dir: str = "results",
) -> VQCResults:
    """Train and evaluate the 4-qubit Qiskit VQC on the exact primary training dataset.

    Args:
        X_train: Scaled primary training features (N samples, 4 features).
        y_train: Binary training labels.
        X_val: Scaled validation features.
        y_val: Binary validation labels.
        X_test: Scaled test features.
        maxiter: Maximum COBYLA optimization iterations.
        tol: Optimization convergence tolerance.
        random_seed: Seed for deterministic initial parameter point.
        save_dir: Base directory for metrics and models.

    Returns:
        VQCResults: Container with model, weights, loss history, and predictions.
    """
    logger.info("=== INITIALIZING 4-QUBIT QISKIT VQC ===")
    fm, ansatz, num_params = build_vqc_circuit()
    sampler, sampler_mode = get_compatible_sampler()

    # Deterministic parameter initialization
    rng = np.random.default_rng(random_seed)
    initial_point = rng.uniform(-np.pi, np.pi, size=num_params)

    # Optimizer with loss history tracking
    optimizer = TrackedCOBYLA(maxiter=maxiter, tol=tol)

    vqc = VQC(
        feature_map=fm,
        ansatz=ansatz,
        optimizer=optimizer,
        sampler=sampler,
        initial_point=initial_point,
    )

    logger.info(
        "Training VQC on %d samples with COBYLA (maxiter=%d, exact sampler)...",
        len(X_train),
        maxiter,
    )

    # Train the VQC
    vqc.fit(X_train, y_train)
    weights = vqc.weights
    loss_history = list(optimizer.loss_history)

    logger.info("VQC training complete! Objective evaluations logged: %d", len(loss_history))

    # Evaluate on Validation set
    val_preds = vqc.predict(X_val)
    val_f1 = float(f1_score(y_val, val_preds, zero_division=0))
    val_acc = float(accuracy_score(y_val, val_preds))
    logger.info(
        "VQC Validation Results: F1=%.4f (Primary), Accuracy=%.4f (Secondary)",
        val_f1,
        val_acc,
    )

    # Predict on Test set
    test_preds = vqc.predict(X_test)

    # Save model weights and loss history
    models_dir = os.path.join(save_dir, "models")
    metrics_dir = os.path.join(save_dir, "metrics")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)

    weights_path = os.path.join(models_dir, "vqc_weights.npy")
    np.save(weights_path, weights)
    logger.info("Trained VQC weights saved to %s", weights_path)

    loss_df = pd.DataFrame({
        "iteration": range(1, len(loss_history) + 1),
        "loss": loss_history,
    })
    loss_path = os.path.join(metrics_dir, "vqc_training_history.csv")
    loss_df.to_csv(loss_path, index=False)
    logger.info("VQC training history saved to %s", loss_path)

    return VQCResults(
        vqc=vqc,
        weights=weights,
        loss_history=loss_history,
        val_f1=val_f1,
        val_accuracy=val_acc,
        test_preds=test_preds,
        feature_map=fm,
        ansatz=ansatz,
        sampler_mode=sampler_mode,
    )


if __name__ == "__main__":
    from src.data_loader import load_and_combine_data
    from src.feature_engineering import create_features_and_target
    from src.preprocessing import prepare_dataset_splits

    raw_df = load_and_combine_data()
    clean_df = create_features_and_target(raw_df)
    splits = prepare_dataset_splits(clean_df)

    vqc_results = train_evaluate_vqc(
        X_train=splits.X_train_primary,
        y_train=splits.y_train_primary,
        X_val=splits.X_val_primary_scaled,
        y_val=splits.y_val,
        X_test=splits.X_test_primary_scaled,
        maxiter=80,
    )
