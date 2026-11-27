# PROJECT SPECIFICATION
# Regime-Aware NIFTY 50 Market Direction Classification Using a Qiskit Variational Quantum Classifier

## 1. PROJECT OVERVIEW

Build a complete, reproducible machine-learning and quantum-machine-learning research prototype for:

> **Classify the future market direction of the NIFTY 50 index using a Variational Quantum Classifier (VQC).**

The primary task is binary classification:

- `UP = 1`
- `DOWN = 0`

For each trading day \(t\):

- `UP` if `Close[t+1] > Close[t]`
- `DOWN` otherwise

The model must predict the direction of the **next trading day's closing price** using only information available on the current trading day.

This is:

- a binary classification problem
- a quantum machine-learning experiment
- a comparison between a quantum model and a classical baseline

This is **not**:

- stock-price regression
- a buy/sell trading strategy
- a profitability prediction system
- a claim that quantum computing provides guaranteed advantage

The project is an empirical study. Results must be reported objectively.

---

# 2. RESEARCH QUESTIONS

## Primary research question

> Can a small Qiskit-based Variational Quantum Classifier classify next-day NIFTY 50 market direction, and how does its performance compare with a classical SVM baseline?

## Secondary research question

> Does VQC classification performance change across different market-volatility regimes?

## Experimental principle

Do not assume that VQC will outperform SVM.

If SVM performs better, report that result.

If VQC performs better, report that result.

If their performance is similar, report that result.

Do not manufacture or imply quantum advantage from a single metric.

---

# 3. DATASET

## Source

Use only the supplied official NIFTY 50 historical daily index CSV files obtained from NSE/Nifty Indices.

Do NOT replace the supplied data with:

- Yahoo Finance
- Alpha Vantage
- Kaggle
- another market-data API
- synthetic data

The project currently contains yearly files covering approximately:

`2015-01-01` through `2026-09-22`

The exact final date must be detected from the supplied files rather than hard-coded.

## Expected raw columns

- `Index Name`
- `Date`
- `Open`
- `High`
- `Low`
- `Close`

The four OHLC price fields are sufficient for the primary experiment.

No volume feature is required.

---

# 4. DATA INGESTION

Create a robust data-loading module.

It must:

1. Automatically discover all supplied NIFTY 50 CSV files inside `data/raw/`.
2. Read all yearly CSV files.
3. Standardize column names safely.
4. Parse `Date` as a datetime.
5. Convert `Open`, `High`, `Low`, `Close` to numeric.
6. Validate that each file contains the required fields.
7. Concatenate all yearly files.
8. Sort by `Date` ascending.
9. Remove only exact duplicate rows.
10. Check for duplicate dates.
11. Check for missing OHLC values.
12. Check for malformed/non-numeric price values.
13. Print a concise dataset-validation report.
14. Save the combined raw dataset to:

`data/processed/nifty50_combined.csv`

Do not silently discard unexpected data.

If a malformed file or structural inconsistency is found, report it clearly.

---

# 5. DATA VALIDATION

Before feature engineering, print and/or save:

- minimum date
- maximum date
- total rows
- unique trading dates
- duplicate-date count
- missing-value counts
- minimum Close
- maximum Close
- observations per year
- list of source files used

Expected coverage is approximately:

`2015-01-01 → 2026-09-22`

Do not hard-code the final date.

Use the actual maximum date found in the data.

---

# 6. FEATURE ENGINEERING

Use exactly **FOUR primary input features**.

These four features are intentionally small enough for a 4-qubit VQC while representing different types of market information.

## Feature 1 — Daily Return

\[
Return_t = \frac{Close_t - Close_{t-1}}{Close_{t-1}}
\]

Implementation:

`close.pct_change()`

The feature must use only information available by day \(t\).

---

## Feature 2 — 20-Day Rolling Volatility

Calculate the rolling standard deviation of daily returns over a 20-trading-day window.

Recommended implementation:

`daily_return.rolling(window=20).std()`

Use one clearly documented convention and apply it consistently.

This feature represents recent market variability.

---

## Feature 3 — 14-Day RSI

Calculate the standard 14-period Relative Strength Index.

Use one consistent implementation.

The exact RSI convention/library must be documented in the code and README.

This feature represents momentum/overbought-oversold behavior.

---

## Feature 4 — 10-Day Moving-Average Deviation

Calculate:

\[
SMA10_t = mean(Close_{t-9}, ..., Close_t)
\]

Then:

\[
MADeviation_t = \frac{Close_t - SMA10_t}{SMA10_t}
\]

Use normalized deviation rather than raw price difference.

This prevents the feature scale from being dominated by the absolute NIFTY level.

---

# 7. TARGET DEFINITION

Create the target:

```python
target = (Close.shift(-1) > Close).astype(int)
```

Meaning:

- `1 = UP`
- `0 = DOWN`

The final row has no future closing price and therefore must be removed.

The target uses `t+1`.

All input features must use information available at or before `t`.

Never use future information in feature calculation.

---

# 8. LEAKAGE PREVENTION

This is a critical project requirement.

The implementation must avoid:

- future prices in current features
- future returns in current features
- future RSI
- future moving averages
- random train/test shuffling
- fitting scalers on validation or test data
- calculating regime thresholds using validation/test data
- tuning the final model on the test set
- using test data to select model architecture

All rolling indicators must be causal.

The scaler must be fitted ONLY on the training data.

Validation and test data must only be transformed using the fitted training scaler.

The test set must remain untouched until final evaluation.

---

# 9. CHRONOLOGICAL DATA SPLIT

Do NOT randomly shuffle the time series.

Use the following fixed chronological periods:

## TRAIN

`2015-01-01` through `2022-12-31`

## VALIDATION

`2023-01-01` through `2024-12-31`

## TEST

`2025-01-01` through the latest available date in the supplied dataset

Print:

- sample count
- first date
- last date
- UP/DOWN class counts

for every split.

The final test set must be used only for final evaluation.

---

# 10. PREPROCESSING

After feature engineering and removal of rows with unavailable rolling indicators:

1. Separate `X` and `y`.
2. Perform the chronological split.
3. Fit `StandardScaler` ONLY on `X_train`.
4. Transform `X_train`.
5. Transform `X_validation` using the training scaler.
6. Transform `X_test` using the training scaler.

Save the fitted scaler if practical.

Do not fit separate scalers on validation/test.

---

# 11. CLASSICAL BASELINE — SVM

Implement a classical Support Vector Machine using scikit-learn.

Preferred initial model:

```python
SVC(kernel="rbf")
```

Use the validation set for limited hyperparameter selection.

Do not perform a large search.

Suggested small search:

```text
C = [0.1, 1, 10]
gamma = ["scale", 0.01, 0.1]
```

Select a configuration using validation performance.

Then evaluate the selected SVM ONCE on the final test set.

The SVM and VQC must use:

- exactly the same four features
- exactly the same target
- exactly the same chronological split
- exactly the same scaled inputs
- exactly the same final test set

This is required for a fair comparison.

---

# 12. QUANTUM MODEL — QISKIT REQUIRED

Implement a **real Variational Quantum Classifier using Qiskit**.

Qiskit is REQUIRED because it is the quantum-computing framework taught in the course.

Do NOT use PennyLane.

Do NOT substitute another quantum framework.

Do NOT implement a "quantum-inspired" classical model.

Do NOT implement a classical neural network and call it a VQC.

The quantum model must genuinely contain:

```text
classical features
      ↓
quantum feature map
      ↓
trainable variational ansatz
      ↓
entanglement
      ↓
quantum measurement / sampling
      ↓
classification output
      ↓
classical optimization of trainable parameters
```

Use the current stable Qiskit + Qiskit Machine Learning APIs.

Avoid deprecated APIs such as:

- `QuantumInstance`
- legacy Opflow-based QNN classes
- deprecated V1 primitive interfaces

The implementation should use the current Qiskit Machine Learning VQC workflow based on modern primitives.

---

# 13. QISKIT SOFTWARE STACK

Use:

- `qiskit`
- `qiskit-machine-learning`
- `qiskit-aer` if needed for local simulation
- `scikit-learn`
- `numpy`
- `pandas`
- `matplotlib`
- `seaborn` only if needed for confusion-matrix visualization

Pin or record the actual installed versions in `requirements.txt`.

Prefer a current Qiskit 2.x-compatible environment.

The code must first inspect the installed package versions and use APIs compatible with those versions.

Do not blindly copy old Qiskit tutorials.

---

# 14. VQC ARCHITECTURE

Use exactly **4 qubits** because the model has exactly 4 primary input features.

Mapping:

```text
Feature 0 → Qubit 0
Feature 1 → Qubit 1
Feature 2 → Qubit 2
Feature 3 → Qubit 3
```

The high-level architecture is:

```text
4 scaled classical features
            ↓
      Qiskit feature map
            ↓
       4-qubit circuit
            ↓
      trainable ansatz
            ↓
       entanglement
            ↓
      quantum sampling
            ↓
        UP / DOWN
```

---

# 15. QISKIT FEATURE MAP

Use a Qiskit-supported parameterized feature map.

The preferred first implementation is a **4-feature `ZZFeatureMap` / equivalent current Qiskit feature-map construction**, with a shallow configuration such as one repetition.

The feature map must:

- have feature dimension = 4
- accept the four standardized features
- encode the input values into a quantum state
- remain shallow enough for local simulation

If the installed Qiskit version has changed the exact feature-map API, use the current equivalent API rather than an obsolete import.

Document the exact implementation and version.

---

# 16. VARIATIONAL ANSATZ

Use a shallow trainable ansatz.

Preferred first implementation:

```text
RealAmplitudes
```

or its current Qiskit equivalent.

Recommended initial configuration:

- 4 qubits
- `reps=1`
- linear entanglement

The ansatz must contain trainable parameters.

Document:

- number of qubits
- number of layers/repetitions
- rotation gates
- entanglement pattern
- total trainable parameters

Do not make the circuit unnecessarily deep.

---

# 17. VQC CLASSIFIER IMPLEMENTATION

Prefer Qiskit Machine Learning's high-level:

```python
qiskit_machine_learning.algorithms.VQC
```

with:

- feature map
- ansatz
- optimizer
- modern sampler primitive

The current Qiskit Machine Learning VQC is built around a sampler-based quantum neural network for classification.

Use a local simulator for the primary experiment.

A suitable simulator approach is a current Qiskit statevector sampler or compatible local sampler supported by the installed Qiskit version.

If a sampler API differs between installed versions, adapt to the current supported API rather than using deprecated code.

---

# 18. BINARY CLASSIFICATION OUTPUT

The target labels are:

```text
0 = DOWN
1 = UP
```

Use Qiskit Machine Learning's supported binary-classification behavior.

Do not manually invent a probability-to-label mapping if the selected VQC implementation already provides a correct classifier interface.

The code must verify that:

```python
vqc.predict(X)
```

can be converted into the same binary label representation used by the evaluation pipeline.

Document any required one-hot encoding or label conversion.

---

# 19. VQC OPTIMIZATION

Use hybrid quantum-classical optimization.

The quantum circuit evaluates the classifier.

A classical optimizer updates the trainable ansatz parameters.

Use a standard optimizer supported by the current Qiskit Machine Learning API.

Preferred initial choice:

```text
COBYLA
```

or another appropriate Qiskit optimizer if required by compatibility/performance.

Keep the optimization configuration computationally reasonable.

Do NOT perform a huge optimizer comparison.

Record:

- optimizer
- optimizer settings
- loss
- number of iterations
- number of qubits
- feature map
- ansatz
- repetitions
- simulator
- random seed where supported

---

# 20. VQC TRAINING-SIZE AND RUNTIME CONTROL

The complete dataset contains thousands of daily observations, which can be expensive for repeated quantum simulation.

The goal is a valid academic prototype on a normal laptop.

Prioritize:

1. correctness
2. reproducibility
3. reasonable runtime
4. clear quantum methodology

Do NOT silently reduce the dataset just to make the model look better.

The default experiment should use the full training period.

If full VQC optimization is too slow, use a transparent, documented computational strategy such as:

- a controlled training subset selected chronologically from the training period
- mini-batching if supported by the chosen implementation
- a shallow ansatz
- low optimizer iteration count for the first reproducible run
- exact/statevector simulation where appropriate

Any reduction of VQC training samples must be explicitly reported.

The SVM baseline should remain trained on the full training set unless there is a clearly documented reason otherwise.

Do not change the test set.

---

# 21. VQC SMOKE TEST

Before full training, run a tiny smoke test.

Verify:

1. Qiskit imports successfully.
2. Qiskit Machine Learning imports successfully.
3. Feature map builds.
4. Ansatz builds.
5. Feature-map and ansatz dimensions match.
6. The circuit has exactly 4 qubits.
7. The circuit contains trainable parameters.
8. The sampler/simulator executes.
9. VQC can fit a very small subset.
10. VQC can produce predictions.
11. Predictions can be mapped to binary labels.
12. No deprecated API is being used.

Only after the smoke test succeeds should full training begin.

---

# 22. VALIDATION OF VQC CONFIGURATION

Use the validation set to select reasonable VQC training settings if needed.

Do NOT use the final test set to choose:

- circuit depth
- optimizer
- number of iterations
- feature-map type
- ansatz type
- preprocessing settings

Once the VQC configuration is finalized, evaluate on the final test set.

---

# 23. EVALUATION METRICS

For BOTH SVM and VQC calculate on the final test set:

- Accuracy
- Precision
- Recall
- F1-score

Also generate:

- confusion matrix
- classification report

Use the same evaluation code and label definitions for both models.

Save all results.

---

# 24. MODEL COMPARISON

Create:

```text
Model | Accuracy | Precision | Recall | F1
```

Rows:

```text
SVM
VQC
```

Do not create a custom weighted score.

Do not rank the models using a custom score.

Do not claim quantum advantage unless the measured experiment provides evidence, and even then describe it narrowly as an observed result under this dataset and experimental setup.

---

# 25. MARKET REGIME ANALYSIS

Add a secondary analysis based on 20-day rolling volatility.

Define three regimes:

- Low volatility
- Medium volatility
- High volatility

Calculate regime thresholds using TRAINING DATA ONLY.

Use:

```text
Low:
volatility <= training 33rd percentile

Medium:
training 33rd percentile < volatility <= training 67th percentile

High:
volatility > training 67th percentile
```

The thresholds must be fitted using training observations only.

Apply the fixed thresholds to validation and test observations.

Do NOT recalculate percentiles on validation or test data.

This prevents regime-definition leakage.

---

# 26. REGIME-WISE EVALUATION

On the FINAL TEST SET, calculate SVM and VQC performance separately for:

- Low-volatility regime
- Medium-volatility regime
- High-volatility regime

Report:

- sample count
- accuracy
- F1-score

Create:

```text
Regime | Samples | SVM Accuracy | VQC Accuracy | SVM F1 | VQC F1
```

This is the project's main additional research analysis.

Do not interpret a regime result as causal evidence.

---

# 27. OPTIONAL FEATURE ABLATION

If the primary experiment is complete and runtime permits, perform a small VQC feature-ablation experiment.

Compare:

### Experiment A
All four features:

- Return
- Volatility
- RSI
- MA Deviation

### Experiment B
Return + Volatility

### Experiment C
RSI + MA Deviation

Use the VQC only for this optional experiment.

Keep the same chronological split and preprocessing methodology.

Do not allow the ablation study to delay the primary experiment.

---

# 28. REQUIRED VISUALIZATIONS

Generate PPT-friendly figures.

Required:

1. NIFTY 50 closing-price timeline
2. UP vs DOWN class distribution
3. Train/validation/test timeline
4. VQC training/optimization loss history if available
5. SVM vs VQC metric comparison
6. SVM confusion matrix
7. VQC confusion matrix
8. Regime-wise comparison

Save all figures under:

```text
results/figures/
```

Use:

- readable titles
- axis labels
- legends where appropriate
- consistent formatting

Do not use misleading 3D plots.

---

# 29. QUANTUM CIRCUIT VISUALIZATION

Generate and save a clear circuit diagram showing:

- 4 qubits
- feature-map portion
- trainable ansatz
- entangling gates

Save under:

```text
results/figures/vqc_circuit.png
```

This figure is REQUIRED because it will be used in the capstone presentation.

---

# 30. PROJECT STRUCTURE

Create:

```text
project/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── classical_model.py
│   ├── qiskit_vqc.py
│   ├── regime_analysis.py
│   ├── evaluation.py
│   └── main.py
│
├── results/
│   ├── figures/
│   ├── metrics/
│   └── models/
│
├── notebooks/
│
├── requirements.txt
├── README.md
└── PROJECT_SPEC.md
```

Keep modules logically separated.

Do not create unnecessary files.

---

# 31. REPRODUCIBILITY

Set random seeds wherever supported.

Record:

- Python version
- Qiskit version
- Qiskit Machine Learning version
- Qiskit Aer version if used
- scikit-learn version
- random seed
- train/validation/test date ranges
- feature definitions
- scaler
- SVM configuration
- Qiskit feature map
- Qiskit ansatz
- VQC optimizer
- optimizer settings
- number of iterations
- number of qubits
- number of ansatz repetitions
- simulator configuration

Create a complete `requirements.txt`.

Do not pin versions that are incompatible with one another.

---

# 32. RESULTS FILES

Create machine-readable result files.

At minimum:

```text
results/metrics/model_comparison.csv
results/metrics/regime_comparison.csv
results/metrics/classification_reports.txt
```

Also save:

```text
results/metrics/vqc_training_history.csv
```

when training history is available.

Save model artifacts where practical.

---

# 33. README

Create a README explaining:

1. Project objective
2. Research questions
3. Dataset source
4. Dataset structure
5. Feature engineering
6. Target definition
7. Leakage-prevention methodology
8. Train/validation/test split
9. SVM methodology
10. Qiskit VQC methodology
11. Feature map
12. Ansatz
13. Entanglement
14. Optimizer
15. Simulator
16. Regime analysis
17. Evaluation metrics
18. Installation
19. How to run the project
20. Expected outputs
21. Limitations
22. Reproducibility information

---

# 34. LIMITATIONS

The project must explicitly acknowledge:

- Financial markets are noisy and difficult to predict.
- Historical classification accuracy does not imply future profitability.
- The project predicts direction, not price magnitude.
- The experiment does not establish general quantum advantage.
- The primary VQC is executed on a simulator rather than claiming performance on real quantum hardware.
- Four technical features provide only a limited representation of market behavior.
- VQC simulation/training can be computationally expensive.
- Results depend on the selected time period, features, model configuration and evaluation methodology.
- Regime-wise analysis is descriptive, not causal.

---

# 35. WHAT NOT TO DO

Do NOT:

- randomly shuffle the time series
- use future information
- use future volatility thresholds
- fit preprocessing on the complete dataset
- use the test set during model selection
- claim guaranteed market prediction
- claim guaranteed quantum superiority
- use a fake quantum layer
- use a classical neural network and call it a VQC
- replace Qiskit with PennyLane
- replace the supplied NIFTY dataset
- add dozens of technical indicators
- build an LSTM/CNN/Transformer unless explicitly requested
- build a trading strategy
- introduce portfolio optimization
- perform excessive hyperparameter optimization
- make the quantum circuit unnecessarily deep
- use deprecated Qiskit APIs when a current equivalent exists
- silently reduce the training dataset
- silently change the chronological split
- silently change the target definition
- silently change the four primary features

---

# 36. FINAL DELIVERABLE

The final project must allow the main experiment to be reproduced with one clear command, for example:

```bash
python -m src.main
```

The main pipeline should:

1. Load raw CSV files.
2. Combine and validate data.
3. Engineer the four features.
4. Create the next-day target.
5. Perform chronological splitting.
6. Fit the scaler only on training data.
7. Train/select the SVM using training/validation data.
8. Build and smoke-test the 4-qubit Qiskit VQC.
9. Train the VQC.
10. Evaluate both models on the untouched test set.
11. Perform volatility-regime analysis.
12. Generate the required figures.
13. Save metrics.
14. Save the Qiskit circuit diagram.
15. Save training history.
16. Print a concise final results summary.

The implementation must be complete enough for a college quantum-computing capstone demonstration.

Prioritize:

1. correctness
2. leakage prevention
3. reproducibility
4. clear Qiskit implementation
5. reasonable runtime
6. presentation-ready outputs

over unnecessary complexity.

---

# 37. AGENT BEHAVIOR REQUIREMENTS

When implementing this specification, the coding agent must:

1. Read this entire file before coding.
2. Inspect the supplied CSV files before designing the data-loader.
3. Inspect installed Python/Qiskit package versions.
4. Prefer current documented Qiskit APIs.
5. Verify imports before writing large amounts of code.
6. Build and run small smoke tests before the full experiment.
7. Run the full pipeline after implementation.
8. Fix errors rather than hiding them.
9. Report any unavoidable methodological deviation.
10. Never silently change a locked research decision.

If a genuine ambiguity affects the scientific validity of the experiment, stop and ask for clarification.

If the issue is only an implementation detail that can be resolved without changing the research design, make the most conservative technically sound choice and document it.

---

# 38. EXPECTED FINAL AGENT REPORT

After implementation, the agent must report:

1. Final project structure
2. Dataset date range
3. Dataset row count
4. Feature definitions
5. Train/validation/test sample counts
6. SVM configuration
7. Qiskit version
8. Qiskit Machine Learning version
9. VQC feature map
10. VQC ansatz
11. Number of qubits
12. Number of trainable parameters
13. Optimizer
14. Training configuration
15. Simulator
16. Final SVM metrics
17. Final VQC metrics
18. Regime-wise results
19. Generated figure locations
20. Generated metric-file locations
21. Reproduction command
22. Runtime information if available
23. Warnings/errors encountered
24. Any methodological deviations

Do not simply respond with "done".

Provide actual results and evidence that the pipeline ran successfully.
