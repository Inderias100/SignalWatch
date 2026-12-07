<div align="center">

# 🛰️ SignalWatch

### Context-Aware and Explainable Anomaly Detection in Satellite Telemetry

**Learning normal satellite behavior. Detecting unusual patterns. Explaining anomaly alerts.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![ESA](https://img.shields.io/badge/Dataset-ESA%20Telemetry-153B66?style=for-the-badge)
![XAI](https://img.shields.io/badge/Explainable-AI-00897B?style=for-the-badge)

[Overview](#-overview) · [Architecture](#-architecture) · [Results](#-experimental-results) · [Explainability](#-explainability) · [Reproduction](#-reproduction)

</div>

---

## 📌 Overview

Satellites continuously transmit telemetry describing the condition of their onboard systems. Detecting abnormal behavior is challenging because a measurement that is normal in one operational context may be unusual in another. Even individually normal measurements can exhibit abnormal relationships.

**SignalWatch** is a machine learning research project that combines behavioral clustering, temporal feature engineering and localized Principal Component Analysis (PCA) to detect anomalies in real satellite telemetry. Rather than relying on a single global representation of normal behavior, it learns different behavioral contexts and provides channel-level explanations for anomaly alerts.

<div align="center">

| **92.3 million** | **1.47 million** | **14 years** | **95%** |
| :---: | :---: | :---: | :---: |
| Raw measurements | Processed observations | Satellite operations | Test event coverage¹ |

¹ All three proposed variants detected 19 of 20 test anomaly events.

</div>

## 🎯 Project objectives

- Learn different patterns of normal satellite behavior using Mini-Batch K-means.
- Model relationships between telemetry features using cluster-specific PCA.
- Compare distance-based, reconstruction-based and hybrid anomaly scoring.
- Identify contributing telemetry channels to support interpretable alerts.
- Evaluate detection quality, false alarms and detection delay on chronologically held-out data.

## 📡 Dataset

The project uses real, expert-annotated satellite telemetry from the **ESA Anomaly Dataset, Version 2 — Mission 1**.

[![Dataset](https://img.shields.io/badge/Zenodo-Official%20Dataset-1682D4?style=flat-square&logo=zenodo&logoColor=white)](https://doi.org/10.5281/zenodo.15237121)

| Characteristic | Value |
|---|---:|
| Selected channels | `channel_41`–`channel_46` |
| Observation period | 2000–2013 |
| Measurements per channel | 15,381,169 |
| Total raw measurements | 92,287,014 |
| Genuine anomaly events | 51 |
| Rare normal events | 63 |
| Communication gap events | 4 |
| Resampling interval | 5 minutes |
| Resampled observations | 1,472,832 |
| Final processed observations | 1,472,116 |
| Engineered features | 24 |

### Feature engineering

Each of the six channels contributes four features:

| Feature | Purpose |
|---|---|
| Current value | Capture the present telemetry state |
| Rolling mean | Capture recent behavior over six intervals |
| Rolling standard deviation | Capture recent variability |
| Rate of change | Capture changes between consecutive values per minute |

The resulting feature matrix contains **1,472,116 observations × 24 features**. Data is aligned chronologically, cleaned and standardized using statistics fitted on filtered normal training data.

### Chronological evaluation

| Partition | Share | Observations | Anomalous observations | Events |
|---|---:|---:|---:|---:|
| Training | 50% | 736,058 | 4,438 | 22 |
| Validation | 15% | 220,817 | 1,746 | 9 |
| Independent test | 35% | 515,241 | 4,799 | 20 |

Model fitting uses filtered normal training observations. Validation labels guide hyperparameter and threshold selection; test data is reserved for final evaluation. Thus, the framework uses unsupervised model fitting with label-assisted calibration, rather than a fully label-free pipeline.

## 🧠 Architecture

```mermaid
flowchart TD
    A[Satellite telemetry] --> B[Cleaning and five-minute resampling]
    B --> C[Temporal feature engineering: 24 features]
    C --> E[Standardization]
    E --> F[Mini-Batch K-means: behavioral clusters]
    F --> G[Centroid distance]
    F --> H[Cluster-specific PCA]
    H --> I[Reconstruction error]
    G --> J[Cluster-specific score normalization]
    I --> J
    J --> K[Weighted anomaly score]
    K --> L[Cluster-specific threshold]
    L --> M[Normal or anomalous]
    K --> N[Channel contribution analysis]
```

### Behavioral clustering

K-means learns groups of similar normal observations. Each new observation is assigned to its nearest centroid. These clusters represent learned statistical contexts, not independently verified physical operating modes.

<p align="center"><img src="results/figures/01_behavioral_clusters.png" alt="Learned behavioral clusters" width="850"></p>

### Anomaly scoring

For each observation, SignalWatch computes centroid distance and local PCA reconstruction error. Both are normalized by their respective cluster-specific 95th-percentile normal training scores.

The combined score is:

$$S(x)=(1-\alpha)D(x)+\alpha R(x)$$

where $D(x)$ is normalized centroid distance, $R(x)$ is normalized reconstruction error, and $\alpha$ controls their relative contributions.

| Variant | Distance weight | Reconstruction weight | Decision threshold percentile |
|---|---:|---:|---:|
| **SignalWatch-D** — Distance | 100% | 0% | 99.7 |
| **SignalWatch-R** — Reconstruction | 0% | 100% | 99.9 |
| **SignalWatch-H** — Hybrid | 75% | 25% | 99.7 |

All three variants use K-means for contextual assignment. Local PCA is used for reconstruction scoring in R and H. Thresholds are estimated from normal training scores within each cluster and selected using validation F1.

## ⚙️ Hyperparameter optimization

A grid search evaluated **420 configurations** using validation F1-score.

| Hyperparameter | Search space |
|---|---|
| Number of clusters | 3, 5, 7, 10 |
| PCA variance retention | 90%, 95%, 99% |
| PCA score weight | 0, 0.25, 0.50, 0.75, 1 |
| Threshold percentile | 99, 99.5, 99.7, 99.8, 99.9, 99.95, 99.99 |

<p align="center"><img src="results/figures/02_hyperparameter_optimization.png" alt="Hyperparameter optimization heatmap" width="850"></p>

Seven clusters produced the strongest validation F1 across the proposed variants. The selected reconstruction and hybrid configurations retained 90% PCA variance. The distance-only variant achieved the highest validation F1 of **85.91%**.

## 📊 Experimental results

SignalWatch was compared against three classical baselines: Gaussian anomaly detection, Isolation Forest and Global PCA.

### Observation-level performance

All metrics are percentages. Bold values indicate the best result in each column.

| Model | Val. F1 | Test precision | Test recall | Test F1 | Test AP |
|---|---:|---:|---:|---:|---:|
| Gaussian | 77.12 | 58.99 | 95.73 | **73.00** | 91.16 |
| Isolation Forest | 71.83 | 35.18 | 97.52 | 51.71 | 88.08 |
| Global PCA | 70.29 | **62.74** | 81.25 | 70.80 | 81.38 |
| SignalWatch-D | **85.91** | 26.39 | **98.81** | 41.66 | **92.39** |
| SignalWatch-R | 70.48 | 54.50 | 88.85 | 67.56 | 87.24 |
| SignalWatch-H | 82.75 | 39.48 | 96.94 | 56.11 | 90.52 |

<p align="center"><img src="results/figures/03_model_performance.png" alt="Validation and independent testing performance" width="900"></p>

**Key finding:** Gaussian achieved the highest test F1 overall. SignalWatch-R achieved the highest test F1 among the proposed variants and showed a smaller validation-to-test decline than D or H.

### Event-level and operational performance

An event is counted as detected when at least one anomalous observation within that event is correctly identified.

| Model | Events detected | False positive rate | Median delay |
|---|---:|---:|---:|
| Gaussian | 16/20 | 0.63% | 2.50 min |
| Isolation Forest | 17/20 | 1.69% | 2.55 min |
| Global PCA | 18/20 | **0.45%** | 2.58 min |
| SignalWatch-D | **19/20** | 2.59% | 2.60 min |
| SignalWatch-R | **19/20** | 0.70% | 2.60 min |
| SignalWatch-H | **19/20** | 1.40% | 2.60 min |

All proposed variants achieved **95% event coverage**, exceeding the baselines on this test split. SignalWatch-R offered the lowest false positive rate among the proposed variants. Delay is measured from event onset to the end of the first correctly detected five-minute interval, for detected events only; it is not model runtime.

### Confusion matrices

<p align="center"><img src="results/figures/04_confusion_matrices.png" alt="Test confusion matrices for six models" width="900"></p>

The distance-based variant detected 4,742 of 4,799 anomalous observations but produced 13,224 false positives. The reconstruction-based variant reduced false positives to 3,560, approximately 73% fewer, with a separately calibrated threshold.

### Precision–recall analysis

<p align="center"><img src="results/figures/05_precision_recall_curves.png" alt="Independent test precision-recall curves" width="850"></p>

SignalWatch-D achieved the highest average precision (92.39%), despite low precision at its selected operating threshold. This indicates strong anomaly-ranking performance and motivates improved threshold calibration for future data.

### Real anomaly timeline

<p align="center"><img src="results/figures/06_real_anomaly_timeline.png" alt="Real satellite anomaly detection timeline" width="900"></p>

The timeline illustrates how telemetry changes, anomaly scores and detection decisions relate during a real annotated event.

## 🔍 Explainability

SignalWatch decomposes the anomaly score into feature contributions and aggregates them by telemetry channel. This allows an operator to identify which channels contributed most to an alert.

<p align="center"><img src="results/figures/07_channel_explainability.png" alt="Channel-level anomaly score contributions" width="850"></p>

In one explained observation, channels 43, 45 and 41 accounted for approximately **81.71%** of the anomaly score. These contributions explain the model's decision, not a verified physical root cause.

## 🛠️ Technology stack

| Technology | Role |
|---|---|
| Python 3.12 | Implementation |
| NumPy & pandas | Numerical processing and temporal features |
| scikit-learn | Scaling, clustering, PCA and baseline models |
| Matplotlib | Experimental visualizations |
| Joblib | Model and scaler persistence |

## 📂 Repository structure

The current repository contains the following principal files and directories:

```text
SignalWatch/
├── README.md
├── preprocessing.py
├── storage.py
├── visualization.py
├── optimization_log.txt
├── storage_results.txt
├── training_results.txt
├── visualization_log.txt
└── results/
    ├── baseline_results.csv
    ├── baseline_threshold_experiments.csv
    ├── best_configuration.json
    ├── channel_explanations.csv
    ├── dataset_statistics.json
    ├── evaluation_summary.json
    ├── event_results.csv
    ├── final_comparison.csv
    ├── optimization_results.csv
    ├── optimized_validation_predictions.csv
    ├── Saved models and feature scaler (.joblib)
    └── figures/
        ├── 01_behavioral_clusters.png
        ├── 02_hyperparameter_optimization.png
        ├── 03_model_performance.png
        ├── 04_confusion_matrices.png
        ├── 05_precision_recall_curves.png
        ├── 06_real_anomaly_timeline.png
        └── 07_channel_explainability.png
```

Explore the [experimental results](results/) and [visualizations](results/figures/).

## 🚀 Reproduction

Clone the repository:

```bash
git clone https://github.com/Inderias100/SignalWatch.git
cd SignalWatch
python -m venv .venv
```

Activate the environment on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install numpy pandas scikit-learn matplotlib joblib
```

Download Mission 1 from the [official ESA dataset](https://doi.org/10.5281/zenodo.15237121). The raw dataset is not bundled in this repository.

> [!IMPORTANT]
> The current GitHub snapshot contains experimental outputs and selected source modules, but the complete training pipeline is not yet uploaded. Full end-to-end reproduction requires the original source modules (`main.py`, `data_loader.py`, `model.py`, `optimization.py`, `baselines.py`, and `evaluation.py`), the dataset, and the appropriate local data configuration. The commands above prepare an environment; they do not constitute a verified end-to-end run. Exact dependency versions should be recorded for reproducibility.

## 🔭 Limitations and future work

- The experiment covers six channels from one mission; generalization to other missions remains untested.
- Five-minute aggregation may obscure short-lived anomalies.
- Fixed thresholds may become less effective as telemetry behavior changes over time.
- Future work includes adaptive thresholds, broader channel coverage, cross-mission evaluation and further reduction of false alarms.

## 🎓 Academic context

Developed as an undergraduate Machine Learning course project at **Forman Christian College (A Chartered University), Lahore — Fall 2026**.

### Acknowledgments

The European Space Agency anomaly dataset and benchmark provide the real-world telemetry and expert annotations used in this study. See the [dataset record](https://doi.org/10.5281/zenodo.15237121) for dataset attribution and terms.

---

<div align="center">

**SignalWatch** · Context-aware machine learning for interpretable satellite telemetry monitoring

[View repository](https://github.com/Inderias100/SignalWatch) · [Explore results](results/) · [ESA dataset](https://doi.org/10.5281/zenodo.15237121)

</div>
