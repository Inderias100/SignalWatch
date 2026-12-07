
<div align="center">

# 🛰️ SignalWatch

### Context-Aware and Explainable Anomaly Detection in Satellite Telemetry

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Anomaly%20Detection-2563EB?style=flat-square)
![Explainability](https://img.shields.io/badge/Explainable-AI-0D9488?style=flat-square)

*Detecting unusual satellite behavior and understanding the signals behind it.*

</div>

---

## 📌 Overview

SignalWatch is a machine learning framework designed to detect anomalies in satellite telemetry data. It combines K-means clustering and Local Principal Component Analysis (PCA) to identify unusual behavior while accounting for different patterns of normal satellite operations.

Beyond detecting anomalies, SignalWatch provides channel-level explanations to help identify which telemetry signals contributed most to an anomaly alert.

## ✨ Key Features

- **Context-Aware Detection:** Learns different patterns of normal satellite behavior.
- **Temporal Feature Engineering:** Captures changes and trends in telemetry signals.
- **Hybrid Anomaly Scoring:** Combines centroid distance and PCA reconstruction error.
- **Adaptive Context:** Uses cluster-specific thresholds for anomaly detection.
- **Channel-Level Explainability:** Identifies the signals contributing most to an anomaly score.
- **Event-Level Evaluation:** Measures anomaly event coverage, false alarms and detection delay.

## ⚙️ Methodology

The framework preprocesses satellite telemetry, extracts temporal features and groups normal observations using K-means clustering. Local PCA models learn feature relationships within each cluster. Anomaly scores are then evaluated against cluster-specific thresholds.

Three approaches are explored:

| Approach | Description |
| :--- | :--- |
| **SignalWatch-D** | Centroid-distance-based anomaly detection |
| **SignalWatch-R** | Local PCA reconstruction-error-based detection |
| **SignalWatch-H** | Hybrid of centroid distance and reconstruction error |

These approaches are compared against three established baseline methods: Gaussian Anomaly Detection, Isolation Forest and Global PCA.

## 📂 Dataset

The project uses the [ESA Anomaly Dataset — Mission 1](https://doi.org/10.5281/zenodo.15237121), a real-world satellite telemetry benchmark.

| Dataset Characteristic | Value |
| :--- | ---: |
| Observation Period | 2000–2013 |
| Selected Telemetry Channels | 6 |
| Original Measurements | 92.3 million |
| Processed Observations | 1.47 million |
| Engineered Features | 24 |
| Hyperparameter Configurations Evaluated | 420 |

## 📊 Key Results

| Metric | Result |
| :--- | :--- |
| Event Detection Rate (All SignalWatch Variants) | **95% — 19 of 20 events** |
| Highest Recall (SignalWatch-D) | **98.81%** |
| Highest Average Precision (SignalWatch-D) | **92.39%** |
| Best Proposed Test F1-Score (SignalWatch-R) | **67.56%** |
| False Positive Rate (SignalWatch-R) | **0.70%** |
| Median Detection Delay (SignalWatch-R) | **2.6 minutes** |

SignalWatch achieved better event coverage than all three evaluated baseline methods. Local PCA offered the best balance between anomaly detection and false alarms among the proposed approaches, although the Gaussian baseline achieved the highest overall testing F1-score.

## 🛠️ Technology Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)
![Joblib](https://img.shields.io/badge/Joblib-555555?style=for-the-badge)

## 🚀 Future Directions

- Adaptive thresholds for changing satellite behavior.
- Further reduction of false alarms.
- Evaluation across additional telemetry channels and satellite missions.
- Extension towards real-time satellite monitoring.

## 👨‍💻 Author

**Inderias Samson**

BS Computer Science  
Forman Christian College (A Chartered University)

[![GitHub](https://img.shields.io/badge/GitHub-Inderias100-181717?style=flat-square&logo=github)](https://github.com/Inderias100)

---

<div align="center">

**SignalWatch**

*Context-Aware Detection. Explainable Results. Reliable Monitoring.*

Machine Learning Project | 2026

</div>
