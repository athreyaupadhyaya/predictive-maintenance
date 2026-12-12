# AI-Based Predictive Maintenance System

Predicts industrial machine failures from sensor readings using machine learning, with an interactive Streamlit dashboard.

**Live app:** [predictive-maintenance-athreya.streamlit.app](https://predictive-maintenance-athreya.streamlit.app)

![Torque vs tool wear](images/04_torque_vs_wear.png)

## Overview
Unexpected machine breakdowns are costly. This project trains a model on 10,000 machine sensor readings to predict
failures **before** they happen, and presents the predictions in a dashboard that also explains *why* a machine is at risk.

## Dataset
[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
(UCI Machine Learning Repository) – 10,000 readings: air and process temperature, rotational speed, torque, tool wear and
product quality. Only **3.39%** of machines failed, so the data is highly imbalanced.

## Approach
1. **Exploratory analysis** – failure rates, sensor distributions and failure-type patterns
2. **Feature engineering** – two physics-based features:
   - `Power` = torque × angular speed → explains power failures (only below ~3,500 W or above ~9,000 W)
   - `Temp_diff` = process − air temperature → explains overheating failures (small gap + low speed)
3. **Avoiding data leakage** – removed IDs and failure-type columns before training
4. **Modelling** – Random Forest and XGBoost, compared with 5-fold stratified cross-validation (PR-AUC)
5. **Class imbalance** – tuned the decision threshold (0.3) using cross-validation on training data only
6. **Error analysis** – identified which failure types the model misses and why
7. **Dashboard** – Streamlit app combining ML predictions with rule-based checks for each failure mode

## Results (held-out test set: 2,000 machines, 68 failures)
| Model | Recall | Precision | PR-AUC | Failures caught |
|---|---|---|---|---|
| Random Forest (default 0.5) | 75.0% | 94.4% | 0.878 | 51 / 68 |
| **Random Forest (tuned 0.3)** | **83.8%** | **86.4%** | **0.878** | **57 / 68** |

- Threshold tuning cut missed failures by **35%** (17 → 11)
- Engineered `Power` became the **most important feature**; `Temp_diff` was over 2× as useful as either raw temperature
- **98%** of physics-driven failures (power, overstrain, overheating) are detected
- Most remaining misses are tool-wear failures, which occur at a random point in a 200–240 min wear window –
  the dashboard flags these with a rule-based check

![Feature importance](images/07_feature_importance.png)
![Confusion matrix](images/09_confusion_matrix.png)

## Tech stack
Python · Pandas · NumPy · Matplotlib · Scikit-learn · XGBoost · Streamlit · Jupyter

## Run locally

    git clone https://github.com/athreyaupadhyaya/predictive-maintenance.git
    cd predictive-maintenance
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py

## Project structure

    ├── app.py                 # Streamlit dashboard
    ├── 01_explore.ipynb       # Data exploration & visualisation
    ├── 02_train.ipynb         # Feature engineering, training, evaluation
    ├── data/ai4i2020.csv      # Dataset
    ├── models/model.pkl       # Trained model + threshold
    ├── images/                # Charts
    └── requirements.txt