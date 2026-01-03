# Credit Card Fraud Detection System

This project implements a Machine Learning pipeline to detect fraudulent credit card transactions. It addresses the challenge of **imbalanced datasets** (where fraud cases are rare) using SMOTE and utilizes a Random Forest Classifier for prediction.

## Project Overview

* **Problem:** Detect fraudulent transactions in a highly imbalanced dataset.
* **Technique:** Synthetic Minority Over-sampling Technique (SMOTE) for balancing data.
* **Algorithm:** Random Forest Classifier.
* **Metrics:** Precision, Recall, and F1-Score.

## Implementation Details

1.  **Data Generation:** Uses `sklearn.datasets` to simulate transaction data with a 99% vs 1% imbalance.
2.  **Preprocessing:** Features are scaled using `StandardScaler`.
3.  **Handling Imbalance:** Applied SMOTE to the training set to ensure the model learns fraud patterns effectively.
4.  **Evaluation:** The model achieves high recall, ensuring fraudulent transactions are caught.

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt