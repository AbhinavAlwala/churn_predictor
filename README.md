# Binary Classification — Churn Prediction

This repository contains a machine learning solution for predicting customer churn from mixed numeric and categorical features. The analysis and model tuning are executed in the Jupyter notebook [sml-2-0-66143-final (1).ipynb](file:///c:/Users/abhin/Downloads/churn%20predictor/sml-2-0-66143-final%20(1).ipynb).

## Project Overview

1. **Data Preprocessing**:
   - **Handling Missing Values**: Missing numeric features are imputed with the median, and categorical features with the most frequent value.
   - **Feature Scaling**: Robust scaling (`RobustScaler`) is applied to numerical columns to reduce the influence of outliers.
   - **Categorical Encoding**: Categorical columns are converted into binary indicators using One-Hot Encoding (`OneHotEncoder`).
   - **Data Split**: The training dataset is split into an 80% training set and a 20% validation set with stratified sampling (`stratify=y`, `random_state=42`) to maintain class balance.

2. **Feature Engineering**:
   - `tenure` missing values are filled with `0`.
   - `value_ratio`: `tenure / (MonthlyCharges + 1e-6)`
   - `service_stability`: `TotalCharges / (tenure + 1e-6)`
   - `tenure_squared`: `tenure ** 2`

3. **Hyperparameter Tuning**:
   - Models are optimized using a 3-fold cross-validated grid search (`GridSearchCV`) targeting the **F1-score** to handle class imbalance.

## Models and Results

The validation F1-scores achieved by the tuned models on the 20% holdout set:

| Model | Hyperparameters Tuned | Validation F1-score |
| :--- | :--- | :---: |
| **Logistic Regression** | `C: [0.1, 1]`, `solver: ['liblinear', 'saga']`, `penalty: ['l1', 'l2']` | **0.6331** *(Best)* |
| **Random Forest** | `n_estimators: [200]`, `max_depth: [10, 15]`, `min_samples_split: [5]`, `max_features: ['sqrt']` | **0.6184** |
| **Decision Tree** | `max_depth: [5, 10, 15]`, `min_samples_split: [2, 5]`, `min_samples_leaf: [1, 3]` | **0.6172** |
| **XGBoost** | `learning_rate: [0.05, 0.1]`, `max_depth: [3, 5]`, `subsample: [0.8, 0.9]`, `colsample_bytree: [0.8, 1.0]`, `gamma: [0, 0.1]` | **0.5360** |

The best model (**Logistic Regression**) was selected to make predictions on the test dataset.

## Outputs

- Predictions on `test.csv` are generated using the best model and saved to [submission.csv](file:///c:/Users/abhin/Downloads/churn%20predictor/submission.csv) containing columns: `ID` and `Churn`.

## Requirements & Setup

Dependencies are managed using `requirements.txt`:
- **Data Manipulation**: `pandas`, `numpy`
- **Modeling & Preprocessing**: `scikit-learn`, `xgboost`
- **Visualization (Optional)**: `matplotlib`, `seaborn`

### Installation

To set up a local virtual environment and install the required dependencies:

```powershell
# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
.venv\Scripts\Activate.ps1

# Upgrade pip and install packages
pip install --upgrade pip
pip install -r requirements.txt
```
