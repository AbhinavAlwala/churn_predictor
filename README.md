# Binary Classification — Churn Prediction

This is my project for a Binary Classification challenge. I work in the notebook `BT2024102 (1).ipynb` to predict customer Churn from mixed numeric and categorical features.

## Project Overview
- I preprocess the data by imputing missing values, encoding categoricals, and scaling numeric columns where appropriate.
- I experiment with several models, comparing them using cross‑validated F1 to handle class imbalance considerations better than accuracy.
- I set fixed random seeds to keep results reproducible and keep the notebook clear and well‑commented.


## Models and Results (What I used)

- **Logistic Regression**
	- Setup: `LogisticRegression(max_iter=1000)`
	- Evaluation: 10-fold cross-validation with F1 scoring
	- Result: mean F1 ≈ **0.5766**

- **Decision Tree**
	- Setup: `DecisionTreeClassifier(random_state=70)` with grid search over `criterion`, `max_depth`, `min_samples_split`, `min_samples_leaf`
	- Evaluation: 10-fold cross-validation with F1 scoring
	- Result: mean F1 ≈ **0.4923**

- **Random Forest (tuned)**
	- Setup: `RandomForestClassifier(class_weight='balanced', random_state=70)` with `RandomizedSearchCV` (100 candidates, 5-fold)
	- Best hyperparameters: `{'n_estimators': 100, 'min_samples_split': 17, 'min_samples_leaf': 14, 'max_features': 'sqrt', 'max_depth': 9, 'bootstrap': True}`
	- Result: cross-validated F1 ≈ **0.6249**

- **Bagging (RF base, tuned)**
	- Approach: Two-stage tuning — first optimize a base `RandomForestClassifier`, then tune `BaggingClassifier` that uses the optimized RF as its estimator
	- Searches: RF tuned with 5-fold CV; Bagging tuned with 3-fold CV
	- Result: cross-validated F1 ≈ **0.6279**

- **XGBoost (tuned)**
	- Setup: `XGBClassifier(objective='binary:logistic', eval_metric='logloss', random_state=42)` with `RandomizedSearchCV` (300 candidates, 5-fold)
	- Best hyperparameters: `{'subsample': 0.8, 'n_estimators': 500, 'min_child_weight': 1, 'max_depth': 5, 'learning_rate': 0.133, 'gamma': 4.0, 'colsample_bytree': 0.7}`
	- Result: 5-fold CV F1 scores ≈ `[0.6150, 0.5652, 0.5839, 0.5837, 0.6056]`; mean F1 ≈ **0.5907**

## Notebook Reference
- All results above come from my notebook `BT2024102 (1).ipynb` using `cross_val_score` and model search outputs where applicable.
- I generate test predictions per model (e.g., `y_pred_rf`, `y_pred_rf_bag`) and write them to `submission.csv` based on `sample_submission.csv`.

## Requirements
- My dependencies are listed in `requirements.txt` for a consistent environment.
- Core libraries I use in the notebook:
	- pandas, numpy — data handling
	- scikit-learn — models (Logistic Regression, Decision Tree, Random Forest, Bagging), CV and tuning
	- matplotlib, seaborn — optional visualization

### Install
Use a virtual environment and install all dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

Optional: I can pin exact versions in `requirements.txt` (e.g., `pandas==2.2.3`, `scikit-learn==1.5.2`) for strict reproducibility.

