# tothaianh-event-talks-app

A Python project for ROAS budget optimization and event talks processing.

## Contents
- `roas_budget_optimizer.py`: Main budget and ROAS optimization pipeline with LightGBM, CatBoost, and XGBoost.
- `supernovajsc1.py`: Data ingestion script.
- `.gitignore`: Configured rules to ignore virtual environments, cache files, and system metadata.

## Setup & Installation

1. Create and activate a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
```

2. Install dependencies:
```bash
pip install pandas numpy scikit-learn lightgbm catboost xgboost
```

3. Run the optimizer:
```bash
python roas_budget_optimizer.py
```
