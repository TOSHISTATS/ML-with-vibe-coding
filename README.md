# PD-20251217: Customer Default Prediction Model

## Overview
Predictive model for calculating customer default probabilities using LightGBM with SHAP-based feature analysis and Optuna hyperparameter optimization.

## Features
- **Model**: LightGBM with Sklearn API (`LGBMClassifier`)
- **Feature Analysis**: SHAP TreeExplainer for interpretable feature importance
- **Hyperparameter Tuning**: Optuna with 3 trials and 5-fold cross-validation
- **Evaluation**: AUC-ROC, Precision-Recall curves, confusion matrix, and comprehensive HTML reports
- **Reproducibility**: Fixed random seeds and uv lock file

## Project Structure
```
PD-20251217/
├── data/raw/              # Input data (UCI_Credit_Card.csv)
├── src/pd_model/          # Core package modules
│   ├── data_loader.py     # Data loading & preprocessing
│   ├── feature_analyzer.py # SHAP-based feature importance
│   ├── model_trainer.py   # LGBMClassifier training
│   ├── hyperparameter_tuner.py # Optuna optimization
│   ├── evaluator.py       # Metrics & visualizations
│   └── utils.py           # Utility functions
├── scripts/               # Execution scripts
│   └── train_pipeline.py  # Main training pipeline
├── models/                # Output: trained models & hyperparameters
└── reports/               # Output: metrics, plots, HTML reports
```

## Installation

### Prerequisites
- Python 3.13+
- uv package manager

### Setup
```bash
# Install dependencies
uv sync

# Verify installation
uv run python -c "import lightgbm, shap; print('Dependencies OK')"
```

## Usage

### Training Pipeline
```bash
# Run complete training pipeline
uv run python scripts/train_pipeline.py
```

### Pipeline Workflow
1. **Data Loading**: Load UCI Credit Card dataset (80/20 train/test split)
2. **Baseline Model**: Train on all 23 features
3. **SHAP Analysis**: Calculate feature importance, visualize top 10 features
4. **Feature Selection**: Select top 5 features for efficiency
5. **Hyperparameter Tuning**: Optuna optimization (3 trials, 5-fold CV)
6. **Final Training**: Train model with best hyperparameters on 5 features
7. **Evaluation**: Calculate metrics (AUC, precision, recall, F1, etc.)
8. **Reporting**: Generate visualizations and HTML report

## Outputs

### Models
- `models/lightgbm_model_{timestamp}.txt` - Saved LightGBM model
- `models/best_hyperparameters_{timestamp}.json` - Optimized hyperparameters
- `models/feature_importance_{timestamp}.json` - Selected features

### Reports
- `reports/evaluation_metrics_{timestamp}.json` - Performance metrics
- `reports/roc_curve_{timestamp}.png` - ROC curve
- `reports/pr_curve_{timestamp}.png` - Precision-Recall curve
- `reports/confusion_matrix_{timestamp}.png` - Confusion matrix heatmap
- `reports/prediction_distribution_{timestamp}.png` - Prediction histogram
- `reports/shap_summary_all_features_{timestamp}.png` - SHAP summary (top 10)
- `reports/shap_bar_all_features_{timestamp}.png` - SHAP bar chart (top 10)
- `reports/shap_summary_final_{timestamp}.png` - Final model SHAP (5 features)
- `reports/optuna_history_{timestamp}.png` - Hyperparameter tuning history
- `reports/evaluation_report_{timestamp}.html` - Comprehensive HTML report

## Data
The model expects UCI_Credit_Card.csv with the following structure:
- **Target**: `default.payment.next.month` (0 or 1)
- **Features**: 23 features including credit limit, payment history, bill amounts, etc.
- **Samples**: ~30,000 customers

## Configuration
Key parameters can be adjusted in `scripts/train_pipeline.py`:
- `test_size`: Test set proportion (default: 0.2)
- `n_trials`: Optuna trials (default: 3)
- `top_n_features`: Features for training (default: 5)
- `max_display`: SHAP features to display (default: 10)
- `random_state`: Random seed (default: 42)

## Technical Details

### LightGBM Hyperparameters
Optuna searches the following space:
- `num_leaves`: 20-100
- `learning_rate`: 0.01-0.3 (log scale)
- `feature_fraction`: 0.5-1.0
- `bagging_fraction`: 0.5-1.0
- `bagging_freq`: 1-7
- `min_child_samples`: 5-100
- `lambda_l1`: 1e-8 to 10.0 (log scale)
- `lambda_l2`: 1e-8 to 10.0 (log scale)

### Evaluation Metrics
- AUC-ROC (primary metric)
- Accuracy
- Precision
- Recall
- F1 Score
- Log Loss
- Average Precision

## Dependencies
- lightgbm>=4.6.0
- optuna>=4.6.0
- scikit-learn>=1.8.0
- pandas>=2.3.3
- numpy>=2.3.5
- matplotlib>=3.10.8
- seaborn>=0.13.2
- shap>=0.46.0

## License
MIT License

## Authors
Generated with Claude Code
