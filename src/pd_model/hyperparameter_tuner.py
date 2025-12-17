"""Optuna-based hyperparameter tuning module."""

from typing import Dict
import pandas as pd
import matplotlib.pyplot as plt
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
from lightgbm import LGBMClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold


def objective(trial: optuna.Trial, X: pd.DataFrame, y: pd.Series) -> float:
    """
    Optuna objective function for hyperparameter optimization.

    Args:
        trial: Optuna trial object.
        X: Training features.
        y: Training target.

    Returns:
        float: Mean AUC-ROC score from cross-validation.
    """
    # Define hyperparameter search space
    params = {
        'num_leaves': trial.suggest_int('num_leaves', 20, 100),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 1.0),
        'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 1.0),
        'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
        'lambda_l1': trial.suggest_float('lambda_l1', 1e-8, 10.0, log=True),
        'lambda_l2': trial.suggest_float('lambda_l2', 1e-8, 10.0, log=True),
        'random_state': 42,
        'verbose': -1
    }

    # Create model
    model = LGBMClassifier(**params)

    # Perform 5-fold stratified cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(
        model, X, y,
        cv=cv,
        scoring='roc_auc',
        n_jobs=-1
    )

    # Return mean AUC score
    return scores.mean()


def run_optimization(
    X: pd.DataFrame,
    y: pd.Series,
    n_trials: int = 3
) -> optuna.Study:
    """
    Run Optuna hyperparameter optimization.

    Args:
        X: Training features.
        y: Training target.
        n_trials: Number of optimization trials.

    Returns:
        optuna.Study: Completed study object.
    """
    print(f"Starting hyperparameter optimization with {n_trials} trials...")

    # Create study
    study = optuna.create_study(
        direction='maximize',
        sampler=TPESampler(seed=42),
        pruner=MedianPruner()
    )

    # Optimize
    study.optimize(
        lambda trial: objective(trial, X, y),
        n_trials=n_trials,
        show_progress_bar=True
    )

    print(f"Best trial: {study.best_trial.number}")
    print(f"Best AUC: {study.best_value:.4f}")
    print(f"Best parameters: {study.best_params}")

    return study


def get_best_params(study: optuna.Study) -> Dict:
    """
    Extract best hyperparameters from study.

    Args:
        study: Completed Optuna study.

    Returns:
        Dict: Best hyperparameters.
    """
    params = study.best_params.copy()
    params['random_state'] = 42
    params['verbose'] = -1

    return params


def plot_optimization_history(study: optuna.Study, save_path: str) -> None:
    """
    Plot optimization history showing trial progression.

    Args:
        study: Completed Optuna study.
        save_path: Path to save the plot.
    """
    print("Creating optimization history plot...")

    fig = optuna.visualization.matplotlib.plot_optimization_history(study)
    plt.title('Hyperparameter Optimization History')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Optimization history plot saved to {save_path}")


def plot_param_importances(study: optuna.Study, save_path: str) -> None:
    """
    Plot parameter importance.

    Args:
        study: Completed Optuna study.
        save_path: Path to save the plot.
    """
    print("Creating parameter importance plot...")

    try:
        fig = optuna.visualization.matplotlib.plot_param_importances(study)
        plt.title('Hyperparameter Importances')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Parameter importance plot saved to {save_path}")
    except Exception as e:
        print(f"Could not create parameter importance plot: {e}")
        print("This may happen when there are too few trials")
