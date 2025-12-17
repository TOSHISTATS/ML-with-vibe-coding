"""LightGBM model training and persistence module using Sklearn API."""

from typing import Dict
from pathlib import Path
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.model_selection import train_test_split


def train_model(
    params: Dict,
    X_train: pd.DataFrame,
    y_train: pd.Series
) -> LGBMClassifier:
    """
    Train LGBMClassifier with given hyperparameters.

    Args:
        params: Hyperparameters for LGBMClassifier.
        X_train: Training features.
        y_train: Training target.

    Returns:
        LGBMClassifier: Trained model.
    """
    print("Training LightGBM model with sklearn API...")
    print(f"Parameters: {params}")

    # Create validation split for early stopping
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train,
        test_size=0.1,
        random_state=42,
        stratify=y_train
    )

    # Initialize model
    model = LGBMClassifier(**params)

    # Train with early stopping
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[early_stopping(stopping_rounds=50, verbose=False)]
    )

    print(f"Model trained with {model.n_estimators} estimators")
    print(f"Best iteration: {model.best_iteration_}")

    return model


def save_model(model: LGBMClassifier, filepath: str) -> None:
    """
    Save LGBMClassifier model in text format.

    Args:
        model: Trained LGBMClassifier.
        filepath: Path to save the model (.txt format).
    """
    file_path = Path(filepath)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    # Save using the underlying booster's save_model method
    model.booster_.save_model(str(file_path))

    print(f"Model saved to {filepath}")


def load_model(filepath: str) -> LGBMClassifier:
    """
    Load LGBMClassifier model from file.

    Args:
        filepath: Path to the saved model file.

    Returns:
        LGBMClassifier: Loaded model.
    """
    print(f"Loading model from {filepath}...")

    # Create a new LGBMClassifier instance
    model = LGBMClassifier()

    # Load the booster
    model._Booster = model.__class__._Booster
    import lightgbm as lgb
    booster = lgb.Booster(model_file=filepath)

    # Set the booster
    model._n_features = booster.num_feature()
    model._n_features_in = booster.num_feature()
    model._n_classes = 2
    model.fitted_ = True

    # Attach the booster
    model._Booster = booster

    print("Model loaded successfully")
    return model
