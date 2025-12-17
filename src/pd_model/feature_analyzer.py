"""SHAP-based feature importance and selection module."""

from typing import Dict, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from lightgbm import LGBMClassifier


def train_baseline_model(
    X_train: pd.DataFrame,
    y_train: pd.Series
) -> LGBMClassifier:
    """
    Train baseline LGBMClassifier on all features for SHAP analysis.

    Args:
        X_train: Training features.
        y_train: Training target.

    Returns:
        LGBMClassifier: Trained baseline model.
    """
    print("Training baseline model for feature analysis...")

    model = LGBMClassifier(random_state=42, verbose=-1)
    model.fit(X_train, y_train)

    print("Baseline model trained successfully")
    return model


def calculate_shap_values(
    model: LGBMClassifier,
    X: pd.DataFrame
) -> shap.Explanation:
    """
    Calculate SHAP values for the given model and data.

    Args:
        model: Trained LGBMClassifier.
        X: Feature data.

    Returns:
        shap.Explanation: SHAP explanation object.
    """
    print("Calculating SHAP values...")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)

    print(f"SHAP values calculated for {X.shape[0]} samples")
    return shap_values


def get_feature_importance_from_shap(
    shap_values: shap.Explanation,
    feature_names: List[str]
) -> Dict[str, float]:
    """
    Calculate feature importance from SHAP values.

    Uses mean absolute SHAP value for each feature.

    Args:
        shap_values: SHAP explanation object.
        feature_names: List of feature names.

    Returns:
        Dict[str, float]: Dictionary mapping feature names to importance scores.
    """
    print("Extracting feature importance from SHAP values...")

    # For binary classification, shap_values.values might be 3D (samples, features, classes)
    # We need the SHAP values for the positive class
    if len(shap_values.values.shape) == 3:
        # Take SHAP values for positive class (class 1)
        shap_vals = shap_values.values[:, :, 1]
    else:
        shap_vals = shap_values.values

    # Calculate mean absolute SHAP value for each feature
    importance = np.abs(shap_vals).mean(axis=0)

    # Create dictionary
    importance_dict = dict(zip(feature_names, importance))

    # Sort by importance
    importance_dict = dict(
        sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
    )

    print(f"Feature importance calculated for {len(importance_dict)} features")
    return importance_dict


def select_top_features(
    importance_dict: Dict[str, float],
    top_n: int = 5
) -> List[str]:
    """
    Select top N features based on importance scores.

    Args:
        importance_dict: Dictionary of feature importances.
        top_n: Number of top features to select.

    Returns:
        List[str]: List of top feature names.
    """
    top_features = list(importance_dict.keys())[:top_n]

    print(f"Selected top {top_n} features:")
    for i, feature in enumerate(top_features, 1):
        print(f"  {i}. {feature}: {importance_dict[feature]:.6f}")

    return top_features


def plot_shap_summary(
    shap_values: shap.Explanation,
    X: pd.DataFrame,
    save_path: str,
    max_display: int = 10
) -> None:
    """
    Create SHAP summary plot (beeswarm plot).

    Args:
        shap_values: SHAP explanation object.
        X: Feature data.
        save_path: Path to save the plot.
        max_display: Maximum number of features to display.
    """
    print(f"Creating SHAP summary plot (top {max_display} features)...")

    plt.figure(figsize=(10, 6))

    # For binary classification, use SHAP values for positive class
    if len(shap_values.values.shape) == 3:
        shap.summary_plot(
            shap_values.values[:, :, 1],
            X,
            max_display=max_display,
            show=False
        )
    else:
        shap.summary_plot(
            shap_values.values,
            X,
            max_display=max_display,
            show=False
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"SHAP summary plot saved to {save_path}")


def plot_shap_bar(
    shap_values: shap.Explanation,
    save_path: str,
    max_display: int = 10
) -> None:
    """
    Create SHAP bar plot showing feature importance.

    Args:
        shap_values: SHAP explanation object.
        save_path: Path to save the plot.
        max_display: Maximum number of features to display.
    """
    print(f"Creating SHAP bar plot (top {max_display} features)...")

    plt.figure(figsize=(10, 6))

    # For binary classification, use SHAP values for positive class
    if len(shap_values.values.shape) == 3:
        # Create a new Explanation object with only positive class values
        shap_vals_positive = shap.Explanation(
            values=shap_values.values[:, :, 1],
            base_values=shap_values.base_values[:, 1] if len(shap_values.base_values.shape) > 1 else shap_values.base_values,
            data=shap_values.data,
            feature_names=shap_values.feature_names
        )
        shap.plots.bar(shap_vals_positive, max_display=max_display, show=False)
    else:
        shap.plots.bar(shap_values, max_display=max_display, show=False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"SHAP bar plot saved to {save_path}")
