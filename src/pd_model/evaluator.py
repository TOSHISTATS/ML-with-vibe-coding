"""Model evaluation and reporting module."""

from typing import Dict, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score,
    f1_score, log_loss, average_precision_score,
    roc_curve, precision_recall_curve, confusion_matrix
)
from lightgbm import LGBMClassifier


def predict_probabilities(model: LGBMClassifier, X: pd.DataFrame) -> np.ndarray:
    """
    Generate prediction probabilities.

    Args:
        model: Trained LGBMClassifier.
        X: Feature data.

    Returns:
        np.ndarray: Predicted probabilities for positive class.
    """
    print("Generating predictions...")
    y_pred_proba = model.predict_proba(X)[:, 1]
    return y_pred_proba


def calculate_metrics(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Calculate comprehensive evaluation metrics.

    Args:
        y_true: True labels.
        y_pred_proba: Predicted probabilities.
        threshold: Classification threshold.

    Returns:
        Dict: Dictionary of metrics.
    """
    print("Calculating evaluation metrics...")

    y_pred = (y_pred_proba >= threshold).astype(int)

    metrics = {
        'auc': roc_auc_score(y_true, y_pred_proba),
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred),
        'log_loss': log_loss(y_true, y_pred_proba),
        'average_precision': average_precision_score(y_true, y_pred_proba),
        'threshold': threshold
    }

    print("Metrics calculated:")
    for metric, value in metrics.items():
        if metric != 'threshold':
            print(f"  {metric}: {value:.4f}")

    return metrics


def plot_roc_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    save_path: str
) -> None:
    """
    Plot ROC curve.

    Args:
        y_true: True labels.
        y_pred_proba: Predicted probabilities.
        save_path: Path to save the plot.
    """
    print("Creating ROC curve...")

    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    auc = roc_auc_score(y_true, y_pred_proba)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.4f})', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"ROC curve saved to {save_path}")


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    save_path: str
) -> None:
    """
    Plot Precision-Recall curve.

    Args:
        y_true: True labels.
        y_pred_proba: Predicted probabilities.
        save_path: Path to save the plot.
    """
    print("Creating Precision-Recall curve...")

    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    ap = average_precision_score(y_true, y_pred_proba)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f'PR Curve (AP = {ap:.4f})', linewidth=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc='best')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Precision-Recall curve saved to {save_path}")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    save_path: str,
    threshold: float = 0.5
) -> None:
    """
    Plot confusion matrix heatmap.

    Args:
        y_true: True labels.
        y_pred_proba: Predicted probabilities.
        save_path: Path to save the plot.
        threshold: Classification threshold.
    """
    print("Creating confusion matrix...")

    y_pred = (y_pred_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['No Default', 'Default'],
        yticklabels=['No Default', 'Default']
    )
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Confusion matrix saved to {save_path}")


def plot_prediction_distribution(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    save_path: str
) -> None:
    """
    Plot prediction probability distribution by class.

    Args:
        y_true: True labels.
        y_pred_proba: Predicted probabilities.
        save_path: Path to save the plot.
    """
    print("Creating prediction distribution plot...")

    plt.figure(figsize=(10, 6))

    # Plot histogram for each class
    plt.hist(
        y_pred_proba[y_true == 0],
        bins=50, alpha=0.5, label='No Default (Class 0)',
        color='blue'
    )
    plt.hist(
        y_pred_proba[y_true == 1],
        bins=50, alpha=0.5, label='Default (Class 1)',
        color='red'
    )

    plt.xlabel('Predicted Probability')
    plt.ylabel('Frequency')
    plt.title('Prediction Probability Distribution by True Class')
    plt.legend(loc='upper right')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Prediction distribution plot saved to {save_path}")


def generate_html_report(
    metrics: Dict[str, float],
    plots: Dict[str, str],
    params: Dict,
    feature_info: Dict,
    shap_info: Dict,
    save_path: str
) -> None:
    """
    Generate comprehensive HTML evaluation report.

    Args:
        metrics: Dictionary of evaluation metrics.
        plots: Dictionary mapping plot names to file paths.
        params: Model hyperparameters.
        feature_info: Feature selection information.
        shap_info: SHAP analysis information.
        save_path: Path to save the HTML report.
    """
    print("Generating HTML report...")

    html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Model Evaluation Report</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        h1 {{
            color: #333;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #555;
            border-bottom: 2px solid #ddd;
            padding-bottom: 5px;
            margin-top: 30px;
        }}
        .metric-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin: 20px 0;
        }}
        .metric-card {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .metric-label {{
            font-size: 14px;
            color: #666;
            text-transform: uppercase;
        }}
        .metric-value {{
            font-size: 28px;
            font-weight: bold;
            color: #4CAF50;
            margin-top: 5px;
        }}
        .plot-container {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            margin: 20px 0;
        }}
        .plot-container img {{
            max-width: 100%;
            height: auto;
        }}
        .info-section {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            margin: 20px 0;
        }}
        .param-list {{
            list-style: none;
            padding: 0;
        }}
        .param-list li {{
            padding: 8px;
            border-bottom: 1px solid #eee;
        }}
        .param-name {{
            font-weight: bold;
            color: #555;
        }}
        .param-value {{
            color: #777;
            float: right;
        }}
    </style>
</head>
<body>
    <h1>Customer Default Prediction Model - Evaluation Report</h1>

    <h2>Performance Metrics</h2>
    <div class="metric-grid">
        <div class="metric-card">
            <div class="metric-label">AUC-ROC</div>
            <div class="metric-value">{metrics['auc']:.4f}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Accuracy</div>
            <div class="metric-value">{metrics['accuracy']:.4f}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Precision</div>
            <div class="metric-value">{metrics['precision']:.4f}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Recall</div>
            <div class="metric-value">{metrics['recall']:.4f}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">F1 Score</div>
            <div class="metric-value">{metrics['f1']:.4f}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Log Loss</div>
            <div class="metric-value">{metrics['log_loss']:.4f}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Avg Precision</div>
            <div class="metric-value">{metrics['average_precision']:.4f}</div>
        </div>
    </div>

    <h2>ROC Curve</h2>
    <div class="plot-container">
        <img src="{plots.get('roc_curve', '')}" alt="ROC Curve">
    </div>

    <h2>Precision-Recall Curve</h2>
    <div class="plot-container">
        <img src="{plots.get('pr_curve', '')}" alt="Precision-Recall Curve">
    </div>

    <h2>Confusion Matrix</h2>
    <div class="plot-container">
        <img src="{plots.get('confusion_matrix', '')}" alt="Confusion Matrix">
    </div>

    <h2>Prediction Distribution</h2>
    <div class="plot-container">
        <img src="{plots.get('prediction_distribution', '')}" alt="Prediction Distribution">
    </div>

    <h2>SHAP Feature Importance (All Features)</h2>
    <div class="plot-container">
        <img src="{plots.get('shap_summary_all', '')}" alt="SHAP Summary - All Features">
    </div>

    <div class="plot-container">
        <img src="{plots.get('shap_bar_all', '')}" alt="SHAP Bar - All Features">
    </div>

    <h2>SHAP Analysis (Final Model)</h2>
    <div class="plot-container">
        <img src="{plots.get('shap_summary_final', '')}" alt="SHAP Summary - Final Model">
    </div>

    <h2>Hyperparameter Optimization</h2>
    <div class="plot-container">
        <img src="{plots.get('optuna_history', '')}" alt="Optuna Optimization History">
    </div>

    <h2>Model Configuration</h2>
    <div class="info-section">
        <h3>Selected Features ({len(feature_info.get('selected_features', []))} features)</h3>
        <ul class="param-list">
            {''.join([f'<li>{feat}</li>' for feat in feature_info.get('selected_features', [])])}
        </ul>
    </div>

    <div class="info-section">
        <h3>Hyperparameters</h3>
        <ul class="param-list">
            {''.join([f'<li><span class="param-name">{k}:</span><span class="param-value">{v}</span></li>' for k, v in params.items()])}
        </ul>
    </div>

    <div class="info-section">
        <h3>SHAP Analysis Info</h3>
        <ul class="param-list">
            <li><span class="param-name">Total Features Analyzed:</span><span class="param-value">{shap_info.get('total_features', 'N/A')}</span></li>
            <li><span class="param-name">Top Features Displayed:</span><span class="param-value">{shap_info.get('top_n_display', 'N/A')}</span></li>
            <li><span class="param-name">Features Used in Final Model:</span><span class="param-value">{shap_info.get('final_model_features', 'N/A')}</span></li>
        </ul>
    </div>

    <footer style="margin-top: 40px; padding-top: 20px; border-top: 1px solid #ddd; text-align: center; color: #999;">
        <p>Generated with Claude Code - PD-20251217 Project</p>
    </footer>
</body>
</html>
"""

    with open(save_path, 'w') as f:
        f.write(html_content)

    print(f"HTML report saved to {save_path}")
