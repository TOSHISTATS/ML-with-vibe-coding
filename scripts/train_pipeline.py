"""Main training pipeline for customer default prediction model."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from pd_model.data_loader import (
    load_credit_data, preprocess_data, get_feature_target, split_data
)
from pd_model.feature_analyzer import (
    train_baseline_model, calculate_shap_values,
    get_feature_importance_from_shap, select_top_features,
    plot_shap_summary, plot_shap_bar
)
from pd_model.model_trainer import train_model, save_model
from pd_model.hyperparameter_tuner import (
    run_optimization, get_best_params, plot_optimization_history
)
from pd_model.evaluator import (
    predict_probabilities, calculate_metrics,
    plot_roc_curve, plot_precision_recall_curve,
    plot_confusion_matrix, plot_prediction_distribution,
    generate_html_report
)
from pd_model.utils import get_timestamp, save_json


def main():
    """Run the complete training pipeline."""
    print("=" * 80)
    print("CUSTOMER DEFAULT PREDICTION MODEL - TRAINING PIPELINE")
    print("=" * 80)
    print()

    # Configuration
    DATA_PATH = "data/raw/UCI_Credit_Card.csv"
    TEST_SIZE = 0.2
    N_TRIALS = 3
    TOP_N_FEATURES = 5
    MAX_DISPLAY_FEATURES = 10
    RANDOM_STATE = 42

    # Get timestamp for file naming
    timestamp = get_timestamp()

    # =========================================================================
    # STEP 1: Load and Preprocess Data
    # =========================================================================
    print("STEP 1: Loading and Preprocessing Data")
    print("-" * 80)

    df = load_credit_data(DATA_PATH)
    df = preprocess_data(df)
    X, y = get_feature_target(df)
    X_train, X_test, y_train, y_test = split_data(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    print()

    # =========================================================================
    # STEP 2: Baseline Model and SHAP Analysis (All Features)
    # =========================================================================
    print("STEP 2: Baseline Model and SHAP Analysis (All Features)")
    print("-" * 80)

    baseline_model = train_baseline_model(X_train, y_train)
    shap_values_all = calculate_shap_values(baseline_model, X_train)
    feature_importance = get_feature_importance_from_shap(
        shap_values_all, list(X_train.columns)
    )

    # Plot SHAP summary (top 10 features)
    plot_shap_summary(
        shap_values_all, X_train,
        save_path=f"reports/shap_summary_all_features_{timestamp}.png",
        max_display=MAX_DISPLAY_FEATURES
    )

    # Plot SHAP bar chart (top 10 features)
    plot_shap_bar(
        shap_values_all,
        save_path=f"reports/shap_bar_all_features_{timestamp}.png",
        max_display=MAX_DISPLAY_FEATURES
    )

    print()

    # =========================================================================
    # STEP 3: Feature Selection
    # =========================================================================
    print("STEP 3: Feature Selection")
    print("-" * 80)

    top_features = select_top_features(feature_importance, top_n=TOP_N_FEATURES)

    # Filter datasets to top features
    X_train_top = X_train[top_features]
    X_test_top = X_test[top_features]

    # Save feature importance
    save_json(
        {
            'selected_features': top_features,
            'importance_scores': {k: float(v) for k, v in list(feature_importance.items())[:TOP_N_FEATURES]}
        },
        f"models/feature_importance_{timestamp}.json"
    )

    print()

    # =========================================================================
    # STEP 4: Hyperparameter Tuning
    # =========================================================================
    print("STEP 4: Hyperparameter Tuning")
    print("-" * 80)

    study = run_optimization(X_train_top, y_train, n_trials=N_TRIALS)
    best_params = get_best_params(study)

    # Save best hyperparameters
    save_json(
        best_params,
        f"models/best_hyperparameters_{timestamp}.json"
    )

    # Plot optimization history
    plot_optimization_history(
        study,
        save_path=f"reports/optuna_history_{timestamp}.png"
    )

    print()

    # =========================================================================
    # STEP 5: Train Final Model
    # =========================================================================
    print("STEP 5: Training Final Model")
    print("-" * 80)

    final_model = train_model(best_params, X_train_top, y_train)

    # Save model
    save_model(final_model, f"models/lightgbm_model_{timestamp}.txt")

    print()

    # =========================================================================
    # STEP 6: Model Evaluation
    # =========================================================================
    print("STEP 6: Model Evaluation")
    print("-" * 80)

    y_pred_proba = predict_probabilities(final_model, X_test_top)
    metrics = calculate_metrics(y_test, y_pred_proba)

    # Save metrics
    save_json(
        metrics,
        f"reports/evaluation_metrics_{timestamp}.json"
    )

    print()

    # =========================================================================
    # STEP 7: Generate Visualizations
    # =========================================================================
    print("STEP 7: Generating Visualizations")
    print("-" * 80)

    plot_roc_curve(
        y_test, y_pred_proba,
        save_path=f"reports/roc_curve_{timestamp}.png"
    )

    plot_precision_recall_curve(
        y_test, y_pred_proba,
        save_path=f"reports/pr_curve_{timestamp}.png"
    )

    plot_confusion_matrix(
        y_test, y_pred_proba,
        save_path=f"reports/confusion_matrix_{timestamp}.png"
    )

    plot_prediction_distribution(
        y_test, y_pred_proba,
        save_path=f"reports/prediction_distribution_{timestamp}.png"
    )

    print()

    # =========================================================================
    # STEP 8: Final SHAP Analysis (on final model with 5 features)
    # =========================================================================
    print("STEP 8: Final SHAP Analysis (Final Model)")
    print("-" * 80)

    shap_values_final = calculate_shap_values(final_model, X_test_top)

    plot_shap_summary(
        shap_values_final, X_test_top,
        save_path=f"reports/shap_summary_final_{timestamp}.png",
        max_display=TOP_N_FEATURES  # Only 5 features in final model
    )

    print()

    # =========================================================================
    # STEP 9: Generate HTML Report
    # =========================================================================
    print("STEP 9: Generating HTML Report")
    print("-" * 80)

    plots = {
        'roc_curve': f"roc_curve_{timestamp}.png",
        'pr_curve': f"pr_curve_{timestamp}.png",
        'confusion_matrix': f"confusion_matrix_{timestamp}.png",
        'prediction_distribution': f"prediction_distribution_{timestamp}.png",
        'shap_summary_all': f"shap_summary_all_features_{timestamp}.png",
        'shap_bar_all': f"shap_bar_all_features_{timestamp}.png",
        'shap_summary_final': f"shap_summary_final_{timestamp}.png",
        'optuna_history': f"optuna_history_{timestamp}.png"
    }

    feature_info = {
        'selected_features': top_features,
        'total_features': len(X.columns)
    }

    shap_info = {
        'total_features': len(X.columns),
        'top_n_display': MAX_DISPLAY_FEATURES,
        'final_model_features': TOP_N_FEATURES
    }

    generate_html_report(
        metrics=metrics,
        plots=plots,
        params=best_params,
        feature_info=feature_info,
        shap_info=shap_info,
        save_path=f"reports/evaluation_report_{timestamp}.html"
    )

    print()

    # =========================================================================
    # Pipeline Complete
    # =========================================================================
    print("=" * 80)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print()
    print("Output files:")
    print(f"  Model: models/lightgbm_model_{timestamp}.txt")
    print(f"  Hyperparameters: models/best_hyperparameters_{timestamp}.json")
    print(f"  Features: models/feature_importance_{timestamp}.json")
    print(f"  Metrics: reports/evaluation_metrics_{timestamp}.json")
    print(f"  HTML Report: reports/evaluation_report_{timestamp}.html")
    print()
    print(f"Final Model AUC: {metrics['auc']:.4f}")
    print()


if __name__ == "__main__":
    main()
