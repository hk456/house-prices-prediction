# src/model_evaluator.py
# Evaluates models

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, mean_squared_error

def evaluate_model(y_true, y_pred, original_y=None):
    """
    Compute regression metrics.

    :param y_true: True target values (log scale)
    :param y_pred: Predicted target values (log scale)
    :return: dictionary of metrics
    """

    metrics = {
        'RMSE': root_mean_squared_error(y_true, y_pred),
        'MAE': mean_absolute_error(y_true, y_pred),
        'MSE': mean_squared_error(y_true, y_pred),
        'R2': r2_score(y_true, y_pred)
    }

    # If original scale is provided, also compute metrics there
    if original_y is not None:
        # Convert predictions back to original scale
        y_pred_original = np.exp(y_pred)
        y_true_original = np.exp(y_true) if original_y is None else original_y

        metrics['RMSE_original'] = root_mean_squared_error(y_true_original, y_pred_original)
        metrics['MAE_original'] = mean_absolute_error(y_true_original, y_pred_original)
        metrics['R2_original'] = r2_score(y_true_original, y_pred_original)

    return metrics

def evaluate_models(models, X_val, y_val, original_y=None):
    """
    Evaluate multiple models on validation data
    :param models: Dictionary of trained models
    :param X_val: Validation features
    :param y_val: Validation targets (log scale)
    :param original_y: (Optional) Original targets in original scale
    :return: DataFrame with metrics for each model, sorted by RMSE
    """

    results = []

    for name, model in models.items():
        y_pred = model.predict(X_val)
        metrics = evaluate_model(y_true=y_val, y_pred=y_pred, original_y=original_y)

        result = {
            'Model': name,
            'RMSE': metrics['RMSE'],
            'MAE': metrics['MAE'],
            'MSE': metrics['MSE'],
            'R2': metrics['R2']
        }

        # Add original scale metrics if possible
        if 'RMSE_original' in metrics:
            result['RMSE_original'] = metrics['RMSE_original']
            result['MAE_original'] = metrics['MAE_original']
            result['R2_original'] = metrics['R2_original']

        results.append(result)

    return pd.DataFrame(results).sort_values(by='RMSE', ascending=False)

def evaluate_ensembles(ensembles, X_val, y_val):
    """
    Evaluate ensemble models on validation data.
    :param ensembles:
    :param X_val:
    :param y_val:
    :return: DataFrame with metrics
    """
    results = []

    for name, model in ensembles.items():
        y_pred = model.predict(X_val)
        metrics = evaluate_model(y_val, y_pred)
        results.append({
            'Model': name,
            'RMSE': metrics['RMSE'],
            'MAE': metrics['MAE'],
            'R2': metrics['R2'],
        })

    return pd.DataFrame(results).sort_values('RMSE')

def print_model_comparison(results_df):
    """
    Pretty print the model comparison results
    :param results_df:
    :return:
    """

    print("=" * 70)
    print("Model comparison (sorted by RMSE):")
    print("=" * 70)
    print(results_df.round(4).to_string())
    print("=" * 70)
    print("\n Best Model:", results_df.iloc[0]['Model'])
    print(f"RMSE: {results_df.iloc[0]['RMSE']:.4f}")
    print(f"MAE: {results_df.iloc[0]['MAE']:.4f}")

def evaluate_and_select_best(models, X_val, y_val, original_y=None):
    """
    Evaluate all models and return the best one.
    :param models:
    :param X_val:
    :param y_val:
    :param original_y:
    :return: The best performing model and results_df: DataFrame with all results
    """

    results_df = evaluate_models(models, X_val, y_val, original_y)
    print_model_comparison(results_df)

    best_model_name = results_df.iloc[0]['Model']
    best_model = models[best_model_name]

    return best_model, results_df

def compare_predictions(y_true, y_pred_new, y_pred_baseline, model_names, original_y=None):
    """
    Compare predictions between two models.
    :param y_true: True target values (log scale)
    :param y_pred_new: Predicted target values (log scale)
    :param y_pred_baseline: Predictions from baseline model (log scale)
    :param model_names: Tuple of (baseline_name, new_model_name)
    :param original_y: (Optional) Original targets in original scale
    :return: DataFrame comparing two models
    """

    baseline_name, new_name = model_names

    baseline_metrics = evaluate_model(y_true=y_true, y_pred=y_pred_baseline, original_y=original_y)
    new_metrics = evaluate_model(y_true=y_true, y_pred=y_pred_new, original_y=original_y)

    comparison = pd.DataFrame([
        {
            'Model': baseline_name,
            'RMSE': baseline_metrics['RMSE'],
            'MAE': baseline_metrics['MAE'],
            'MSE': baseline_metrics['MSE'],
            'R2': baseline_metrics['R2']
        },
        {
            'Model': new_name,
            'RMSE': new_metrics['RMSE'],
            'MAE': new_metrics['MAE'],
            'MSE': new_metrics['MSE'],
            'R2': new_metrics['R2']
        }
    ])

    # Add original scale metrics if available
    if 'RMSE_original' in baseline_metrics:
        comparison['RMSE_original'] = [
            baseline_metrics['RMSE_original'],
            new_metrics['RMSE_original']
        ]
        comparison['R2_original'] = [
            baseline_metrics['R2_original'],
            new_metrics['R2_original']
        ]

    print("=" * 70)
    print(f"Model Comparison: {baseline_name} vs {new_name}")
    print("=" * 70)
    print(comparison.round(4).to_string())
    print("=" * 70)

    # Determine which is better
    if new_metrics['RMSE'] < baseline_metrics['RMSE']:
        improvement = (baseline_metrics['RMSE'] - new_metrics['RMSE']) / baseline_metrics['RMSE'] * 100
        print(f"\n{new_name} is better! RMSE improved by {improvement:.2f}%")
    else:
        degradation = (new_metrics['RMSE'] - baseline_metrics['RMSE']) / baseline_metrics['RMSE'] * 100
        print(f"\n{new_name} is worse. RMSE degraded by {degradation:.2f}%")

    return comparison



