import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classification_model(
    df: pd.DataFrame,
    actual_col: str,
    pred_col: str,
    prob_col: str | None = None,
    positive_label: str = "Positive",
    min_sensitivity_target: float = 0.99,
) -> dict:
    """
    Option B (Classification): High-stakes model reliability evaluator.
    Flags False Negatives (missed positive cases) even when overall accuracy looks high.
    """
    y_true = (
        df[actual_col].astype(str).str.strip().str.lower()
        == positive_label.strip().lower()
    ).astype(int)
    y_pred = (
        df[pred_col].astype(str).str.strip().str.lower()
        == positive_label.strip().lower()
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    acc = accuracy_score(y_true, y_pred)
    sensitivity = recall_score(y_true, y_pred, zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    roc_auc = None
    if prob_col and prob_col != "None" and prob_col in df.columns:
        try:
            y_prob = pd.to_numeric(df[prob_col], errors="coerce").fillna(0.0)
            roc_auc = round(float(roc_auc_score(y_true, y_prob)), 4)
        except Exception:
            roc_auc = None

    missed_positives_df = df[(y_true == 1) & (y_pred == 0)].copy()
    false_positives_df = df[(y_true == 0) & (y_pred == 1)].copy()
    safety_passed = sensitivity >= min_sensitivity_target

    return {
        "metrics": {
            "accuracy_pct": round(acc * 100, 2),
            "sensitivity_pct": round(sensitivity * 100, 2),
            "specificity_pct": round(specificity * 100, 2),
            "precision_pct": round(precision * 100, 2),
            "f1_pct": round(f1 * 100, 2),
            "fnr_pct": round(fnr * 100, 2),
            "fpr_pct": round(fpr * 100, 2),
            "roc_auc": roc_auc,
            "tp": int(tp),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
        },
        "safety_passed": safety_passed,
        "missed_positives_df": missed_positives_df,
        "false_positives_df": false_positives_df,
    }


def evaluate_regression_model(
    df: pd.DataFrame, actual_col: str, pred_col: str
) -> dict:
    """Option B (Regression / Forecasting): MAE, MSE, RMSE, R2 & residual outlier check."""
    valid = df[[actual_col, pred_col]].apply(pd.to_numeric, errors="coerce").dropna()
    y_true = valid[actual_col].to_numpy()
    y_pred = valid[pred_col].to_numpy()

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_true, y_pred)

    residuals = np.abs(y_true - y_pred)
    threshold = np.percentile(residuals, 95) if len(residuals) > 0 else 0
    worst_df = df.loc[valid.index[residuals >= threshold]].copy()

    return {
        "metrics": {
            "mae": round(float(mae), 4),
            "mse": round(float(mse), 4),
            "rmse": round(rmse, 4),
            "r2": round(float(r2), 4),
            "samples": len(valid),
        },
        "worst_predictions_df": worst_df,
    }