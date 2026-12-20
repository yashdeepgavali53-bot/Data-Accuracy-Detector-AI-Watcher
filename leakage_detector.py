import pandas as pd

LEAKAGE_KEYWORDS = ("future", "post_", "after_", "leak", "ground_truth", "actual", "outcome_date", "discharge")

def audit_ml_leakage_and_labels(df: pd.DataFrame, target_col: str, pred_col: str | None = None) -> list[dict]:
    warnings = []
    if target_col not in df.columns:
        return warnings

    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        warnings.append({
            "Risk Type": "Duplicate Contamination",
            "Feature / Scope": "Dataset Rows",
            "Severity": "High",
            "Explanation": f"Found {dup_count:,} exact duplicate rows; random splitting will cause train/test leakage.",
        })

    vc = df[target_col].dropna().value_counts(normalize=True)
    if len(vc) >= 2 and vc.min() < 0.05:
        warnings.append({
            "Risk Type": "Severe Class Imbalance",
            "Feature / Scope": target_col,
            "Severity": "Medium",
            "Explanation": f"Minority class '{vc.idxmin()}' is only {vc.min()*100:.2f}% of records.",
        })

    y_num = pd.to_numeric(df[target_col], errors="coerce")
    if y_num.isna().all():
        y_num = pd.Series(pd.factorize(df[target_col])[0], index=df.index)

    for col in df.columns:
        if col in (target_col, pred_col):
            continue
        col_lower = str(col).lower()

        if any(k in col_lower for k in LEAKAGE_KEYWORDS):
            warnings.append({
                "Risk Type": "Potential Post-Event / Target Leakage",
                "Feature / Scope": col,
                "Severity": "High",
                "Explanation": f"Column '{col}' suggests post-outcome or future data unavailable at prediction time.",
            })

        x_num = pd.to_numeric(df[col], errors="coerce")
        if x_num.notna().mean() > 0.8 and x_num.nunique() > 1 and y_num.nunique() > 1:
            corr = abs(x_num.corr(y_num))
            if pd.notna(corr) and corr >= 0.95:
                warnings.append({
                    "Risk Type": "Suspiciously High Feature-Target Correlation",
                    "Feature / Scope": col,
                    "Severity": "High",
                    "Explanation": f"Feature '{col}' has |r| = {corr:.3f} with '{target_col}', indicating possible leakage.",
                })

    return warnings