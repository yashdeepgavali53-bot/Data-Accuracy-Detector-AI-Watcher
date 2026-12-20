import pandas as pd

def compare_baseline_vs_current(baseline_df: pd.DataFrame, current_df: pd.DataFrame) -> dict:
    """
    Phase 3D: Continuous Monitoring & Drift Detection (Blueprint §17)
    Compares schema, missing-value spikes, and numeric mean shifts between baseline and incoming datasets.
    """
    base_cols = set(baseline_df.columns)
    curr_cols = set(current_df.columns)

    missing_cols = sorted(base_cols - curr_cols)
    new_cols = sorted(curr_cols - base_cols)
    shared_cols = sorted(base_cols & curr_cols)

    drift_rows = []
    for col in shared_cols:
        base_null = baseline_df[col].isna().mean() * 100
        curr_null = current_df[col].isna().mean() * 100
        null_delta = round(curr_null - base_null, 2)

        status = "Stable"
        details = f"Nulls: {base_null:.1f}% -> {curr_null:.1f}%"

        if abs(null_delta) >= 5.0:
            status = "Null Drift Alert"

        if pd.api.types.is_numeric_dtype(baseline_df[col]) and pd.api.types.is_numeric_dtype(current_df[col]):
            b_mean = baseline_df[col].mean()
            c_mean = current_df[col].mean()
            b_std = baseline_df[col].std()
            if pd.notna(b_mean) and pd.notna(c_mean) and pd.notna(b_std) and b_std > 0:
                z_shift = abs(c_mean - b_mean) / b_std
                details += f" | Mean: {b_mean:.2f} -> {c_mean:.2f} ({z_shift:.2f} SD)"
                if z_shift >= 0.5:
                    status = "Distribution Drift Alert"

        drift_rows.append({
            "Column": col,
            "Status": status,
            "Shift Details": details,
        })

    return {
        "missing_columns": missing_cols,
        "new_columns": new_cols,
        "drift_df": pd.DataFrame(drift_rows),
        "alert_count": sum(1 for r in drift_rows if "Alert" in r["Status"]) + len(missing_cols),
    }