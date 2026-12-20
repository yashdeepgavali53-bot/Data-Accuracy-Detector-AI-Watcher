import os
import sys
import time
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from domain_rules import run_domain_and_logic_audit
from validator_engine import analyze_and_clean_df


def build_ground_truth_dataset(total_rows: int = 10_000) -> tuple[pd.DataFrame, set[int]]:
    """
    Creates a reproducible Healthcare dataset with 500 intentionally injected errors
    (missing cells, invalid phones/emails, outliers, and clinical stage contradictions)
    and returns (df, true_dirty_row_indices).
    """
    rows = []
    dirty_rows: set[int] = set()

    for i in range(total_rows):
        row = {
            "Patient_ID": f"PAT-{100000 + i}",
            "City": "Pune" if i % 2 == 0 else "Mumbai",
            "Phone": f"+9198{i % 100000000:08d}",
            "Email": f"patient{i}@hospital.org",
            "Diagnosis_Result": "Negative" if i % 3 else "Positive",
            "Cancer_Stage": "Stage I" if i % 3 else "Stage II",
            "Biomarker_Status": "Negative" if i % 3 else "Positive",
            "Hemoglobin_g_dL": round(13.5 + (i % 4) * 0.4, 2),
        }

        if i < 100:
            row["Email"] = "invalid-email-format"
            dirty_rows.add(i)
        elif 100 <= i < 200:
            row["Phone"] = "12-BAD"
            dirty_rows.add(i)
        elif 200 <= i < 300:
            row["Hemoglobin_g_dL"] = 999.9
            dirty_rows.add(i)
        elif 300 <= i < 400:
            row["City"] = None
            dirty_rows.add(i)
        elif 400 <= i < 500:
            row["Cancer_Stage"] = "Stage IV"
            row["Biomarker_Status"] = "Negative"
            dirty_rows.add(i)

        rows.append(row)

    return pd.DataFrame(rows), dirty_rows


def run_benchmark():
    df, true_dirty = build_ground_truth_dataset(total_rows=10_000)

    t0 = time.perf_counter()
    syn_res = analyze_and_clean_df(df)
    dom_errs = run_domain_and_logic_audit(
        df,
        industry="Healthcare & Medical Research",
        purpose_mode="Mode 3: Cross-Column Logic Check",
    )
    elapsed = time.perf_counter() - t0

    # Separate Syntactic Violations vs. High-Severity Stage IV Contradictions
    detected_critical: set[int] = set()
    for err in syn_res["errors"]:
        r = err.get("Row")
        if isinstance(r, int) and r >= 1:
            detected_critical.add(r - 1)

    for err in dom_errs:
        r = err.get("Row")
        issue_txt = str(err.get("Issue", ""))
        if isinstance(r, int) and r >= 1 and "Stage IV" in issue_txt:
            detected_critical.add(r - 1)

    all_rows = set(range(len(df)))
    true_clean = all_rows - true_dirty

    tp = len(detected_critical & true_dirty)
    fp = len(detected_critical & true_clean)
    fn = len(true_dirty - detected_critical)
    tn = len(true_clean - detected_critical)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    throughput = len(df) / elapsed

    print("=" * 64)
    print("GROUND-TRUTH DETECTOR BENCHMARK REPORT (10,000 ROWS / 500 ERRORS)")
    print("=" * 64)
    print(f"True Positives (Caught Critical Errors) : {tp} / {len(true_dirty)}")
    print(f"False Positives (Clean Rows Flagged)    : {fp}")
    print(f"False Negatives (Missed Critical Errors): {fn}")
    print(f"Advisory Domain Policy Warnings         : {len(dom_errs)}")
    print("-" * 64)
    print(f"Critical Detection Precision            : {precision * 100:.2f}%")
    print(f"Critical Detection Recall (Sensitivity) : {recall * 100:.2f}%")
    print(f"Specificity                             : {specificity * 100:.2f}%")
    print(f"Critical Detection F1-Score             : {f1 * 100:.2f}%")
    print(f"Runtime / Throughput                    : {elapsed:.3f}s ({throughput:,.0f} rows/sec)")
    print("=" * 64)


if __name__ == "__main__":
    run_benchmark()