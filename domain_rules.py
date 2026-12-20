import pandas as pd

INDUSTRY_CONFIGS = {
    "Healthcare & Medical": {
        "quality_threshold": 99.5,
        "positive_label": "Positive",
        "min_recall_target": 0.99,
        "critical_terms": ["Negative", "Inconclusive", "Critical"],
        "risk_note": "High-Stakes Clinical Notice: Missing even 1% of positive diagnoses (False Negatives) poses direct patient risk.",
    },
    "Banking & Finance": {
        "quality_threshold": 98.5,
        "positive_label": "Fraud",
        "min_recall_target": 0.95,
        "critical_terms": ["Fraud", "Default", "Chargeback", "Failed"],
        "risk_note": "Financial Compliance Notice: False Negatives represent undetected fraud or credit defaults.",
    },
    "Insurance": {
        "quality_threshold": 98.0,
        "positive_label": "Fraud",
        "min_recall_target": 0.94,
        "critical_terms": ["Fraud", "Rejected", "Lapsed"],
        "risk_note": "Underwriting Notice: Uncaught fraudulent claims or policy date mismatches cause direct loss.",
    },
    "E-Commerce & Retail": {
        "quality_threshold": 92.0,
        "positive_label": "Churn",
        "min_recall_target": 0.85,
        "critical_terms": ["Cancelled", "Refunded", "Lost"],
        "risk_note": "Commercial Notice: Pricing/discount mismatches and missed churn signals impact revenue.",
    },
    "Education": {
        "quality_threshold": 95.0,
        "positive_label": "Dropout",
        "min_recall_target": 0.90,
        "critical_terms": ["Dropout", "Fail", "Detained"],
        "risk_note": "Academic Notice: Missing at-risk students (False Negatives) prevents timely intervention.",
    },
    "Manufacturing & Industrial": {
        "quality_threshold": 97.0,
        "positive_label": "Defective",
        "min_recall_target": 0.96,
        "critical_terms": ["Defective", "Rejected", "Fault"],
        "risk_note": "Safety & QA Notice: Undetected equipment faults or defective batches risk line failure.",
    },
    "Human Resources": {
        "quality_threshold": 94.0,
        "positive_label": "Attrition",
        "min_recall_target": 0.85,
        "critical_terms": ["Terminated", "Attrited", "Non-Compliant"],
        "risk_note": "HR Governance Notice: Date contradictions and payroll discrepancies require audit.",
    },
    "Custom / General Business": {
        "quality_threshold": 90.0,
        "positive_label": "Positive",
        "min_recall_target": 0.90,
        "critical_terms": [],
        "risk_note": "Standard Governance: Configure custom target terms and recall thresholds as needed.",
    },
}


def run_domain_and_logic_audit(
    df: pd.DataFrame,
    industry: str = "Custom / General Business",
    purpose_mode: str = "Mode 1: Standard Data Hygiene",
    custom_target_terms: list[str] | None = None,
) -> list[dict]:
    """
    Universal Semantic & Cross-Column Logic Engine across all Blueprint industries.
    """
    policy_errors = []
    cols_lower = {c.lower(): c for c in df.columns}

    # Mode 2: Strict Target Term Audit
    if "Mode 2" in purpose_mode and custom_target_terms:
        clean_terms = {t.strip().lower() for t in custom_target_terms if t.strip()}
        for col in df.select_dtypes(include="object").columns:
            for r_idx, val in df[col].dropna().astype(str).items():
                if val.strip().lower() in clean_terms:
                    policy_errors.append({
                        "Row": r_idx + 2,
                        "Category": "Semantic",
                        "Location": f"Row {r_idx + 2}, Col '{col}'",
                        "Original": val,
                        "Proposed": "Domain Review",
                        "Issue": f"[{industry}] Flagged target term '{val}'",
                        "Action Taken": "Policy Warning",
                    })

    # Mode 3 (or domain-specific active): Cross-Column Logic Validation
    if "Mode 3" in purpose_mode or industry != "Custom / General Business":
        # 1. Healthcare: Diagnosis Stage vs Biomarker / Clinical Notes
        stage_col = next((v for k, v in cols_lower.items() if "stage" in k), None)
        marker_col = next((v for k, v in cols_lower.items() if "biomarker" in k or "marker" in k), None)
        notes_col = next((v for k, v in cols_lower.items() if "note" in k or "comment" in k), None)

        if stage_col and marker_col:
            for r_idx, row in df.iterrows():
                stage_val = str(row[stage_col]).strip().lower() if pd.notna(row[stage_col]) else ""
                marker_val = str(row[marker_col]).strip().lower() if pd.notna(row[marker_col]) else ""
                notes_val = str(row[notes_col]).strip().lower() if notes_col and pd.notna(row[notes_col]) else ""
                if any(s in stage_val for s in ("stage i", "stage ii", "stage iii", "stage iv")) and marker_val in ("negative", "inconclusive"):
                    policy_errors.append({
                        "Row": r_idx + 2,
                        "Category": "Semantic",
                        "Location": f"Row {r_idx + 2} ({stage_col} vs {marker_col})",
                        "Original": f"{row[stage_col]} | {row[marker_col]}",
                        "Proposed": "Verify Clinical Staging",
                        "Issue": f"Clinical contradiction: '{row[stage_col]}' with '{row[marker_col]}' biomarker",
                        "Action Taken": "Flagged for Clinical Review",
                    })
                elif notes_col and marker_val in ("negative", "inconclusive") and any(k in notes_val for k in ("biopsy confirmed", "urgent", "ca-125")):
                    policy_errors.append({
                        "Row": r_idx + 2,
                        "Category": "Semantic",
                        "Location": f"Row {r_idx + 2} ({marker_col} vs {notes_col})",
                        "Original": f"{row[marker_col]} | {row[notes_col]}",
                        "Proposed": "Reconcile Lab & Notes",
                        "Issue": "Urgent/confirmed clinical note contradicts Negative/Inconclusive result",
                        "Action Taken": "Flagged for Clinical Review",
                    })

        # 2. E-Commerce / Finance / Insurance: Discount > Original Price
        orig_price = next((v for k, v in cols_lower.items() if "original_price" in k or "mrp" in k or "list_price" in k), None)
        disc_price = next((v for k, v in cols_lower.items() if "discount_price" in k or "sale_price" in k or "final_price" in k), None)
        if orig_price and disc_price:
            bad = df[pd.to_numeric(df[disc_price], errors="coerce") > pd.to_numeric(df[orig_price], errors="coerce")]
            for r_idx, row in bad.iterrows():
                policy_errors.append({
                    "Row": r_idx + 2,
                    "Category": "Semantic",
                    "Location": f"Row {r_idx + 2} ({disc_price} vs {orig_price})",
                    "Original": f"{row[disc_price]} > {row[orig_price]}",
                    "Proposed": "Fix Pricing Logic",
                    "Issue": "Discounted/sale price exceeds original price",
                    "Action Taken": "Flagged for Review",
                })

        # 3. Education: Obtained Marks > Maximum Marks
        marks_col = next((v for k, v in cols_lower.items() if "marks" in k and "max" not in k and "total" not in k), None)
        max_marks_col = next((v for k, v in cols_lower.items() if "max_marks" in k or "total_marks" in k), None)
        if marks_col and max_marks_col:
            bad = df[pd.to_numeric(df[marks_col], errors="coerce") > pd.to_numeric(df[max_marks_col], errors="coerce")]
            for r_idx, row in bad.iterrows():
                policy_errors.append({
                    "Row": r_idx + 2,
                    "Category": "Semantic",
                    "Location": f"Row {r_idx + 2} ({marks_col} vs {max_marks_col})",
                    "Original": f"{row[marks_col]} / {row[max_marks_col]}",
                    "Proposed": "Verify Exam Score",
                    "Issue": "Obtained marks exceed maximum possible marks",
                    "Action Taken": "Flagged for Review",
                })

        # 4. Universal Chronological Date Check (Start/Joining/Order Date vs End/Leaving/Delivery Date)
        start_col = next((v for k, v in cols_lower.items() if any(w in k for w in ("start_date", "joining_date", "order_date", "policy_start"))), None)
        end_col = next((v for k, v in cols_lower.items() if any(w in k for w in ("end_date", "leaving_date", "delivery_date", "policy_end"))), None)
        if start_col and end_col:
            s_dt = pd.to_datetime(df[start_col], errors="coerce")
            e_dt = pd.to_datetime(df[end_col], errors="coerce")
            bad = df[(s_dt.notna()) & (e_dt.notna()) & (e_dt < s_dt)]
            for r_idx, row in bad.iterrows():
                policy_errors.append({
                    "Row": r_idx + 2,
                    "Category": "Semantic",
                    "Location": f"Row {r_idx + 2} ({start_col} vs {end_col})",
                    "Original": f"{row[start_col]} -> {row[end_col]}",
                    "Proposed": "Fix Chronology",
                    "Issue": "End/completion date precedes start date",
                    "Action Taken": "Flagged for Review",
                })

    return policy_errors