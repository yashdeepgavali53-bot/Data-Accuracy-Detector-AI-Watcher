import re
import time
import tracemalloc
import pandas as pd
from rapidfuzz import process

VALID_DOMAIN_TOKENS = {
    "negative", "positive", "failed", "passed", "fraud", "legitimate",
    "inconclusive", "pending", "approved", "rejected", "active", "inactive"
}

PROTECTED_KEYWORDS = (
    "phone", "mobile", "contact", "id", "email", "code", "pin", "zip",
    "date", "time", "status", "result", "diagnosis", "label", "target"
)

PHONE_REGEX = re.compile(r"^\+?[1-9]\d{6,14}$")
EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def analyze_and_clean_df(df: pd.DataFrame, domain_rules: dict | None = None) -> dict:
    start_time = time.perf_counter()
    tracemalloc.start()

    errors = []
    syntactic_error_cells = 0
    semantic_error_cells = 0
    flagged_row_indices = set()
    auto_corrected_count = 0

    raw_rows, raw_cols = df.shape
    total_cells = raw_rows * raw_cols
    clean_df = df.copy()
    clean_df.columns = [str(c).strip() for c in clean_df.columns]

    obj_cols = clean_df.select_dtypes(include=["object","string","str"]).columns

    # 1. Vectorized Whitespace Trimming
    for col in obj_cols:
        clean_df[col] = clean_df[col].apply(lambda x: str(x).strip() if pd.notna(x) else x)

    # 2. Missing / Blank Cell Detection
    null_mask = clean_df.isna() | (clean_df.astype(str).apply(lambda s: s.str.strip() == ""))
    null_positions = list(zip(*null_mask.to_numpy().nonzero()))
    for r_idx, c_idx in null_positions:
        col_name = clean_df.columns[c_idx]
        errors.append({
            "Row": r_idx + 2,
            "Category": "Syntactic",
            "Location": f"Row {r_idx + 2}, Col '{col_name}'",
            "Original": "NULL / Blank",
            "Proposed": "Unknown / Median",
            "Issue": "Missing / Blank cell",
            "Action Taken": "Auto-filled",
        })
        syntactic_error_cells += 1
        auto_corrected_count += 1
        flagged_row_indices.add(r_idx)

    # 3. Protected Columns (International Phones, Emails, IDs) + Smart Category Typo Fix
    for col in obj_cols:
        col_lower = col.lower()
        non_null = clean_df[col].dropna().astype(str)
        if non_null.empty:
            continue

        is_hash_id = (
            non_null.head(50)
            .apply(lambda s: any(c.isdigit() for c in s) and any(c.isalpha() for c in s) and " " not in s)
            .mean()
            > 0.5
        )

        # International Phone Validation
        if any(p in col_lower for p in ("phone", "mobile", "contact")):
            normalized_phones = non_null.str.replace(r"[\s\-\(\)]", "", regex=True)
            bad_mask = ~normalized_phones.str.match(PHONE_REGEX)
            for r_idx, val in non_null[bad_mask].items():
                errors.append({
                    "Row": r_idx + 2,
                    "Category": "Syntactic",
                    "Location": f"Row {r_idx + 2}, Col '{col}'",
                    "Original": val,
                    "Proposed": "Manual Review",
                    "Issue": f"Invalid international phone '{val}'",
                    "Action Taken": "Flagged for Review",
                })
                syntactic_error_cells += 1
                flagged_row_indices.add(r_idx)
            clean_df.loc[non_null[~bad_mask].index, col] = normalized_phones[~bad_mask]

        # Email Validation
        elif "email" in col_lower or "mail" in col_lower:
            bad_mask = ~non_null.str.match(EMAIL_REGEX)
            for r_idx, val in non_null[bad_mask].items():
                errors.append({
                    "Row": r_idx + 2,
                    "Category": "Syntactic",
                    "Location": f"Row {r_idx + 2}, Col '{col}'",
                    "Original": val,
                    "Proposed": "Manual Review",
                    "Issue": f"Invalid email format '{val}'",
                    "Action Taken": "Flagged for Review",
                })
                syntactic_error_cells += 1
                flagged_row_indices.add(r_idx)

        # Smart Categorical Typo Fix (skips IDs, hashes, dates, and valid domain labels)
        elif not (any(k in col_lower for k in PROTECTED_KEYWORDS) or is_hash_id):
            value_counts = non_null.value_counts()
            common_values = value_counts[value_counts >= 2].index.tolist()
            unique_vals = non_null.unique()

            if 1 <= len(common_values) <= 100 and len(unique_vals) <= 200:
                typo_map = {}
                for u_val in unique_vals:
                    if u_val.lower() in VALID_DOMAIN_TOKENS or u_val in common_values:
                        continue
                    match, score, _ = process.extractOne(u_val, common_values)
                    if score >= 78:
                        typo_map[u_val] = match

                if typo_map:
                    matched_rows = clean_df[clean_df[col].isin(typo_map.keys())]
                    for r_idx, val in matched_rows[col].items():
                        fix = typo_map[val]
                        errors.append({
                            "Row": r_idx + 2,
                            "Category": "Syntactic",
                            "Location": f"Row {r_idx + 2}, Col '{col}'",
                            "Original": val,
                            "Proposed": fix,
                            "Issue": f"Category typo '{val}' -> '{fix}'",
                            "Action Taken": "Auto-corrected",
                        })
                        syntactic_error_cells += 1
                        auto_corrected_count += 1
                        flagged_row_indices.add(r_idx)
                    clean_df[col] = clean_df[col].replace(typo_map)

    # 4. Duplicate Detection AFTER Normalization & Typo Fixes
    dup_mask = clean_df.duplicated()
    for r_idx in clean_df[dup_mask].index:
        errors.append({
            "Row": r_idx + 2,
            "Category": "Syntactic",
            "Location": f"Row {r_idx + 2}",
            "Original": "Duplicate Record",
            "Proposed": "Drop Duplicate",
            "Issue": "Duplicate row (post-normalization)",
            "Action Taken": "Removed duplicate row",
        })
        syntactic_error_cells += raw_cols
        auto_corrected_count += 1
        flagged_row_indices.add(r_idx)

    # Separate clean vs flagged rows before dropping duplicates
    flagged_df = df.loc[sorted(flagged_row_indices)].copy() if flagged_row_indices else pd.DataFrame(columns=df.columns)
    clean_df = clean_df.drop_duplicates().reset_index(drop=True)

    # 5. Numerical IQR Anomaly Detection (Semantic / Policy Layer) + Median Imputation
    for col in clean_df.select_dtypes(include="number").columns:
        median_val = clean_df[col].median()
        clean_df[col] = clean_df[col].fillna(median_val)
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        if IQR > 0:
            upper = Q3 + 1.5 * IQR
            lower = Q1 - 1.5 * IQR
            outliers = df[col][(df[col] > upper) | (df[col] < lower)]
            for r_idx, val in outliers.items():
                errors.append({
                    "Row": r_idx + 2,
                    "Category": "Semantic",
                    "Location": f"Row {r_idx + 2}, Col '{col}'",
                    "Original": str(val),
                    "Proposed": f"Expected [{lower:.2f}, {upper:.2f}]",
                    "Issue": f"Statistical outlier '{val}'",
                    "Action Taken": "Flagged for Review",
                })
                semantic_error_cells += 1
                flagged_row_indices.add(r_idx)

    for col in obj_cols:
        clean_df[col] = clean_df[col].fillna("Unknown")

    # 6. Two-Layer Data Quality Scores
    syntactic_score = max(0.0, ((total_cells - syntactic_error_cells) / total_cells) * 100) if total_cells > 0 else 100.0
    semantic_score = max(0.0, ((total_cells - semantic_error_cells) / total_cells) * 100) if total_cells > 0 else 100.0
    overall_quality_score = round((0.6 * syntactic_score) + (0.4 * semantic_score), 2)

    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    runtime_sec = round(time.perf_counter() - start_time, 3)

    return {
        "errors": errors,
        "clean_df": clean_df,
        "flagged_df": flagged_df,
        "metrics": {
            "total_rows": raw_rows,
            "total_cells": total_cells,
            "syntactic_score": round(syntactic_score, 1),
            "semantic_score": round(semantic_score, 1),
            "overall_quality_score": overall_quality_score,
            "invalid_cells": syntactic_error_cells + semantic_error_cells,
            "flagged_rows": len(flagged_row_indices),
            "fully_clean_rows": max(0, raw_rows - len(flagged_row_indices)),
            "auto_corrected": auto_corrected_count,
            "runtime_sec": runtime_sec,
            "peak_memory_mb": round(peak_mem_bytes / (1024 * 1024), 2),
        },
    }