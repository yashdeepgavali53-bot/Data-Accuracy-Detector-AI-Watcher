import pandas as pd

def profile_and_validate_schema(df: pd.DataFrame) -> dict:
    schema_summary = []
    type_errors = []

    for col in df.columns:
        non_null = df[col].dropna().astype(str).str.strip()
        non_null = non_null[non_null != ""]
        total_valid = len(non_null)
        col_lower = str(col).lower()

        if total_valid == 0:
            schema_summary.append({
                "Column": col,
                "Inferred Type": "Empty",
                "Completeness (%)": 0.0,
                "Unique Values": 0,
            })
            continue

        completeness = round((total_valid / max(len(df), 1)) * 100, 1)
        unique_cnt = non_null.nunique()

        is_date_col = any(k in col_lower for k in ("date", "dob", "timestamp", "time", "created", "updated"))
        if is_date_col:
            parsed_dates = pd.to_datetime(non_null, errors="coerce")
            bad_dates = non_null[parsed_dates.isna()]
            for r_idx, val in bad_dates.items():
                type_errors.append({
                    "Row": r_idx + 2,
                    "Category": "Syntactic",
                    "Location": f"Row {r_idx + 2}, Col '{col}'",
                    "Original": val,
                    "Proposed": "Valid ISO Date (YYYY-MM-DD)",
                    "Issue": f"Invalid calendar date '{val}' in date column",
                    "Action Taken": "Flagged for Schema Review",
                })
            inferred_type = "Date / Timestamp"
        else:
            is_id_or_phone = any(k in col_lower for k in ("id", "phone", "mobile", "contact", "zip", "pin", "code"))
            num_parsed = pd.to_numeric(non_null, errors="coerce")
            num_ratio = num_parsed.notna().mean()

            if not is_id_or_phone and 0.80 <= num_ratio < 1.0:
                bad_nums = non_null[num_parsed.isna()]
                for r_idx, val in bad_nums.items():
                    type_errors.append({
                        "Row": r_idx + 2,
                        "Category": "Syntactic",
                        "Location": f"Row {r_idx + 2}, Col '{col}'",
                        "Original": val,
                        "Proposed": "Numeric Value",
                        "Issue": f"Data type mismatch: text '{val}' inside numeric column",
                        "Action Taken": "Flagged for Schema Review",
                    })
                inferred_type = "Numeric (Mixed Type)"
            elif not is_id_or_phone and num_ratio == 1.0:
                inferred_type = "Numeric"
            elif unique_cnt == total_valid and total_valid > 10:
                inferred_type = "Unique Identifier"
            elif unique_cnt <= 25:
                inferred_type = "Categorical"
            else:
                inferred_type = "Free Text / String"

        schema_summary.append({
            "Column": col,
            "Inferred Type": inferred_type,
            "Completeness (%)": completeness,
            "Unique Values": unique_cnt,
        })

    return {
        "schema_df": pd.DataFrame(schema_summary),
        "type_errors": type_errors,
    }