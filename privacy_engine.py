import re
import pandas as pd

PII_PATTERNS = {
    "Email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "Phone": re.compile(r"\+?\d[\d\s\-\(\)]{7,15}\d"),
    "SSN / Tax ID": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "Aadhaar-like 12-Digit": re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"),
}

PII_COL_KEYWORDS = ("email", "phone", "mobile", "patient_id", "ssn", "aadhaar", "passport", "account", "salary")

def scan_pii_columns(df: pd.DataFrame) -> list[dict]:
    findings = []
    for col in df.columns:
        col_lower = str(col).lower()
        sample = df[col].dropna().astype(str).head(200)
        if sample.empty:
            continue

        matched_types = set()
        if any(k in col_lower for k in PII_COL_KEYWORDS):
            matched_types.add("Sensitive Column Name")

        joined = " | ".join(sample.tolist())
        for label, regex in PII_PATTERNS.items():
            if regex.search(joined):
                matched_types.add(label)

        if matched_types:
            findings.append({
                "Column": col,
                "Detected PII Risk": ", ".join(sorted(matched_types)),
                "Protection Status": "Masked before AI Briefing",
            })
    return findings

def mask_sensitive_text(text: str) -> str:
    masked = PII_PATTERNS["Email"].sub("[MASKED_EMAIL]", str(text))
    masked = PII_PATTERNS["SSN / Tax ID"].sub("[MASKED_ID]", masked)
    masked = PII_PATTERNS["Aadhaar-like 12-Digit"].sub("[MASKED_ID]", masked)
    masked = PII_PATTERNS["Phone"].sub("[MASKED_PHONE]", masked)
    return masked

def sanitize_errors_for_ai(errors: list[dict]) -> list[dict]:
    safe_errors = []
    for err in errors[:50]:
        safe_errors.append({
            k: mask_sensitive_text(v) if isinstance(v, str) else v
            for k, v in err.items()
        })
    return safe_errors