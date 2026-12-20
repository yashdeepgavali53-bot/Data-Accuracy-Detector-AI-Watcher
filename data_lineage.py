from datetime import datetime, timezone
import hashlib
import uuid
import pandas as pd


def compute_dataset_fingerprint(
    file_bytes: bytes | None = None,
    df: pd.DataFrame | None = None,
) -> str:
    """
    Computes a SHA-256 cryptographic fingerprint of the dataset.
    Uses raw file bytes when available, or hashes schema + sample rows for multi-GB files.
    """
    if file_bytes:
        return hashlib.sha256(file_bytes).hexdigest()

    if df is not None and not df.empty:
        hasher = hashlib.sha256()
        hasher.update(str(df.shape).encode("utf-8"))
        hasher.update("|".join(map(str, df.columns)).encode("utf-8"))
        sample = pd.concat([df.head(500), df.tail(500)])
        hasher.update(sample.to_csv(index=False).encode("utf-8", errors="replace"))
        return hasher.hexdigest()

    return "UNAVAILABLE"


def build_lineage_record(
    filename: str,
    industry: str,
    operating_mode: str,
    purpose_mode: str,
    total_rows: int,
    quality_score: float,
    error_count: int,
    file_bytes: bytes | None = None,
    df: pd.DataFrame | None = None,
    alert_threshold: float | None = None,
) -> dict:
    """
    Builds a reproducible Data Governance & Audit Lineage Manifest (Blueprint §11).
    Tracks Run ID, UTC timestamp, dataset fingerprint, active rules, and outcome metrics.
    """
    utc_now = datetime.now(timezone.utc)
    run_id = f"RUN-{utc_now.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"

    return {
        "run_id": run_id,
        "timestamp_utc": utc_now.isoformat(),
        "source_artifact": {
            "filename": filename,
            "sha256_fingerprint": compute_dataset_fingerprint(file_bytes=file_bytes, df=df),
            "row_count": int(total_rows),
            "column_count": int(df.shape[1]) if df is not None else None,
        },
        "governance_configuration": {
            "industry_domain": industry,
            "operating_mode": operating_mode,
            "validation_purpose": purpose_mode,
            "quality_threshold_pct": alert_threshold,
            "rule_engine_version": "2.1.0-enterprise",
        },
        "audit_outcome": {
            "quality_or_recall_score_pct": round(float(quality_score), 2),
            "total_issues_detected": int(error_count),
            "threshold_passed": (
                bool(quality_score >= alert_threshold)
                if alert_threshold is not None
                else None
            ),
        },
    }