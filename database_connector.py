import os
import re
import pandas as pd
from sqlalchemy import create_engine, text

DEFAULT_DB_URL = "sqlite:///output/audit_history.db"


def get_engine(db_url: str = DEFAULT_DB_URL):
    """Creates a SQLAlchemy engine for SQLite (default) or external SQL Server / PostgreSQL."""
    resolved_url = (db_url or "").strip() or DEFAULT_DB_URL
    if resolved_url.startswith("sqlite:///"):
        db_path = resolved_url.replace("sqlite:///", "", 1)
        parent_dir = os.path.dirname(db_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
    return create_engine(resolved_url, future=True)


def _sanitize_table_name(filename: str) -> str:
    base_name = os.path.splitext(os.path.basename(filename))[0]
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", base_name).strip("_").lower()
    return f"cleaned_{cleaned[:35] or 'dataset'}"


def save_audit_run(
    lineage: dict,
    clean_df: pd.DataFrame | None = None,
    errors: list | None = None,
    db_url: str = DEFAULT_DB_URL,
) -> tuple[bool, str]:
    """
    Persists audit run lineage metadata, top 5,000 error logs, and cleaned tables
    into a SQL database for historical quality monitoring and governance (Blueprint §11 & §17).
    """
    try:
        engine = get_engine(db_url)
        src = lineage.get("source_artifact", {})
        cfg = lineage.get("governance_configuration", {})
        out = lineage.get("audit_outcome", {})

        run_record = pd.DataFrame([{
            "run_id": lineage["run_id"],
            "timestamp_utc": lineage["timestamp_utc"],
            "filename": src.get("filename", "unknown"),
            "sha256_fingerprint": src.get("sha256_fingerprint", "N/A"),
            "industry_domain": cfg.get("industry_domain", "General"),
            "operating_mode": cfg.get("operating_mode", "Option A"),
            "validation_purpose": cfg.get("validation_purpose", "Standard"),
            "total_rows": src.get("row_count", 0),
            "quality_score_pct": out.get("quality_or_recall_score_pct", 0.0),
            "issues_detected": out.get("total_issues_detected", 0),
            "threshold_passed": out.get("threshold_passed"),
        }])
        run_record.to_sql("audit_runs", engine, if_exists="append", index=False)

        if errors:
            err_df = pd.DataFrame(errors[:5000]).copy()
            err_df.insert(0, "run_id", lineage["run_id"])
            err_df.to_sql("audit_error_logs", engine, if_exists="append", index=False)

        table_note = ""
        if clean_df is not None and not clean_df.empty and len(clean_df) <= 500_000:
            table_name = _sanitize_table_name(src.get("filename", "dataset"))
            clean_df.to_sql(table_name, engine, if_exists="replace", index=False)
            table_note = f" + cleaned table `{table_name}`"

        return True, f"Persisted `{lineage['run_id']}` to SQL warehouse{table_note}!"
    except Exception as exc:
        return False, f"SQL persistence failed: {exc}"


def fetch_audit_history(db_url: str = DEFAULT_DB_URL, limit: int = 50) -> pd.DataFrame:
    """Retrieves historical audit runs for continuous quality trend monitoring."""
    try:
        engine = get_engine(db_url)
        query = text(
            f"SELECT run_id, timestamp_utc, filename, industry_domain, operating_mode, "
            f"total_rows, quality_score_pct, issues_detected, threshold_passed "
            f"FROM audit_runs ORDER BY timestamp_utc DESC LIMIT {int(limit)}"
        )
        with engine.connect() as conn:
            return pd.read_sql(query, conn)
    except Exception:
        return pd.DataFrame()