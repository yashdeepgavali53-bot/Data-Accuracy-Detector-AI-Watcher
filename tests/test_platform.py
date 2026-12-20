import os
import sys
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cleaners.semi_structured import parse_semi_structured
from data_lineage import build_lineage_record
from database_connector import fetch_audit_history, save_audit_run
from domain_rules import run_domain_and_logic_audit
from drift_monitor import compare_baseline_vs_current
from model_evaluator import evaluate_classification_model, evaluate_regression_model
from validator_engine import analyze_and_clean_df


def test_clean_dataset_zero_false_positives():
    """Verifies 100% quality score on clean records with valid international phones and domain labels."""
    df = pd.DataFrame({
        "Customer_ID": ["CUST-101", "CUST-102", "CUST-103"],
        "City": ["Pune", "Mumbai", "Pune"],
        "Phone": ["+919876543210", "+14155552671", "+442079460958"],
        "Email": ["a@example.com", "b@example.org", "c@example.in"],
        "Diagnosis_Result": ["Negative", "Positive", "Inconclusive"],
        "Amount": [2500.0, 2600.0, 2550.0],
    })
    res = analyze_and_clean_df(df)
    assert res["metrics"]["syntactic_score"] == 100.0
    assert res["metrics"]["flagged_rows"] == 0
    assert len(res["clean_df"]) == 3


def test_dirty_dataset_cleaning_and_deduplication():
    """Verifies typo correction, invalid phone flagging, and post-normalization deduplication."""
    cities = ["Pune"] * 24 + ["Mumbai"]
    phones = [f"98765432{i:02d}" for i in range(23)] + ["9876543200", "123-BAD"]
    df = pd.DataFrame({"City": cities, "Phone": phones})

    res = analyze_and_clean_df(df)
    assert res["metrics"]["flagged_rows"] >= 1
    assert len(res["clean_df"]) < len(df)


def test_healthcare_clinical_contradiction_rule():
    """Verifies Mode 3 cross-column logic catches Stage IV + Negative biomarker contradiction."""
    df = pd.DataFrame({
        "Patient_ID": ["P1", "P2"],
        "Cancer_Stage": ["Stage IV", "Stage I"],
        "Biomarker_Status": ["Negative", "Positive"],
    })
    errs = run_domain_and_logic_audit(
        df,
        industry="Healthcare & Medical Research",
        purpose_mode="Mode 3: Cross-Column Logic Check",
    )
    assert len(errs) >= 1
    assert any("Stage IV" in e["Issue"] or "contradiction" in e["Issue"].lower() for e in errs)


def test_ml_classification_accuracy_paradox_alert():
    """Verifies Option B flags missed positive cases even when overall accuracy is high."""
    df = pd.DataFrame({
        "Actual": ["Negative"] * 95 + ["Positive"] * 5,
        "Predicted": ["Negative"] * 99 + ["Positive"] * 1,
        "Prob": [0.05] * 95 + [0.20, 0.30, 0.40, 0.45, 0.92],
    })
    eval_res = evaluate_classification_model(
        df,
        actual_col="Actual",
        pred_col="Predicted",
        prob_col="Prob",
        positive_label="Positive",
        min_sensitivity_target=0.99,
    )
    assert eval_res["metrics"]["accuracy_pct"] == 96.0
    assert eval_res["metrics"]["sensitivity_pct"] == 20.0
    assert eval_res["metrics"]["fn"] == 4
    assert eval_res["safety_passed"] is False


def test_ml_regression_evaluation():
    """Verifies Option B regression metrics (R2, MAE, RMSE, MSE)."""
    df = pd.DataFrame({
        "Actual": [100.0, 200.0, 300.0, 400.0],
        "Predicted": [102.0, 198.0, 305.0, 395.0],
    })
    reg_res = evaluate_regression_model(df, "Actual", "Predicted")
    assert reg_res["metrics"]["r2"] > 0.99
    assert reg_res["metrics"]["mae"] == 3.5


def test_semi_structured_json_schema_drift():
    """Verifies JSON parser detects missing keys across records (schema drift)."""
    raw_json = b'[{"id": 1, "city": "Pune", "mode": "UPI"}, {"id": 2, "city": "Mumbai"}]'
    df, errs = parse_semi_structured(raw_json, "json")
    assert df is not None
    assert len(df) == 2
    assert len(errs) == 1
    assert "mode" in errs[0]["Issue"]


def test_baseline_drift_monitor():
    """Verifies drift monitor catches missing columns and Z-shift distribution drift."""
    rev_vals = [100, 200, 300, 400, 500]
    reg_vals = ["West", "West", "West", "West", "West"]
    base = pd.DataFrame({"Revenue": rev_vals, "Region": reg_vals})
    curr = pd.DataFrame({"Revenue": [500, 510, 495, 505, 500]})
    drift = compare_baseline_vs_current(base, curr)
    assert "Region" in drift["missing_columns"]
    assert drift["alert_count"] >= 2


def test_lineage_and_sqlalchemy_persistence(tmp_path):
    """Verifies SHA-256 lineage generation and SQLite persistence round-trip."""
    db_file = tmp_path / "test_audit.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    sample_df = pd.DataFrame({"Order_ID": ["ORD1", "ORD2"], "City": ["Pune", "Mumbai"]})
    lineage = build_lineage_record(
        filename="orders.csv",
        industry="E-Commerce & Retail",
        operating_mode="Option A: Dataset Quality & Logic Audit",
        purpose_mode="Mode 1: Standard Data Hygiene",
        total_rows=2,
        quality_score=100.0,
        error_count=0,
        file_bytes=b"Order_ID,City\nORD1,Pune\nORD2,Mumbai",
        df=sample_df,
        alert_threshold=90.0,
    )
    ok, _ = save_audit_run(lineage, clean_df=sample_df, errors=[], db_url=db_url)
    assert ok is True

    hist = fetch_audit_history(db_url=db_url, limit=5)
    assert len(hist) == 1
    assert hist.iloc[0]["run_id"] == lineage["run_id"]