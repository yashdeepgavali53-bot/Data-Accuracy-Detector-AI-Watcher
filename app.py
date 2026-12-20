import gc
import io
import os
import tempfile
import time

import docx
import pandas as pd
import pdfplumber
from spellchecker import SpellChecker
import streamlit as st

from agents.anomaly_watcher import generate_ai_summary, send_alert_email
from cleaners.media_cleaner import (
    audit_image,
    audit_video_and_extract_audio,
    transcribe_audio_groq,
)
from cleaners.semi_structured import parse_semi_structured
from domain_rules import INDUSTRY_CONFIGS, run_domain_and_logic_audit
from drift_monitor import compare_baseline_vs_current
from leakage_detector import audit_ml_leakage_and_labels
from model_evaluator import (
    evaluate_classification_model,
    evaluate_regression_model,
)
from privacy_engine import sanitize_errors_for_ai, scan_pii_columns
from schema_validator import profile_and_validate_schema
from validator_engine import analyze_and_clean_df

st.set_page_config(
    page_title="Data Accuracy Detector & AI Watcher",
    page_icon="🔍",
    layout="wide",
)

with st.sidebar:
    st.header("🏢 Industry & Governance")
    selected_industry = st.selectbox(
        "Select Industry Domain", list(INDUSTRY_CONFIGS.keys())
    )
    ind_cfg = INDUSTRY_CONFIGS[selected_industry]

    operating_mode = st.radio(
        "Operating Option",
        [
            "Option A: Dataset Quality & Logic Audit",
            "Option B: ML Model Evaluation & Risk Check",
        ],
    )

    purpose_mode = "Mode 1: Standard Data Hygiene"
    custom_terms_input = ""
    if "Option A" in operating_mode:
        purpose_mode = st.selectbox(
            "Validation Purpose Mode",
            [
                "Mode 1: Standard Data Hygiene",
                "Mode 2: Strict Target Term Audit",
                "Mode 3: Cross-Column Logic Check",
            ],
        )
        if "Mode 2" in purpose_mode:
            default_terms = ", ".join(ind_cfg["critical_terms"])
            custom_terms_input = st.text_input(
                "Critical Terms to Flag (comma-separated)", value=default_terms
            )

    alert_threshold = st.slider(
        "Alert if Quality / Recall Drops Below (%)",
        50.0,
        100.0,
        float(ind_cfg["quality_threshold"]),
        step=0.5,
    )
    st.caption(f"⚠️ {ind_cfg['risk_note']}")
    st.divider()
    st.subheader("📈 Baseline Drift Monitor (Optional)")
    baseline_file = st.file_uploader(
        "Upload Baseline CSV/XLSX to compare drift",
        type=["csv", "xlsx"],
        key="baseline_uploader",
    )
    st.divider()
    st.header("🤖 AI Watcher & Alerts")
    groq_key = st.text_input(
        "Groq API Key (optional)",
        type="password",
        help="Free key from https://groq.com for LLM briefings & media transcription",
    )

    st.subheader("📧 Email Alert Settings")
    sender_email = st.text_input("Sender Gmail")
    app_password = st.text_input("Gmail App Password", type="password")
    recipient_email = st.text_input("Manager Recipient Email")
    st.divider()
    st.subheader("🗄️ SQL Warehouse Connection")
    db_url_input = st.text_input(
        "SQLAlchemy DB URL (optional)",
        value="sqlite:///output/audit_history.db",
        help="Defaults to local SQLite. Supports PostgreSQL, MySQL, or SQL Server URLs.",
    )
st.title("🔍 Data Accuracy Detector & AI Watcher")
st.caption(
    f"Active Domain: **{selected_industry}** | Mode: **{operating_mode}** | "
    f"Target Threshold: **{alert_threshold}%**"
)


@st.cache_resource
def load_spellchecker():
    return SpellChecker()


def check_text_lines(lines, source_label="Line"):
    spell = load_spellchecker()
    errors = []
    cleaned_lines = []
    total_words = 0
    for idx, line in enumerate(lines, start=1):
        words = line.split()
        new_words = []
        for w in words:
            clean_w = w.strip(".,!?;:\"'()[]")
            if clean_w.isalpha() and len(clean_w) > 2:
                total_words += 1
                if clean_w.lower() in spell.unknown([clean_w]):
                    fix = spell.correction(clean_w)
                    errors.append({
                        "Row": idx,
                        "Location": f"{source_label} {idx}",
                        "Issue": f"Spelling: '{clean_w}'",
                        "Action Taken": f"Suggested '{fix}'" if fix else "Flagged",
                    })
                    new_words.append(fix if fix else w)
                else:
                    new_words.append(w)
            else:
                new_words.append(w)
        cleaned_lines.append(" ".join(new_words))
    accuracy = (
        max(0.0, ((total_words - len(errors)) / total_words) * 100)
        if total_words > 0
        else 100.0
    )
    return errors, accuracy, "\n".join(cleaned_lines)


uploaded_file = st.file_uploader(
    "Attach dataset, model predictions, document, or media file",
    type=[
        "xlsx",
        "csv",
        "json",
        "xml",
        "docx",
        "pdf",
        "png",
        "jpg",
        "jpeg",
        "mp3",
        "wav",
        "mp4",
        "mov",
    ],
)

if uploaded_file is not None:
    with st.spinner(f"Analyzing {uploaded_file.name}..."):
        file_bytes = uploaded_file
        file_ext = uploaded_file.name.split(".")[-1].lower()
        errors = []
        accuracy = 100.0
        total_rows = 1

        if file_ext in ["xlsx", "csv", "json", "xml"]:
            schema_errors = []
            if file_ext in ["xlsx", "csv"]:
                df = (
                    pd.read_excel(file_bytes, engine="openpyxl")
                    if file_ext == "xlsx"
                    else pd.read_csv(file_bytes, low_memory=False)
                )
            else:
                df, schema_errors = parse_semi_structured(
                    uploaded_file.getvalue(), file_ext
                )
                if df is None:
                    st.error("Could not parse file due to syntax/structure errors:")
                    st.dataframe(pd.DataFrame(schema_errors), width="stretch")
                    st.stop()

            pii_findings = scan_pii_columns(df)
            if pii_findings:
                with st.expander(
                    f"🔒 Privacy Guard: {len(pii_findings)} PII Column(s) Detected & Masked"
                ):
                    st.dataframe(pd.DataFrame(pii_findings), width="stretch")

            if baseline_file is not None:
                base_ext = baseline_file.name.split(".")[-1].lower()
                base_df = (
                    pd.read_excel(baseline_file, engine="openpyxl")
                    if base_ext == "xlsx"
                    else pd.read_csv(baseline_file, low_memory=False)
                )
                drift_res = compare_baseline_vs_current(base_df, df)
                with st.expander(
                    f"📈 Data Drift Report ({drift_res['alert_count']} Alert(s))",
                    expanded=True,
                ):
                    if drift_res["missing_columns"]:
                        st.error(
                            f"Missing Columns vs Baseline: {drift_res['missing_columns']}"
                        )
                    st.dataframe(drift_res["drift_df"], width="stretch")

            if "Option B" in operating_mode:
                st.subheader("📊 Option B: ML Model Reliability & Risk Assessment")
                problem_type = st.selectbox(
                    "Model Problem Type",
                    [
                        "Classification (Binary / Target Outcome)",
                        "Regression / Forecasting",
                    ],)
                cols = list(df.columns)
                actual_keys = ("actual", "biomarker", "diagnosis", "target", "label", "result")
                pred_keys = ("pred", "forecast", "output", "score")
                default_actual = next((i for i, c in enumerate(cols) if any(k in c.lower() for k in actual_keys)), 0)
                default_pred = next((i for i, c in enumerate(cols) if any(k in c.lower() for k in pred_keys)), default_actual)
                c1, c2 = st.columns(2)
                actual_col = c1.selectbox("Actual / Ground-Truth Column", cols, index=default_actual)
                pred_col = c2.selectbox("Predicted Outcome Column", cols, index=default_pred)
                leakage_warnings = audit_ml_leakage_and_labels(df, actual_col, pred_col)          
                cols = list(df.columns)
        
                if leakage_warnings:
                    with st.expander(
                        f"🧪 Data Leakage & Label Quality Warnings ({len(leakage_warnings)})",
                        expanded=True,
                    ):
                        st.dataframe(pd.DataFrame(leakage_warnings), width="stretch")

                if "Classification" in problem_type:
                    c3, c4 = st.columns(2)
                    prob_col = c3.selectbox(
                        "Predicted Probability Column (optional)", ["None"] + cols
                    )
                    pos_label = c4.text_input(
                        "Critical Positive Target Label",
                        value=ind_cfg["positive_label"],
                    )
                    min_recall = alert_threshold / 100.0

                    eval_res = evaluate_classification_model(
                        df, actual_col, pred_col, prob_col, pos_label, min_recall
                    )
                    m = eval_res["metrics"]
                    total_rows = len(df)
                    accuracy = m["sensitivity_pct"]

                    k1, k2, k3, k4, k5 = st.columns(5)
                    k1.metric("Overall Accuracy", f"{m['accuracy_pct']}%")
                    k2.metric("Sensitivity (Recall)", f"{m['sensitivity_pct']}%")
                    k3.metric("Specificity", f"{m['specificity_pct']}%")
                    k4.metric("False Negative Rate", f"{m['fnr_pct']}%")
                    k5.metric("F1-Score", f"{m['f1_pct']}%")

                    if m["roc_auc"] is not None:
                        st.caption(f"ROC-AUC Score: **{m['roc_auc']}**")

                    if not eval_res["safety_passed"]:
                        st.error(
                            f"🚨 CRITICAL RELIABILITY ALERT ({selected_industry}): "
                            f"Model missed **{m['fn']}** actual '{pos_label}' cases "
                            f"(Sensitivity {m['sensitivity_pct']}% < required {alert_threshold}%). "
                            f"Overall accuracy ({m['accuracy_pct']}%) hides dangerous False Negatives!"
                        )
                    else:
                        st.success(
                            f"✅ Model meets {selected_industry} recall safety threshold ({m['sensitivity_pct']}% >= {alert_threshold}%)."
                        )

                    cm_df = pd.DataFrame(
                        [[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
                        index=[f"Actual Not-{pos_label}", f"Actual {pos_label}"],
                        columns=[
                            f"Predicted Not-{pos_label}",
                            f"Predicted {pos_label}",
                        ],
                    )
                    st.subheader("Confusion Matrix")
                    st.dataframe(cm_df, width="stretch")

                    missed_df = eval_res["missed_positives_df"]
                    for r_idx in missed_df.index:
                        errors.append({
                            "Row": r_idx + 2,
                            "Location": f"Row {r_idx + 2}",
                            "Issue": f"False Negative: Missed actual '{pos_label}'",
                            "Action Taken": "Critical Review Required",
                        })

                    if not missed_df.empty:
                        st.subheader(
                            f"🚨 Missed Positive Cases / False Negatives ({len(missed_df):,} rows)"
                        )
                        st.dataframe(missed_df.head(500), width="stretch")
                        st.download_button(
                            "📥 Download Missed Positive Cases (CSV)",
                            missed_df.to_csv(index=False).encode("utf-8"),
                            "missed_false_negatives.csv",
                            "text/csv",
                        )

                else:
                    reg_res = evaluate_regression_model(df, actual_col, pred_col)
                    m = reg_res["metrics"]
                    total_rows = m["samples"]
                    accuracy = max(0.0, round(m["r2"] * 100, 2))
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("R2 Score", f"{m['r2']}")
                    k2.metric("MAE", f"{m['mae']}")
                    k3.metric("RMSE", f"{m['rmse']}")
                    k4.metric("MSE", f"{m['mse']}")
                    st.subheader("Top 5% Largest Residual Errors")
                    st.dataframe(
                        reg_res["worst_predictions_df"].head(500), width="stretch"
                    )

            else:
                target_list = (
                    [t.strip() for t in custom_terms_input.split(",") if t.strip()]
                    if "Mode 2" in purpose_mode
                    else []
                )

                # Big-Data Chunked Streaming (> 500,000 rows) to prevent browser RAM freeze
                if len(df) > 500_000:
                    t0 = time.time()
                    os.makedirs("output", exist_ok=True)
                    out_path = os.path.join(
                        "output", f"cleaned_{uploaded_file.name.split('.')[0]}.csv"
                    )
                    chunk_size = 1_000_000
                    num_chunks = (len(df) + chunk_size - 1) // chunk_size
                    prog = st.progress(
                        0,
                        text=f"Big-Data Chunked Mode: Auditing {len(df):,} rows in {num_chunks} batches...",
                    )

                    total_rows = len(df)
                    total_cells = max(total_rows * len(df.columns), 1)
                    total_clean_count = 0
                    total_flagged_count = 0
                    total_domain_err_count = 0
                    syn_scores, sem_scores = [], []
                    errors = []
                    flagged_samples = []
                    clean_preview = df.head(500).copy()
                    schema_res = profile_and_validate_schema(df.head(50_000))

                    for c_idx in range(num_chunks):
                        chunk = df.iloc[
                            c_idx * chunk_size : (c_idx + 1) * chunk_size
                        ].reset_index(drop=True)
                        res = analyze_and_clean_df(chunk)
                        d_errs = run_domain_and_logic_audit(
                            chunk,
                            industry=selected_industry,
                            purpose_mode=purpose_mode,
                            custom_target_terms=target_list,
                        )
                        c_clean = res["clean_df"]
                        c_clean.to_csv(
                            out_path,
                            mode="w" if c_idx == 0 else "a",
                            header=(c_idx == 0),
                            index=False,
                        )

                        c_flagged_idx = set(res["flagged_df"].index) | {
                            e["Row"] - 2 for e in d_errs if "Row" in e
                        }
                        total_clean_count += len(c_clean)
                        total_flagged_count += len(c_flagged_idx)
                        total_domain_err_count += len(d_errs)
                        syn_scores.append(res["metrics"]["syntactic_score"])
                        sem_scores.append(res["metrics"]["semantic_score"])

                        if len(errors) < 500:
                            errors.extend((res["errors"] + d_errs)[:100])
                        if len(flagged_samples) < 500 and c_flagged_idx:
                            flagged_samples.append(
                                chunk.loc[sorted(c_flagged_idx)].head(50)
                            )

                        del chunk, res, d_errs, c_clean
                        gc.collect()
                        prog.progress(
                            (c_idx + 1) / num_chunks,
                            text=f"Audited {min((c_idx + 1) * chunk_size, total_rows):,} / {total_rows:,} rows...",
                        )

                    elapsed_sec = round(time.time() - t0, 2)
                    avg_syn = round(sum(syn_scores) / len(syn_scores), 1)
                    adjusted_semantic_score = max(
                        0.0,
                        round(
                            (sum(sem_scores) / len(sem_scores))
                            - ((total_domain_err_count / total_cells) * 100),
                            1,
                        ),
                    )
                    overall_quality = round(
                        (0.6 * avg_syn) + (0.4 * adjusted_semantic_score), 1
                    )
                    accuracy = overall_quality

                    col1, col2, col3, col4, col5 = st.columns(5)
                    col1.metric("Total Rows", f"{total_rows:,}")
                    col2.metric("Overall Quality", f"{overall_quality:.1f}%")
                    col3.metric("Syntactic Hygiene", f"{avg_syn:.1f}%")
                    col4.metric(
                        "Semantic Compliance", f"{adjusted_semantic_score:.1f}%"
                    )
                    col5.metric("Flagged Rows", f"{total_flagged_count:,}")
                    st.caption(
                        f"⚡ Chunked Runtime: {elapsed_sec}s | Logic Warnings: {total_domain_err_count:,} | "
                        f"Fully Clean Rows Saved: {total_clean_count:,}"
                    )

                    with st.expander("🧬 Automated Schema & Type Profile"):
                        st.dataframe(schema_res["schema_df"], width="stretch")

                    st.subheader(
                        "1️⃣ Where to Work On (Error & Policy Audit Log - Top 500)"
                    )
                    if errors:
                        err_df = pd.DataFrame(errors).drop(
                            columns=["Row"], errors="ignore"
                        )
                        st.dataframe(err_df.head(500), width="stretch")
                        st.download_button(
                            "📥 Download Sample Error & Policy Report (CSV)",
                            err_df.to_csv(index=False).encode("utf-8"),
                            "error_audit_report.csv",
                            "text/csv",
                        )

                    if flagged_samples:
                        with st.expander(
                            f"🚩 View Sample Flagged Rows Requiring Review ({total_flagged_count:,} total flagged)"
                        ):
                            st.dataframe(
                                pd.concat(flagged_samples).head(500), width="stretch"
                            )

                    st.subheader("📋 Analyst-Ready Cleaned Data Preview (Top 500 Rows)")
                    st.dataframe(clean_preview, width="stretch")
                    st.success(
                        f"Big-Data Mode: Saved {total_clean_count:,} cleaned rows directly to '{out_path}' on disk!"
                    )

                # Standard Fast Single-Pass Mode (<= 500,000 rows)
                else:
                    schema_res = profile_and_validate_schema(df)
                    result = analyze_and_clean_df(df)
                    domain_errors = run_domain_and_logic_audit(
                        df,
                        industry=selected_industry,
                        purpose_mode=purpose_mode,
                        custom_target_terms=target_list,
                    )

                    errors = (
                        schema_errors
                        + schema_res["type_errors"]
                        + result["errors"]
                        + domain_errors
                    )
                    clean_df = result["clean_df"]
                    metrics = result["metrics"]
                    total_rows = metrics["total_rows"]
                    total_cells = max(metrics["total_cells"], 1)

                    domain_flagged_rows = {
                        e["Row"] - 2
                        for e in (domain_errors + schema_res["type_errors"])
                        if "Row" in e
                    }
                    all_flagged_indices = sorted(set(result["flagged_df"].index) | domain_flagged_rows
                    )
                    flagged_df = (
                        df.loc[all_flagged_indices].copy()
                        if all_flagged_indices
                        else pd.DataFrame(columns=df.columns)
                    )

                    adjusted_semantic_score = max(
                        0.0,
                        round(
                            metrics["semantic_score"]
                            - ((len(domain_errors) / total_cells) * 100),
                            1,
                        ),
                    )
                    overall_quality = round(
                        (0.6 * metrics["syntactic_score"])
                        + (0.4 * adjusted_semantic_score),
                        1,
                    )
                    accuracy = overall_quality
                    error_rows = set(all_flagged_indices)

                    col1, col2, col3, col4, col5 = st.columns(5)
                    col1.metric("Total Rows", f"{total_rows:,}")
                    col2.metric("Overall Quality", f"{overall_quality:.1f}%")
                    col3.metric(
                        "Syntactic Hygiene", f"{metrics['syntactic_score']:.1f}%"
                    )
                    col4.metric(
                        "Semantic Compliance", f"{adjusted_semantic_score:.1f}%"
                    )
                    col5.metric("Flagged Rows", f"{len(all_flagged_indices):,}")
                    st.caption(
                        f"⚡ Runtime: {metrics['runtime_sec']}s | Peak RAM: {metrics['peak_memory_mb']} MB | "
                        f"Schema/Logic Warnings: {len(domain_errors) + len(schema_res['type_errors']):,} | "
                        f"Fully Clean Rows: {max(0, total_rows - len(all_flagged_indices)):,}"
                    )

                    with st.expander("🧬 Automated Schema & Type Profile"):
                        st.dataframe(schema_res["schema_df"], width="stretch")

                    st.subheader(
                        "1️⃣ Where to Work On (Error & Policy Audit Log - Top 500)"
                    )
                    if errors:
                        err_df = pd.DataFrame(errors).drop(
                            columns=["Row"], errors="ignore"
                        )
                        st.dataframe(err_df.head(500), width="stretch")
                        st.download_button(
                            "📥 Download Full Error & Policy Report (CSV)",
                            err_df.to_csv(index=False).encode("utf-8"),
                            "error_audit_report.csv",
                            "text/csv",
                        )
                    else:
                        st.success("No syntactic or domain policy violations found!")

                    if not flagged_df.empty:
                        with st.expander(
                            f"🚩 View Flagged Rows Requiring Human Review ({len(flagged_df):,} rows)"
                        ):
                            st.dataframe(flagged_df.head(500), width="stretch")

                    op_cols = [
                        c
                        for c in clean_df.columns
                        if "operator" in c.lower() or "entered" in c.lower()
                    ]
                    if op_cols:
                        op_col = op_cols[0]
                        st.subheader("2️⃣ Operator Accuracy Leaderboard")
                        leaderboard = []
                        for op_name, group in df.groupby(op_col):
                            total_op_rows = len(group)
                            bad_op_rows = sum(
                                1 for idx in group.index if idx in error_rows
                            )
                            op_acc = (
                                ((total_op_rows - bad_op_rows) / total_op_rows) * 100
                                if total_op_rows > 0
                                else 100.0
                            )
                            leaderboard.append({
                                "Operator": op_name,
                                "Total Entries": total_op_rows,
                                "Rows with Errors": bad_op_rows,
                                "Accuracy (%)": round(op_acc, 1),
                            })
                        lb_df = (
                            pd.DataFrame(leaderboard)
                            .sort_values(by="Accuracy (%)", ascending=False)
                            .reset_index(drop=True)
                        )
                        c1, c2 = st.columns([1.2, 1])
                        with c1:
                            st.dataframe(lb_df, width="stretch")
                        with c2:
                            st.bar_chart(lb_df.set_index("Operator")["Accuracy (%)"])

                    st.subheader("📋 Analyst-Ready Cleaned Data Preview (Top 500 Rows)")
                    st.dataframe(clean_df.head(500), width="stretch")
                    st.download_button(
                        "📥 Download Full Cleaned CSV (Fast)",
                        clean_df.to_csv(index=False).encode("utf-8"),
                        f"cleaned_{uploaded_file.name.split('.')[0]}.csv",
                        "text/csv",
                    )

        elif file_ext in ["docx", "pdf"]:
            lines = []
            if file_ext == "docx":
                doc = docx.Document(file_bytes)
                lines = [p.text for p in doc.paragraphs if p.text.strip()]
            else:
                with pdfplumber.open(file_bytes) as pdf:
                    for page in pdf.pages:
                        text = page.extract_text()
                        if text:
                            lines.extend(text.split("\n"))
            errors, accuracy, cleaned_text = check_text_lines(lines)
            total_rows = max(len(lines), 1)
            col1, col2 = st.columns(2)
            col1.metric("Document Quality", f"{accuracy:.1f}%")
            col2.metric("Spelling Issues Found", len(errors))
            if errors:
                err_df = pd.DataFrame(errors).drop(columns=["Row"], errors="ignore")
                st.dataframe(err_df, width="stretch")
            st.download_button(
                "📥 Download Cleaned Text (.txt)",
                cleaned_text.encode("utf-8"),
                "cleaned_document.txt",
                "text/plain",
            )

        elif file_ext in ["png", "jpg", "jpeg"]:
            lines, media_errors = audit_image(uploaded_file.getvalue(), file_ext)
            text_errors, text_accuracy, cleaned_text = check_text_lines(
                lines, source_label="OCR Line"
            )
            errors = media_errors + text_errors
            total_rows = max(len(lines), 1)
            accuracy = (
                max(0.0, text_accuracy - (len(media_errors) * 10.0))
                if lines
                else 0.0
            )
            col1, col2 = st.columns(2)
            col1.metric("Image & OCR Quality", f"{accuracy:.1f}%")
            col2.metric("Issues Found", len(errors))
            if errors:
                err_df = pd.DataFrame(errors).drop(columns=["Row"], errors="ignore")
                st.dataframe(err_df, width="stretch")
            st.download_button(
                "📥 Download Extracted Text (.txt)",
                cleaned_text.encode("utf-8"),
                "extracted_ocr.txt",
                "text/plain",
            )

        elif file_ext in ["mp3", "wav", "mp4", "mov"]:
            if file_ext in ["mp4", "mov"]:
                mp3_path, media_errors = audit_video_and_extract_audio(
                    uploaded_file.getvalue(), file_ext
                )
            else:
                media_errors = []
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=f".{file_ext}"
                ) as tmp_aud:
                    tmp_aud.write(uploaded_file.getvalue())
                    mp3_path = tmp_aud.name

            lines = transcribe_audio_groq(mp3_path, groq_key) if mp3_path else []
            if mp3_path and os.path.exists(mp3_path):
                os.remove(mp3_path)

            text_errors, text_accuracy, cleaned_text = check_text_lines(
                lines, source_label="Transcript Line"
            )
            errors = media_errors + text_errors
            total_rows = max(len(lines), 1)
            accuracy = (
                max(0.0, text_accuracy - (len(media_errors) * 10.0))
                if lines
                else (100.0 if not media_errors else 0.0)
            )
            col1, col2 = st.columns(2)
            col1.metric("Media & Transcript Quality", f"{accuracy:.1f}%")
            col2.metric("Issues Found", len(errors))
            if errors:
                err_df = pd.DataFrame(errors).drop(columns=["Row"], errors="ignore")
                st.dataframe(err_df, width="stretch")
            if cleaned_text:
                st.download_button(
                    "📥 Download Cleaned Transcript (.txt)",
                    cleaned_text.encode("utf-8"),
                    "cleaned_transcript.txt",
                    "text/plain",
                )

        # Governance, Audit Lineage & SQL Warehouse Persistence (Blueprint §11 & §17)
        st.divider()
        st.subheader("🛡️ Governance, Audit Lineage & SQL Warehouse")
        import json
        from data_lineage import build_lineage_record
        from database_connector import fetch_audit_history, save_audit_run

        current_df = locals().get("df", None)
        raw_bytes = (
            uploaded_file.getvalue()
            if uploaded_file.size <= 100_000_000
            else None
        )
        lineage = build_lineage_record(
            filename=uploaded_file.name,
            industry=selected_industry,
            operating_mode=operating_mode,
            purpose_mode=purpose_mode,
            total_rows=total_rows,
            quality_score=accuracy,
            error_count=len(errors),
            file_bytes=raw_bytes,
            df=current_df,
            alert_threshold=alert_threshold,
        )
        sha_short = lineage["source_artifact"]["sha256_fingerprint"][:16]
        st.caption(
            f"Audit Run ID: **{lineage['run_id']}** | "
            f"SHA-256 Fingerprint: `{sha_short}...`"
        )

        col_l1, col_l2 = st.columns(2)
        with col_l1:
            st.download_button(
                "📜 Download Governance Lineage Manifest (JSON)",
                json.dumps(lineage, indent=2).encode("utf-8"),
                f"lineage_{uploaded_file.name.split('.')[0]}.json",
                "application/json",
            )
        with col_l2:
            if st.button("🗄️ Save Run & Cleaned Table to SQL Warehouse"):
                df_to_save = locals().get("clean_df", None)
                ok, db_msg = save_audit_run(
                    lineage,
                    clean_df=df_to_save,
                    errors=errors,
                    db_url=db_url_input,
                )
                if ok:
                    st.success(db_msg)
                else:
                    st.error(db_msg)

        history_df = fetch_audit_history(db_url=db_url_input, limit=25)
        if not history_df.empty:
            with st.expander("📊 Historical Audit Runs & Quality Trend (SQL Warehouse)", expanded=True):
                st.dataframe(history_df, width="stretch")
                if len(history_df) >= 2:
                    trend_df = history_df.sort_values("timestamp_utc").set_index("timestamp_utc")
                    st.line_chart(trend_df["quality_score_pct"])

        # AI Watcher Executive Briefing & Automated Alerting
        st.divider()
        st.subheader("🤖 AI Watcher Executive Briefing")
        safe_errors = sanitize_errors_for_ai(errors)
        briefing = generate_ai_summary(
            uploaded_file.name,
            total_rows,
            accuracy,
            len(safe_errors),
            groq_key,
        )
        st.info(briefing)

        if accuracy < alert_threshold:
            st.warning(
                f"⚠️ Quality / Recall ({accuracy:.1f}%) fell below target threshold ({alert_threshold}%)."
            )
            if sender_email and app_password and recipient_email:
                sent, msg = send_alert_email(
                    sender_email,
                    app_password,
                    recipient_email,
                    uploaded_file.name,
                    accuracy,
                    briefing,
                )
                if sent:
                    st.success(f"📧 Alert email & audit report sent to {recipient_email}!")
                else:
                    st.error(f"Email failed: {msg}")
            else:
                st.error(
                    "Please enter Sender Gmail, App Password, and Recipient Email in the sidebar to send automatic alerts."
                )