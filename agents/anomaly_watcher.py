from email.message import EmailMessage
import json
import smtplib
import urllib.request


def generate_ai_summary(
    filename: str,
    total_rows: int,
    accuracy: float,
    issue_count: int,
    sample_errors: list,
    groq_api_key: str = "",
) -> str:
    """Generates a plain-English business briefing from detected anomalies."""
    top_issues = (
        "\n".join(
            [
                f"- {e.get('Location', 'Row')}: {e.get('Issue', '')}"
                for e in sample_errors[:8]
            ]
        )
        or "No anomalies detected."
    )

    if not groq_api_key.strip():
        status = (
            "healthy and ready for reporting"
            if accuracy >= 95
            else "showing significant data quality issues that need review"
        )
        return (
            f"**Automated Briefing for `{filename}`:** Out of **{total_rows:,} records**, "
            f"overall accuracy is **{accuracy:.1f}%** with **{issue_count:,} flagged issues**. "
            f"The dataset is {status}.\n\n"
            f"**Top Findings:**\n{top_issues}"
        )

    prompt = (
        "You are a senior data analyst writing a 3-sentence executive alert for a business manager.\n"
        f"File: {filename} | Total Records: {total_rows:,} | Accuracy: {accuracy:.1f}% | Total Issues: {issue_count:,}\n"
        f"Sample Anomalies:\n{top_issues}\n\n"
        "Summarize what looks wrong, whether it impacts business reporting, and what action to take next. Keep it crisp and plain-English."
    )

    req = urllib.request.Request(
        "https://" + "api.groq." + "com/openai/v1/chat/completions",
        data=json.dumps(
            {
                "model": "llama-3.1-8b-instant",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
            }
        ).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {groq_api_key.strip()}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return result["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"⚠️ AI API call failed ({e}). Standard summary: {issue_count:,} issues found ({accuracy:.1f}% accuracy)."


def send_alert_email(
    sender_email: str,
    app_password: str,
    recipient_email: str,
    subject: str,
    body: str,
    audit_csv_bytes: bytes = None,
):
    """Sends an automated email alert with the anomaly summary and optional CSV report."""
    msg = EmailMessage()
    msg["From"] = sender_email
    msg["To"] = recipient_email
    msg["Subject"] = subject
    msg.set_content(str(body))

    if audit_csv_bytes:
            if isinstance(audit_csv_bytes, str):
                audit_csv_bytes = audit_csv_bytes.encode("utf-8")
            msg.add_attachment(
                audit_csv_bytes,
                maintype="text",
                subtype="csv",
                filename="error_audit_report.csv",
            )

    clean_password = app_password.replace(" ", "").strip()
    with smtplib.SMTP("smtp." + "gmail.com", 587, timeout=20) as smtp:
        smtp.ehlo()
        smtp.starttls()
        smtp.ehlo()
        smtp.login(sender_email.strip(), clean_password)
        smtp.send_message(msg)   
        return True, f"Alert email sent to {recipient_email}!"
