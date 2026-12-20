import json
import os
import docx
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

os.makedirs("company_test_suite", exist_ok=True)
rng = np.random.default_rng(42)

# 1. STRUCTURED BIG DATA: 500,000-Row E-Commerce Orders CSV (~35 MB)
n = 500_000
cities = rng.choice(
    ["Pune", "Mumbai", "Bengaluru", "Delhi", "Hyderabad"],
    size=n,
    p=[0.30, 0.25, 0.20, 0.15, 0.10],
)
operators = rng.choice(["Aarav", "Priya", "Rohan", "Sneha"], size=n)
amounts = np.round(rng.normal(2500, 600, size=n), 2)
phones = rng.integers(7000000000, 9999999999, size=n).astype(str)

# Inject realistic company anomalies
cities[10:25] = "Puen"  # City typo -> auto-fixes to Pune
cities[50:60] = "Mumbay"  # City typo -> auto-fixes to Mumbai
amounts[100:115] = 95000.0  # Revenue spikes (IQR outliers)
phones[200:220] = "98230-INVALID"  # Corrupted phone numbers

df = pd.DataFrame({
    "Order_ID": [f"ORD{100000 + i}" for i in range(n)],
    "City": cities,
    "Operator": operators,
    "Order_Amount": amounts,
    "Customer_Phone": phones,
})
df.iloc[300] = np.nan  # Blank row
df = pd.concat([df, df.iloc[:15]], ignore_index=True)  # 15 duplicate rows
df.to_csv("company_test_suite/enterprise_orders_5lakh.csv", index=False)

# 2. SEMI-STRUCTURED DATA: 10,000-Record API Event Logs (.json)
api_logs = []
for i in range(1, 10_001):
    record = {
        "event_id": f"EVT-{i}",
        "branch": "Puen" if i % 250 == 0 else "Pune",
        "revenue": 88000 if i % 500 == 0 else int(rng.integers(500, 4000)),
        "meta": {"source": "MobileApp", "region": "West"},
    }
    if i % 400 != 0:  # Inject schema drift (missing 'payment_mode' key)
        record["payment_mode"] = "UPI"
    api_logs.append(record)

with open(
    "company_test_suite/api_transactions_10k.json", "w", encoding="utf-8"
) as f:
    json.dump(api_logs, f, indent=2)

# 3. UNSTRUCTURED DOCUMENT: Quarterly Audit Memo (.docx)
doc = docx.Document()
doc.add_heading("Q4 Enterprise Operations & Revenue Report", level=1)
doc.add_paragraph(
    "Regional sales across Pune and Mumbai grew steadily this quarter."
)
doc.add_paragraph(
    "However, sevral customr invoices had missng tax calculations and delayed dispatch."
)
doc.add_paragraph(
    "Finance teams must revw all high-value transctions before final board submission."
)
doc.save("company_test_suite/quarterly_audit_memo.docx")

# 4. UNSTRUCTURED IMAGE: Scanned Invoice with Blur + OCR Text (.png)
img = Image.new("RGB", (700, 260), color=(255, 255, 255))
draw = ImageDraw.Draw(img)
draw.text((30, 40), "INVOICE #9042 - ACME ENTERPRISES", fill=(0, 0, 0))
draw.text(
    (30, 100), "Status: Paymnt Pendng for Custmer Account", fill=(0, 0, 0)
)
draw.text((30, 160), "Total Due: INR 48,500", fill=(0, 0, 0))
blurry_img = img.filter(ImageFilter.GaussianBlur(radius=2.2))
blurry_img.save("company_test_suite/scanned_invoice_blurry.png")

print(
    "✅ Created all 4 enterprise test datasets inside 'company_test_suite/'!"
)