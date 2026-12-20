import json
import os
import time
import numpy as np
import pandas as pd

os.makedirs("benchmark", exist_ok=True)
csv_path = "benchmark/enterprise_20m_under_2gb.csv"
manifest_path = "benchmark/ground_truth_20m_manifest.json"

rng = np.random.default_rng(42)
total_rows = 20_000_000
chunk_size = 1_000_000
chunks = total_rows // chunk_size

cities = np.array(["Pune", "Mumbai", "Delhi", "Blr", "Hyd"])
operators = np.array(["Aarav", "Priya", "Rohan", "Sneha"])
stages = np.array(["Stage I", "Stage II", "Stage III"])
biomarkers = np.array(["Positive", "Inconclusive"])

truth = {
    "target_rows": total_rows,
    "actual_rows_written": 0,
    "missing_cells": 0,
    "city_typos": 0,
    "invalid_phones": 0,
    "invalid_emails": 0,
    "statistical_outliers": 0,
    "clinical_contradictions": 0,
    "duplicate_rows": 0,
}

start_time = time.time()

for c in range(chunks):
    start_id = c * chunk_size + 1
    ids = np.arange(start_id, start_id + chunk_size)

    df = pd.DataFrame({
        "ID": [f"P{i}" for i in ids],
        "City": rng.choice(cities, size=chunk_size),
        "Operator": rng.choice(operators, size=chunk_size),
        "Phone": "+91" + rng.integers(7000000000, 9999999999, size=chunk_size).astype(str),
        "Email": [f"u{i}@a.in" for i in ids],
        "Amount": np.round(rng.normal(4200, 800, size=chunk_size), 1),
        "Stage": rng.choice(stages, size=chunk_size),
        "Biomarker": rng.choice(biomarkers, size=chunk_size),
        "Label": rng.choice([0, 1], size=chunk_size, p=[0.93, 0.07]),
    })

    # Inject 60 controlled errors per 1M-row chunk (1,400 total errors across 20M rows)
    df.loc[0:9, "City"] = "Puen"                     # 10 spelling typos
    df.loc[10:19, "Phone"] = "9823-BAD"              # 10 invalid phones
    df.loc[20:29, "Email"] = "bad-email.com"         # 10 invalid emails
    df.loc[30:39, "Amount"] = 950000.0               # 10 statistical outliers
    df.loc[40:49, "City"] = np.nan                   # 10 missing values
    df.loc[50:59, "Stage"] = "Stage IV"              # 10 clinical contradictions
    df.loc[50:59, "Biomarker"] = "Negative"

    # Replace last 10 rows with exact duplicates so row count stays exactly 20,000,000
    df.iloc[-10:] = df.iloc[60:70].values

    truth["city_typos"] += 10
    truth["invalid_phones"] += 10
    truth["invalid_emails"] += 10
    truth["statistical_outliers"] += 10
    truth["missing_cells"] += 10
    truth["clinical_contradictions"] += 10
    truth["duplicate_rows"] += 10
    truth["actual_rows_written"] += len(df)

    df.to_csv(csv_path, mode="w" if c == 0 else "a", header=(c == 0), index=False)
    elapsed = time.time() - start_time
    print(f"Chunk {c + 1}/{chunks} written ({truth['actual_rows_written']:,} rows) — {elapsed:.1f}s")

size_gb = os.path.getsize(csv_path) / (1024 ** 3)
size_mb = os.path.getsize(csv_path) / (1024 ** 2)
truth["file_size_gb"] = round(size_gb, 3)
truth["file_size_mb"] = round(size_mb, 1)

with open(manifest_path, "w", encoding="utf-8") as f:
    json.dump(truth, f, indent=2)

print(f"\nCompleted! Exact Rows: {truth['actual_rows_written']:,} | Size: {size_gb:.2f} GB ({size_mb:.1f} MB)")