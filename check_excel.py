import pandas as pd
from rapidfuzz import process

df = pd.read_excel("test_entries.xlsx")
errors = []

valid_cities = ["Pune", "Mumbai", "Nagpur", "Nashik", "Delhi"]

Q1 = df["Amount"].quantile(0.25)
Q3 = df["Amount"].quantile(0.75)
IQR = Q3 - Q1
upper_limit = Q3 + 1.5 * IQR
lower_limit = Q1 - 1.5 * IQR

for index, row in df.iterrows():
    excel_row = index + 2
    operator = row["Operator"]

    if pd.isna(row["Customer_Name"]):
        errors.append(f"Row {excel_row} ({operator}): Missing Customer Name")

    phone = str(row["Phone"]).strip()
    if not (phone.isdigit() and len(phone) == 10):
        errors.append(f"Row {excel_row} ({operator}): Invalid Phone '{phone}'")

    city = str(row["City"]).strip()
    if city not in valid_cities:
        best_match, score, _ = process.extractOne(city, valid_cities)
        if score >= 70:
            errors.append(f"Row {excel_row} ({operator}): Spelling typo in City '{city}' -> Did you mean '{best_match}'?")
        else:
            errors.append(f"Row {excel_row} ({operator}): Unknown City '{city}'")

    amount = row["Amount"]
    if amount > upper_limit or amount < lower_limit:
        errors.append(f"Row {excel_row} ({operator}): Unusual Amount '{amount}' (Possible typing slip)")

duplicates = df[df.duplicated()]
for index, row in duplicates.iterrows():
    excel_row = index + 2
    errors.append(f"Row {excel_row} ({row['Operator']}): Duplicate entry for {row['Customer_Name']}")

print("\n--- DATA ACCURACY DETECTOR REPORT ---")
for err in errors:
    print("❌", err)

accuracy = ((len(df) - len(errors)) / len(df)) * 100
print(f"\nOverall File Accuracy: {accuracy:.1f}%")