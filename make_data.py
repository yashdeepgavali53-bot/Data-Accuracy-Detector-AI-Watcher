import pandas as pd

data = {
    "Operator": ["Amit", "Sneha", "Amit", "Rahul", "Sneha", "Amit"],
    "Customer_Name": ["Rohan Patil", "Priya Joshi", "Rohan Patil", None, "Karan Deshmukh", "Neha Kulkarni"],
    "City": ["Pune", "Puen", "Pune", "Mumbai", "Mumbay", "Pune"],
    "Phone": ["9876543210", "987654321", "9876543210", "9123456789", "9988776655", "abc1234567"],
    "Amount": [1500, 2200, 1500, 1800, 250000, 1900]
}

df = pd.DataFrame(data)
df.to_excel("test_entries.xlsx", index=False)
print("Done! test_entries.xlsx has been created.")