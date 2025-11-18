import pandas as pd
import os

csv_path = None
for f in os.listdir("data"):
    if f.lower().endswith(".csv"):
        csv_path = os.path.join("data", f)
        break
assert csv_path, "Put your CSV into the data/ folder"

df = pd.read_csv(csv_path)
print("File:", csv_path)
print("Shape:", df.shape)
print("\nColumns:\n", df.columns.tolist())
print("\nHead:")
print(df.head(5))
print("\nInfo:")
print(df.info())
print("\nMissing per column:")
print(df.isna().sum())
print("\nSample target value counts (common names: status, success, outcome):")
for possible in ['status','success','outcome','is_success','label']:
    if possible in df.columns:
        print(possible, df[possible].value_counts())
