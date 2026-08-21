import pandas as pd

# Load the cleaned TON_IoT dataset
file_path = "dataset/train_test_network_clean.csv"

print("Loading cleaned TON_IoT dataset...")
df = pd.read_csv(file_path)

print("\nDataset loaded successfully!")
print("Rows:", len(df))
print("Columns:", len(df.columns))


# -------------------------------------------------
# 1. Show all column names
# -------------------------------------------------

print("\n========== COLUMN NAMES ==========")

for i, column in enumerate(df.columns, start=1):
    print(f"{i}. {column}")


# -------------------------------------------------
# 2. Show data types
# -------------------------------------------------

print("\n========== DATA TYPES ==========")

print(df.dtypes)


# -------------------------------------------------
# 3. Count missing values
# -------------------------------------------------

print("\n========== MISSING VALUES ==========")

missing = df.isnull().sum()

print(missing[missing > 0])

if missing.sum() == 0:
    print("No missing values found.")


# -------------------------------------------------
# 4. Count '-' values in each column
# -------------------------------------------------

print("\n========== '-' VALUES ==========")

dash_counts = (df == "-").sum()

for column in df.columns:
    if dash_counts[column] > 0:
        percentage = (dash_counts[column] / len(df)) * 100
        print(
            f"{column}: "
            f"{dash_counts[column]} "
            f"({percentage:.2f}%)"
        )


# -------------------------------------------------
# 5. Number of unique values
# -------------------------------------------------

print("\n========== UNIQUE VALUES ==========")

for column in df.columns:
    print(f"{column}: {df[column].nunique()}")


# -------------------------------------------------
# 6. Binary target distribution
# -------------------------------------------------

print("\n========== LABEL DISTRIBUTION ==========")

print(df["label"].value_counts())


# -------------------------------------------------
# 7. Attack-type distribution
# -------------------------------------------------

print("\n========== TYPE DISTRIBUTION ==========")

print(df["type"].value_counts())