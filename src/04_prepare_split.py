import pandas as pd

from sklearn.model_selection import train_test_split


# -------------------------------------------------
# 1. Load cleaned dataset
# -------------------------------------------------

file_path = "dataset/train_test_network_clean.csv"

print("Loading cleaned TON_IoT dataset...")

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Rows:", len(df))
print("Columns:", len(df.columns))


# -------------------------------------------------
# 2. Separate features and target
# -------------------------------------------------

# We are doing binary intrusion detection first:
#
# label = 0 -> Normal
# label = 1 -> Attack

X = df.drop(columns=["label", "type"])
y = df["label"]


print("\n========== TARGET DISTRIBUTION ==========")

print(y.value_counts())

print("\nTarget percentages:")
print((y.value_counts(normalize=True) * 100).round(2))


# -------------------------------------------------
# 3. First remove the fields we decided not to use
# -------------------------------------------------

features_to_remove = [
    "src_ip",
    "dst_ip",

    "dns_query",

    "ssl_version",
    "ssl_cipher",
    "ssl_resumed",
    "ssl_established",
    "ssl_subject",
    "ssl_issuer",

    "http_trans_depth",
    "http_uri",
    "http_version",
    "http_user_agent",
    "http_orig_mime_types",
    "http_resp_mime_types",

    "weird_name",
    "weird_addl",
    "weird_notice",
]

X = X.drop(columns=features_to_remove)


print("\n========== FEATURES AFTER INITIAL FILTER ==========")

print("Number of features:", len(X.columns))

for i, column in enumerate(X.columns, start=1):
    print(f"{i}. {column}")


# -------------------------------------------------
# 4. Create train/test split
# -------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# -------------------------------------------------
# 5. Check the split
# -------------------------------------------------

print("\n========== SPLIT RESULTS ==========")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())


print("\nTraining percentages:")
print(
    (y_train.value_counts(normalize=True) * 100)
    .round(2)
)

print("\nTesting percentages:")
print(
    (y_test.value_counts(normalize=True) * 100)
    .round(2)
)


# -------------------------------------------------
# 6. Save the split datasets
# -------------------------------------------------

train_data = X_train.copy()
train_data["label"] = y_train

test_data = X_test.copy()
test_data["label"] = y_test


train_data.to_csv(
    "dataset/ids_train.csv",
    index=False
)

test_data.to_csv(
    "dataset/ids_test.csv",
    index=False
)


print("\n========== COMPLETE ==========")

print("Training dataset saved:")
print("dataset/ids_train.csv")

print("\nTesting dataset saved:")
print("dataset/ids_test.csv")