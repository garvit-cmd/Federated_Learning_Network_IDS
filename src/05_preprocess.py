import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


# -------------------------------------------------
# 1. Load the train/test datasets
# -------------------------------------------------

train_path = "dataset/ids_train.csv"
test_path = "dataset/ids_test.csv"

print("Loading training dataset...")
train_df = pd.read_csv(train_path)

print("Loading testing dataset...")
test_df = pd.read_csv(test_path)

print("Datasets loaded successfully!")


# -------------------------------------------------
# 2. Separate features and target
# -------------------------------------------------

X_train = train_df.drop(columns=["label"])
y_train = train_df["label"]

X_test = test_df.drop(columns=["label"])
y_test = test_df["label"]


# -------------------------------------------------
# 3. Identify categorical and numerical features
# -------------------------------------------------

categorical_features = [
    "proto",
    "service",
    "conn_state",
    "dns_AA",
    "dns_RD",
    "dns_RA",
    "dns_rejected",
    "http_method",
]

numerical_features = [
    "src_port",
    "dst_port",
    "duration",
    "src_bytes",
    "dst_bytes",
    "missed_bytes",
    "src_pkts",
    "src_ip_bytes",
    "dst_pkts",
    "dst_ip_bytes",
    "dns_qclass",
    "dns_qtype",
    "dns_rcode",
    "http_request_body_len",
    "http_response_body_len",
    "http_status_code",
]


# -------------------------------------------------
# 4. Create preprocessing pipeline
# -------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_features,
        ),
        (
            "numerical",
            "passthrough",
            numerical_features,
        ),
    ]
)


# -------------------------------------------------
# 5. FIT ONLY on training data
# -------------------------------------------------

print("\nFitting preprocessing pipeline on training data...")

X_train_processed = preprocessor.fit_transform(X_train)


# -------------------------------------------------
# 6. Transform test data
# -------------------------------------------------

print("Transforming testing data...")

X_test_processed = preprocessor.transform(X_test)


# -------------------------------------------------
# 7. Check resulting shapes
# -------------------------------------------------

print("\n========== PREPROCESSING RESULTS ==========")

print("Original training features:", X_train.shape[1])
print("Original testing features:", X_test.shape[1])

print("Processed training features:", X_train_processed.shape[1])
print("Processed testing features:", X_test_processed.shape[1])

print("Training samples:", X_train_processed.shape[0])
print("Testing samples:", X_test_processed.shape[0])


# -------------------------------------------------
# 8. Check target shapes
# -------------------------------------------------

print("\nTraining target samples:", len(y_train))
print("Testing target samples:", len(y_test))


# -------------------------------------------------
# 9. Save processed datasets
# -------------------------------------------------

processed_train = pd.DataFrame(X_train_processed)
processed_train["label"] = y_train.to_numpy()

processed_test = pd.DataFrame(X_test_processed)
processed_test["label"] = y_test.to_numpy()


processed_train.to_csv(
    "dataset/ids_train_processed.csv",
    index=False
)

processed_test.to_csv(
    "dataset/ids_test_processed.csv",
    index=False
)


print("\nProcessed datasets saved successfully!")

print("dataset/ids_train_processed.csv")
print("dataset/ids_test_processed.csv")