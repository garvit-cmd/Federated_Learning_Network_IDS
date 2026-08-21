import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


# =================================================
# 1. Load the SAME train/test split
# =================================================

print("Loading training and testing data...")

train_df = pd.read_csv("dataset/ids_train.csv")
test_df = pd.read_csv("dataset/ids_test.csv")

X_train_full = train_df.drop(columns=["label"])
y_train = train_df["label"]

X_test_full = test_df.drop(columns=["label"])
y_test = test_df["label"]

print("Data loaded.")
print("Training samples:", len(X_train_full))
print("Testing samples:", len(X_test_full))


# =================================================
# 2. Features that were already excluded
# =================================================

initial_removed = [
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


# =================================================
# 3. Define the three experiments
# =================================================

experiments = {

    "Full": [],

    "No_Ports": [
        "src_port",
        "dst_port",
    ],

    "Core_Behavioral": [
        "src_port",
        "dst_port",
        "http_method",
        "http_request_body_len",
        "http_response_body_len",
        "http_status_code",
    ],
}


# =================================================
# 4. Function to run one experiment
# =================================================

def run_experiment(name, additional_removed):

    print("\n")
    print("=" * 60)
    print(f"RUNNING EXPERIMENT: {name}")
    print("=" * 60)

    # ---------------------------------------------
    # Remove features
    # ---------------------------------------------

    columns_to_remove = initial_removed + additional_removed

    X_train = X_train_full.drop(
        columns=columns_to_remove,
        errors="ignore"
    )

    X_test = X_test_full.drop(
        columns=columns_to_remove,
        errors="ignore"
    )

    print("Features before encoding:", len(X_train.columns))

    # ---------------------------------------------
    # Identify feature types
    # ---------------------------------------------

    categorical_features = X_train.select_dtypes(
        include=["object", "string"]
    ).columns.tolist()

    numerical_features = X_train.select_dtypes(
        exclude=["object", "string"]
    ).columns.tolist()

    print("Categorical features:", len(categorical_features))
    print("Numerical features:", len(numerical_features))

    # ---------------------------------------------
    # Preprocessing
    # ---------------------------------------------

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

    print("Fitting preprocessing...")

    X_train_processed = preprocessor.fit_transform(X_train)

    X_test_processed = preprocessor.transform(X_test)

    print(
        "Processed feature count:",
        X_train_processed.shape[1]
    )

    # ---------------------------------------------
    # Train Random Forest
    # ---------------------------------------------

    print("Training Random Forest...")

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )

    model.fit(X_train_processed, y_train)

    # ---------------------------------------------
    # Predictions
    # ---------------------------------------------

    print("Generating predictions...")

    y_pred = model.predict(X_test_processed)

    # ---------------------------------------------
    # Metrics
    # ---------------------------------------------

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    print("\nResults:")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    return {
        "Experiment": name,
        "Features_Before_Encoding": len(X_train.columns),
        "Features_After_Encoding": X_train_processed.shape[1],
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


# =================================================
# 5. Run all experiments
# =================================================

results = []

for name, removed_features in experiments.items():

    result = run_experiment(
        name,
        removed_features
    )

    results.append(result)


# =================================================
# 6. Compare results
# =================================================

results_df = pd.DataFrame(results)

print("\n")
print("=" * 60)
print("FINAL ABLATION COMPARISON")
print("=" * 60)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# =================================================
# 7. Save results
# =================================================

results_df.to_csv(
    "results/ablation_results.csv",
    index=False
)

print("\nResults saved to:")
print("results/ablation_results.csv")