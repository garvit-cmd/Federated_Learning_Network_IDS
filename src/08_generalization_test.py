import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("Loading cleaned TON_IoT dataset...")

df = pd.read_csv(
    "dataset/train_test_network_clean.csv"
)

print("Dataset loaded successfully!")
print("Rows:", len(df))
print("Columns:", len(df.columns))


# ============================================================
# 2. CORE BEHAVIORAL FEATURES
# ============================================================

features = [
    "proto",
    "service",
    "duration",
    "src_bytes",
    "dst_bytes",
    "conn_state",
    "missed_bytes",
    "src_pkts",
    "src_ip_bytes",
    "dst_pkts",
    "dst_ip_bytes",
    "dns_qclass",
    "dns_qtype",
    "dns_rcode",
    "dns_AA",
    "dns_RD",
    "dns_RA",
    "dns_rejected",
]


# ============================================================
# 3. PREPARE DATA
# ============================================================

X = df[features].copy()

y = df["label"].copy()

attack_type = df["type"].copy()


# ============================================================
# 4. FIND ATTACK TYPES
# ============================================================

attack_types = sorted(
    attack_type[
        attack_type != "normal"
    ].unique()
)

print("\n========== ATTACK TYPES ==========")

for attack in attack_types:

    count = (
        attack_type == attack
    ).sum()

    print(
        f"{attack}: {count}"
    )


# ============================================================
# 5. RESULTS STORAGE
# ============================================================

results = []


# ============================================================
# 6. TEST EACH ATTACK TYPE AS UNSEEN
# ============================================================

for held_out_attack in attack_types:

    print("\n")
    print("=" * 70)

    print(
        f"HOLDING OUT ATTACK TYPE: "
        f"{held_out_attack.upper()}"
    )

    print("=" * 70)


    # ========================================================
    # 6.1 CREATE MASKS
    # ========================================================

    normal_mask = (
        attack_type == "normal"
    )

    held_out_mask = (
        attack_type == held_out_attack
    )

    other_attack_mask = (
        (attack_type != "normal")
        &
        (attack_type != held_out_attack)
    )


    # ========================================================
    # 6.2 GET NORMAL DATA
    # ========================================================

    X_normal = X[
        normal_mask
    ].copy()

    y_normal = y[
        normal_mask
    ].copy()


    # ========================================================
    # 6.3 SPLIT NORMAL DATA
    # ========================================================

    (
        X_normal_train,
        X_normal_test,
        y_normal_train,
        y_normal_test,
    ) = train_test_split(
        X_normal,
        y_normal,
        test_size=0.20,
        random_state=42,
    )


    # ========================================================
    # 6.4 GET OTHER ATTACK DATA
    # ========================================================

    X_other_attacks = X[
        other_attack_mask
    ].copy()


    # ========================================================
    # 6.5 GET HELD-OUT ATTACK DATA
    # ========================================================

    X_held_attack = X[
        held_out_mask
    ].copy()

    y_held_attack = y[
        held_out_mask
    ].copy()


    # ========================================================
    # 6.6 BUILD TRAINING DATA
    # ========================================================

    X_train = pd.concat(
        [
            X_normal_train,
            X_other_attacks,
        ],
        axis=0,
    )

    y_train = pd.concat(
        [
            y_normal_train,

            # IMPORTANT:
            # Directly select labels using the mask.
            # No y_other_attacks variable is required.
            y[other_attack_mask],
        ],
        axis=0,
    )


    # ========================================================
    # 6.7 BUILD TESTING DATA
    # ========================================================

    X_test = pd.concat(
        [
            X_normal_test,
            X_held_attack,
        ],
        axis=0,
    )

    y_test = pd.concat(
        [
            y_normal_test,
            y_held_attack,
        ],
        axis=0,
    )


    # ========================================================
    # 6.8 SHUFFLE TRAINING DATA
    # ========================================================

    train_order = X_train.sample(
        frac=1,
        random_state=42
    ).index

    X_train = X_train.loc[
        train_order
    ]

    y_train = y_train.loc[
        train_order
    ]


    # ========================================================
    # 6.9 SHUFFLE TESTING DATA
    # ========================================================

    test_order = X_test.sample(
        frac=1,
        random_state=42
    ).index

    X_test = X_test.loc[
        test_order
    ]

    y_test = y_test.loc[
        test_order
    ]


    # ========================================================
    # 7. DISPLAY DATASET SIZES
    # ========================================================

    print(
        "Training samples:",
        len(X_train)
    )

    print(
        "Testing samples:",
        len(X_test)
    )

    print(
        "Held-out attack samples:",
        len(X_held_attack)
    )


    # ========================================================
    # 8. IDENTIFY FEATURE TYPES
    # ========================================================

    categorical_features = (
        X_train
        .select_dtypes(
            include=["object", "string"]
        )
        .columns
        .tolist()
    )

    numerical_features = (
        X_train
        .select_dtypes(
            exclude=["object", "string"]
        )
        .columns
        .tolist()
    )


    # ========================================================
    # 9. PREPROCESSING
    # ========================================================

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",

                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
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


    print(
        "Fitting preprocessing..."
    )


    # ========================================================
    # 10. FIT ONLY ON TRAINING DATA
    # ========================================================

    X_train_processed = (
        preprocessor.fit_transform(
            X_train
        )
    )


    # ========================================================
    # 11. TRANSFORM TEST DATA
    # ========================================================

    X_test_processed = (
        preprocessor.transform(
            X_test
        )
    )


    print(
        "Processed feature count:",
        X_train_processed.shape[1]
    )


    # ========================================================
    # 12. RANDOM FOREST
    # ========================================================

    print(
        "Training Random Forest..."
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )


    # ========================================================
    # 13. TRAIN
    # ========================================================

    model.fit(
        X_train_processed,
        y_train
    )


    # ========================================================
    # 14. PREDICT
    # ========================================================

    print(
        "Generating predictions..."
    )

    y_pred = model.predict(
        X_test_processed
    )


    # ========================================================
    # 15. OVERALL METRICS
    # ========================================================

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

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


    # ========================================================
    # 16. HELD-OUT ATTACK METRICS
    # ========================================================

    held_out_positions = (
        y_test.index.isin(
            y_held_attack.index
        )
    )


    held_out_true = y_test[
        held_out_positions
    ]


    held_out_pred = y_pred[
        held_out_positions
    ]


    held_out_recall = recall_score(
        held_out_true,
        held_out_pred,
        zero_division=0
    )


    held_out_f1 = f1_score(
        held_out_true,
        held_out_pred,
        zero_division=0
    )


    # ========================================================
    # 17. DISPLAY RESULTS
    # ========================================================

    print("\nRESULTS")

    print(
        f"Overall Accuracy : {accuracy:.4f}"
    )

    print(
        f"Overall Precision: {precision:.4f}"
    )

    print(
        f"Overall Recall   : {recall:.4f}"
    )

    print(
        f"Overall F1       : {f1:.4f}"
    )

    print(
        f"Held-out Attack Recall: "
        f"{held_out_recall:.4f}"
    )

    print(
        f"Held-out Attack F1: "
        f"{held_out_f1:.4f}"
    )


    # ========================================================
    # 18. SAVE EXPERIMENT RESULT
    # ========================================================

    results.append(
        {
            "Held_Out_Attack":
                held_out_attack,

            "Training_Samples":
                len(X_train),

            "Testing_Samples":
                len(X_test),

            "Held_Out_Attack_Samples":
                len(X_held_attack),

            "Processed_Features":
                X_train_processed.shape[1],

            "Accuracy":
                accuracy,

            "Precision":
                precision,

            "Recall":
                recall,

            "F1":
                f1,

            "Held_Out_Attack_Recall":
                held_out_recall,

            "Held_Out_Attack_F1":
                held_out_f1,
        }
    )


# ============================================================
# 19. FINAL RESULTS
# ============================================================

results_df = pd.DataFrame(
    results
)


print("\n")
print("=" * 80)

print(
    "UNSEEN ATTACK GENERALIZATION RESULTS"
)

print("=" * 80)


print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 20. SAVE RESULTS
# ============================================================

results_df.to_csv(
    "results/generalization_results.csv",
    index=False
)


print("\nResults saved to:")

print(
    "results/generalization_results.csv"
)