import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
)


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("Loading cleaned TON_IoT dataset...")

df = pd.read_csv(
    "dataset/train_test_network_clean.csv"
)

print("Dataset loaded successfully!")

print(
    "Rows:",
    len(df)
)

print(
    "Columns:",
    len(df.columns)
)


# ============================================================
# 2. FEATURES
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
# 4. ATTACK TYPES WE WANT TO INVESTIGATE
# ============================================================

attacks_to_analyze = [
    "backdoor",
    "scanning",
    "ransomware",
    "ddos",
    "dos",
    "mitm",
    "xss",
    "injection",
    "password",
]


# ============================================================
# 5. STORAGE
# ============================================================

results = []

feature_profiles = []


# ============================================================
# 6. RUN ANALYSIS FOR EACH HELD-OUT ATTACK
# ============================================================

for held_out_attack in attacks_to_analyze:

    print("\n")
    print("=" * 75)

    print(
        f"ANALYZING: {held_out_attack.upper()}"
    )

    print("=" * 75)


    # ========================================================
    # CREATE MASKS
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
    # NORMAL DATA
    # ========================================================

    X_normal = X[
        normal_mask
    ].copy()

    y_normal = y[
        normal_mask
    ].copy()


    # ========================================================
    # SPLIT NORMAL DATA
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
    # OTHER ATTACKS
    # ========================================================

    X_other_attacks = X[
        other_attack_mask
    ].copy()


    y_other_attacks = y[
        other_attack_mask
    ].copy()


    # ========================================================
    # HELD-OUT ATTACK
    # ========================================================

    X_held_attack = X[
        held_out_mask
    ].copy()

    y_held_attack = y[
        held_out_mask
    ].copy()


    # ========================================================
    # TRAINING DATA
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
            y_other_attacks,
        ],
        axis=0,
    )


    # ========================================================
    # TESTING DATA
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
    # SHUFFLE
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
    # FEATURE TYPES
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
    # PREPROCESSOR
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


    # ========================================================
    # FIT / TRANSFORM
    # ========================================================

    X_train_processed = (
        preprocessor.fit_transform(
            X_train
        )
    )

    X_test_processed = (
        preprocessor.transform(
            X_test
        )
    )


    # ========================================================
    # MODEL
    # ========================================================

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )


    model.fit(
        X_train_processed,
        y_train
    )


    # ========================================================
    # PREDICTIONS
    # ========================================================

    y_pred = model.predict(
        X_test_processed
    )


    # ========================================================
    # HELD-OUT ATTACK PREDICTIONS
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


    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    cm = confusion_matrix(
        held_out_true,
        held_out_pred,
        labels=[0, 1]
    )


    tn = cm[0, 0]
    fp = cm[0, 1]
    fn = cm[1, 0]
    tp = cm[1, 1]


    total_attack = (
        fn + tp
    )


    attack_recall = (
        tp / total_attack
        if total_attack > 0
        else 0
    )


    missed_percentage = (
        fn / total_attack * 100
        if total_attack > 0
        else 0
    )


    # ========================================================
    # DISPLAY ERROR INFORMATION
    # ========================================================

    print(
        "\nHeld-out attack records:",
        total_attack
    )

    print(
        "Correctly detected:",
        tp
    )

    print(
        "Missed attacks:",
        fn
    )

    print(
        f"Attack recall: "
        f"{attack_recall:.4f}"
    )

    print(
        f"Missed attack percentage: "
        f"{missed_percentage:.2f}%"
    )


    print("\nConfusion Matrix:")

    print(cm)


    # ========================================================
    # STORE RESULTS
    # ========================================================

    results.append(
        {
            "Attack": held_out_attack,
            "Attack_Records": total_attack,
            "Detected_Attacks": tp,
            "Missed_Attacks": fn,
            "Attack_Recall": attack_recall,
            "Missed_Percentage": missed_percentage,
        }
    )


    # ========================================================
    # FEATURE PROFILE
    # ========================================================

    numerical_for_profile = [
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
    ]


    # --------------------------------------------------------
    # Attack averages
    # --------------------------------------------------------

    attack_profile = (
        X_held_attack[
            numerical_for_profile
        ]
        .mean()
    )


    # --------------------------------------------------------
    # Normal averages
    # --------------------------------------------------------

    normal_profile = (
        X_normal[
            numerical_for_profile
        ]
        .mean()
    )


    # --------------------------------------------------------
    # Store feature comparisons
    # --------------------------------------------------------

    for feature in numerical_for_profile:

        feature_profiles.append(
            {
                "Attack":
                    held_out_attack,

                "Feature":
                    feature,

                "Normal_Mean":
                    normal_profile[
                        feature
                    ],

                "Attack_Mean":
                    attack_profile[
                        feature
                    ],
            }
        )


# ============================================================
# 7. FINAL ERROR SUMMARY
# ============================================================

results_df = pd.DataFrame(
    results
)


print("\n")
print("=" * 80)

print(
    "ATTACK ERROR ANALYSIS SUMMARY"
)

print("=" * 80)


print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 8. SORT BY MISSED ATTACKS
# ============================================================

print("\n")
print("=" * 80)

print(
    "ATTACKS SORTED BY MISSED PERCENTAGE"
)

print("=" * 80)


sorted_results = (
    results_df
    .sort_values(
        "Missed_Percentage",
        ascending=False
    )
)


print(
    sorted_results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 9. FEATURE PROFILES
# ============================================================

profiles_df = pd.DataFrame(
    feature_profiles
)


profiles_df.to_csv(
    "results/attack_feature_profiles.csv",
    index=False
)


# ============================================================
# 10. SAVE ERROR RESULTS
# ============================================================

results_df.to_csv(
    "results/attack_error_analysis.csv",
    index=False
)


print("\n")
print("Analysis completed.")

print(
    "Error results saved to:"
)

print(
    "results/attack_error_analysis.csv"
)

print(
    "Feature profiles saved to:"
)

print(
    "results/attack_feature_profiles.csv"
)