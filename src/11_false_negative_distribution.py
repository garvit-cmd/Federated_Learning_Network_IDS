import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("Loading cleaned TON_IoT dataset...")

df = pd.read_csv(
    "dataset/train_test_network_clean.csv"
)

print("Dataset loaded successfully!")
print("Rows:", len(df))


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
# 3. DIFFICULT UNSEEN ATTACKS
# ============================================================

difficult_attacks = [
    "password",
    "injection",
    "mitm",
    "xss",
]


# ============================================================
# 4. NUMERICAL FEATURES
# ============================================================

numerical_features = [
    "duration",
    "src_bytes",
    "dst_bytes",
    "missed_bytes",
    "src_pkts",
    "src_ip_bytes",
    "dst_pkts",
    "dst_ip_bytes",
]


# ============================================================
# 5. PREPARE DATA
# ============================================================

X = df[features].copy()

y = df["label"].copy()

attack_type = df["type"].copy()


# ============================================================
# 6. RESULTS STORAGE
# ============================================================

results = []


# ============================================================
# 7. PROCESS EACH DIFFICULT ATTACK
# ============================================================

for held_out_attack in difficult_attacks:

    print("\n")
    print("=" * 80)

    print(
        f"ANALYZING DISTRIBUTION: "
        f"{held_out_attack.upper()}"
    )

    print("=" * 80)


    # ========================================================
    # 7.1 MASKS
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
    # 7.2 NORMAL DATA
    # ========================================================

    X_normal = X[
        normal_mask
    ].copy()

    y_normal = y[
        normal_mask
    ].copy()


    # ========================================================
    # 7.3 SPLIT NORMAL DATA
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
    # 7.4 OTHER ATTACKS
    # ========================================================

    X_other_attacks = X[
        other_attack_mask
    ].copy()

    y_other_attacks = y[
        other_attack_mask
    ].copy()


    # ========================================================
    # 7.5 HELD-OUT ATTACK
    # ========================================================

    X_held_attack = X[
        held_out_mask
    ].copy()

    y_held_attack = y[
        held_out_mask
    ].copy()


    # ========================================================
    # 7.6 BUILD TRAINING DATA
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
    # 7.7 BUILD TEST DATA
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
    # 7.8 SHUFFLE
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
    # 8. FEATURE TYPES
    # ========================================================

    categorical_features = (
        X_train
        .select_dtypes(
            include=["object", "string"]
        )
        .columns
        .tolist()
    )

    numeric_features = (
        X_train
        .select_dtypes(
            exclude=["object", "string"]
        )
        .columns
        .tolist()
    )


    # ========================================================
    # 9. PREPROCESSOR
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
                "numeric",

                "passthrough",

                numeric_features,
            ),
        ]
    )


    # ========================================================
    # 10. PREPROCESS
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
    # 11. TRAIN MODEL
    # ========================================================

    print("Training Random Forest...")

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
    # 12. PREDICT
    # ========================================================

    y_pred = model.predict(
        X_test_processed
    )


    # ========================================================
    # 13. ISOLATE HELD-OUT ATTACKS
    # ========================================================

    held_out_positions = (
        y_test.index.isin(
            y_held_attack.index
        )
    )

    held_indices = y_test.index[
        held_out_positions
    ]

    held_attack_data = X_test.loc[
        held_indices
    ].copy()

    held_attack_predictions = y_pred[
        held_out_positions
    ]


    # ========================================================
    # 14. DETECTED VS MISSED
    # ========================================================

    detected_mask = (
        held_attack_predictions == 1
    )

    missed_mask = (
        held_attack_predictions == 0
    )

    detected_attacks = (
        held_attack_data[
            detected_mask
        ]
    )

    missed_attacks = (
        held_attack_data[
            missed_mask
        ]
    )


    print(
        "\nTotal attacks:",
        len(held_attack_data)
    )

    print(
        "Detected:",
        len(detected_attacks)
    )

    print(
        "Missed:",
        len(missed_attacks)
    )


    # ========================================================
    # 15. DISTRIBUTION ANALYSIS
    # ========================================================

    for feature in numerical_features:

        detected_values = (
            detected_attacks[
                feature
            ]
        )

        missed_values = (
            missed_attacks[
                feature
            ]
        )


        # ----------------------------------------------------
        # DETECTED STATISTICS
        # ----------------------------------------------------

        detected_median = (
            detected_values.median()
        )

        detected_p25 = (
            detected_values.quantile(0.25)
        )

        detected_p75 = (
            detected_values.quantile(0.75)
        )

        detected_p90 = (
            detected_values.quantile(0.90)
        )

        detected_p95 = (
            detected_values.quantile(0.95)
        )

        detected_p99 = (
            detected_values.quantile(0.99)
        )


        # ----------------------------------------------------
        # MISSED STATISTICS
        # ----------------------------------------------------

        missed_median = (
            missed_values.median()
        )

        missed_p25 = (
            missed_values.quantile(0.25)
        )

        missed_p75 = (
            missed_values.quantile(0.75)
        )

        missed_p90 = (
            missed_values.quantile(0.90)
        )

        missed_p95 = (
            missed_values.quantile(0.95)
        )

        missed_p99 = (
            missed_values.quantile(0.99)
        )


        # ----------------------------------------------------
        # DISPLAY
        # ----------------------------------------------------

        print("\n")
        print("-" * 80)

        print(
            f"FEATURE: {feature}"
        )

        print("-" * 80)

        print(
            "                    Detected        Missed"
        )

        print(
            f"Median          "
            f"{detected_median:12.4f} "
            f"{missed_median:14.4f}"
        )

        print(
            f"25th percentile "
            f"{detected_p25:12.4f} "
            f"{missed_p25:14.4f}"
        )

        print(
            f"75th percentile "
            f"{detected_p75:12.4f} "
            f"{missed_p75:14.4f}"
        )

        print(
            f"90th percentile "
            f"{detected_p90:12.4f} "
            f"{missed_p90:14.4f}"
        )

        print(
            f"95th percentile "
            f"{detected_p95:12.4f} "
            f"{missed_p95:14.4f}"
        )

        print(
            f"99th percentile "
            f"{detected_p99:12.4f} "
            f"{missed_p99:14.4f}"
        )


        # ----------------------------------------------------
        # STORE RESULTS
        # ----------------------------------------------------

        results.append(
            {
                "Attack":
                    held_out_attack,

                "Feature":
                    feature,

                "Detected_Median":
                    detected_median,

                "Missed_Median":
                    missed_median,

                "Detected_P25":
                    detected_p25,

                "Missed_P25":
                    missed_p25,

                "Detected_P75":
                    detected_p75,

                "Missed_P75":
                    missed_p75,

                "Detected_P90":
                    detected_p90,

                "Missed_P90":
                    missed_p90,

                "Detected_P95":
                    detected_p95,

                "Missed_P95":
                    missed_p95,

                "Detected_P99":
                    detected_p99,

                "Missed_P99":
                    missed_p99,
            }
        )


# ============================================================
# 16. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(
    results
)

results_df.to_csv(
    "results/false_negative_distribution.csv",
    index=False
)


# ============================================================
# 17. COMPLETE
# ============================================================

print("\n")
print("=" * 80)

print(
    "FALSE-NEGATIVE DISTRIBUTION ANALYSIS COMPLETE"
)

print("=" * 80)

print(
    "Results saved to:"
)

print(
    "results/false_negative_distribution.csv"
)