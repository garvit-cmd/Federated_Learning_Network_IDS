import pandas as pd
import numpy as np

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
# 3. ALL ATTACK TYPES
# ============================================================

attack_types = sorted(
    df.loc[
        df["type"] != "normal",
        "type"
    ].unique()
)

print("\nAttack types to evaluate:")

for attack in attack_types:
    print("-", attack)


# ============================================================
# 4. LOG-TRANSFORMED FEATURES
# ============================================================

log_features = [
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

X_original = df[
    features
].copy()

y = df[
    "label"
].copy()

attack_type = df[
    "type"
].copy()


# ============================================================
# 6. CREATE LOG-FEATURE DATASET
# ============================================================

X_log = X_original.copy()

print("\nCreating log-transformed features...")

for feature in log_features:

    new_name = "log_" + feature

    X_log[
        new_name
    ] = np.log1p(
        X_log[
            feature
        ].clip(lower=0)
    )


print(
    "Original feature count:",
    X_original.shape[1]
)

print(
    "Log-feature count:",
    X_log.shape[1]
)


# ============================================================
# 7. EXPERIMENT FUNCTION
# ============================================================

def run_experiment(
    X,
    experiment_name,
    held_out_attack,
):

    print("\n")
    print("=" * 80)

    print(
        f"{experiment_name.upper()}"
    )

    print(
        f"Held-out attack: "
        f"{held_out_attack.upper()}"
    )

    print("=" * 80)


    # ========================================================
    # 7.1 CREATE MASKS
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
    # 7.9 FEATURE TYPES
    # ========================================================

    categorical_features = (
        X_train
        .select_dtypes(
            include=[
                "object",
                "string",
            ]
        )
        .columns
        .tolist()
    )

    numerical_features = (
        X_train
        .select_dtypes(
            exclude=[
                "object",
                "string",
            ]
        )
        .columns
        .tolist()
    )


    # ========================================================
    # 7.10 PREPROCESSOR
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
    # 7.11 FIT ON TRAINING DATA
    # ========================================================

    X_train_processed = (
        preprocessor.fit_transform(
            X_train
        )
    )


    # ========================================================
    # 7.12 TRANSFORM TEST DATA
    # ========================================================

    X_test_processed = (
        preprocessor.transform(
            X_test
        )
    )


    # ========================================================
    # 7.13 TRAIN RANDOM FOREST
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

    model.fit(
        X_train_processed,
        y_train
    )


    # ========================================================
    # 7.14 PREDICTIONS
    # ========================================================

    y_pred = model.predict(
        X_test_processed
    )


    # ========================================================
    # 7.15 OVERALL METRICS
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
    # 7.16 HELD-OUT ATTACK METRICS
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
    # 7.17 DISPLAY
    # ========================================================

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
        f"Held-out Recall  : {held_out_recall:.4f}"
    )

    print(
        f"Held-out F1      : {held_out_f1:.4f}"
    )


    # ========================================================
    # 7.18 RETURN RESULTS
    # ========================================================

    return {
        "Experiment":
            experiment_name,

        "Held_Out_Attack":
            held_out_attack,

        "Overall_Accuracy":
            accuracy,

        "Overall_Precision":
            precision,

        "Overall_Recall":
            recall,

        "Overall_F1":
            f1,

        "Held_Out_Recall":
            held_out_recall,

        "Held_Out_F1":
            held_out_f1,

        "Feature_Count":
            X.shape[1],
    }


# ============================================================
# 8. RUN EXPERIMENTS
# ============================================================

results = []


for attack in attack_types:

    print("\n")
    print("#" * 90)

    print(
        f"STARTING ATTACK: {attack.upper()}"
    )

    print("#" * 90)


    # --------------------------------------------------------
    # BASELINE
    # --------------------------------------------------------

    baseline_result = run_experiment(
        X_original,
        "Baseline",
        attack,
    )

    results.append(
        baseline_result
    )


    # --------------------------------------------------------
    # LOG-FEATURE
    # --------------------------------------------------------

    log_result = run_experiment(
        X_log,
        "Log-Feature",
        attack,
    )

    results.append(
        log_result
    )


# ============================================================
# 9. CREATE RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    results
)


# ============================================================
# 10. DISPLAY FULL RESULTS
# ============================================================

print("\n")
print("=" * 110)

print(
    "FULL GENERALIZATION COMPARISON"
)

print("=" * 110)


print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 11. CREATE RECALL COMPARISON
# ============================================================

comparison = (
    results_df
    .pivot(
        index="Held_Out_Attack",
        columns="Experiment",
        values="Held_Out_Recall",
    )
    .reset_index()
)


# ============================================================
# 12. CALCULATE IMPROVEMENT
# ============================================================

comparison[
    "Recall_Improvement"
] = (
    comparison["Log-Feature"]
    -
    comparison["Baseline"]
)


comparison[
    "Recall_Improvement_Percentage"
] = (
    comparison[
        "Recall_Improvement"
    ]
    * 100
)


# ============================================================
# 13. SORT BY IMPROVEMENT
# ============================================================

comparison = comparison.sort_values(
    "Recall_Improvement",
    ascending=False
)


# ============================================================
# 14. DISPLAY COMPARISON
# ============================================================

print("\n")
print("=" * 110)

print(
    "ALL ATTACKS - HELD-OUT RECALL COMPARISON"
)

print("=" * 110)


print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 15. SUMMARY STATISTICS
# ============================================================

baseline_mean = (
    comparison["Baseline"]
    .mean()
)

log_mean = (
    comparison["Log-Feature"]
    .mean()
)

mean_improvement = (
    comparison[
        "Recall_Improvement"
    ].mean()
)


print("\n")
print("=" * 80)

print(
    "SUMMARY"
)

print("=" * 80)

print(
    f"Mean baseline unseen-attack recall: "
    f"{baseline_mean:.4f}"
)

print(
    f"Mean log-feature unseen-attack recall: "
    f"{log_mean:.4f}"
)

print(
    f"Mean recall improvement: "
    f"{mean_improvement:.4f}"
)


# ============================================================
# 16. COUNT IMPROVEMENTS
# ============================================================

improved_count = (
    comparison[
        "Recall_Improvement"
    ] > 0
).sum()

degraded_count = (
    comparison[
        "Recall_Improvement"
    ] < 0
).sum()

unchanged_count = (
    comparison[
        "Recall_Improvement"
    ] == 0
).sum()


print(
    f"\nAttacks improved: "
    f"{improved_count}"
)

print(
    f"Attacks degraded: "
    f"{degraded_count}"
)

print(
    f"Attacks unchanged: "
    f"{unchanged_count}"
)


# ============================================================
# 17. BEST AND WORST CHANGES
# ============================================================

best_row = comparison.iloc[0]

worst_row = comparison.iloc[-1]


print("\n")
print(
    "Best improvement:"
)

print(
    f"{best_row['Held_Out_Attack']} "
    f"({best_row['Recall_Improvement']:+.4f})"
)


print(
    "\nLargest degradation:"
)

print(
    f"{worst_row['Held_Out_Attack']} "
    f"({worst_row['Recall_Improvement']:+.4f})"
)


# ============================================================
# 18. SAVE RESULTS
# ============================================================

results_df.to_csv(
    "results/full_generalization_results.csv",
    index=False
)


comparison.to_csv(
    "results/full_generalization_comparison.csv",
    index=False
)


# ============================================================
# 19. COMPLETE
# ============================================================

print("\n")
print("=" * 80)

print(
    "FULL GENERALIZATION EXPERIMENT COMPLETE"
)

print("=" * 80)

print(
    "Detailed results:"
)

print(
    "results/full_generalization_results.csv"
)

print(
    "Comparison:"
)

print(
    "results/full_generalization_comparison.csv"
)