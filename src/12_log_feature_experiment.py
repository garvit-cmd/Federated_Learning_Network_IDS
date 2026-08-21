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

print(
    "Rows:",
    len(df)
)

print(
    "Columns:",
    len(df.columns)
)


# ============================================================
# 2. ORIGINAL FEATURES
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
# 6. CREATE IMPROVED FEATURE SET
# ============================================================

X_improved = X_original.copy()


print("\nCreating log-transformed features...")


for feature in log_features:

    new_name = (
        "log_" + feature
    )

    X_improved[
        new_name
    ] = np.log1p(
        X_improved[
            feature
        ].clip(lower=0)
    )


print(
    "Original feature count:",
    X_original.shape[1]
)

print(
    "Improved feature count:",
    X_improved.shape[1]
)


# ============================================================
# 7. FUNCTION FOR ONE EXPERIMENT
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
    # TEST DATA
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
    # SHUFFLE TRAINING DATA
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
    # SHUFFLE TEST DATA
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
    # FEATURE TYPES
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
    # FIT PREPROCESSOR ON TRAINING DATA ONLY
    # ========================================================

    X_train_processed = (
        preprocessor.fit_transform(
            X_train
        )
    )


    # ========================================================
    # TRANSFORM TEST DATA
    # ========================================================

    X_test_processed = (
        preprocessor.transform(
            X_test
        )
    )


    # ========================================================
    # RANDOM FOREST
    # ========================================================

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )


    print(
        "Training Random Forest..."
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
    # OVERALL METRICS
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
    # HELD-OUT ATTACK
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
    # DISPLAY
    # ========================================================

    print("\nRESULTS")

    print(
        f"Overall Accuracy : "
        f"{accuracy:.4f}"
    )

    print(
        f"Overall Precision: "
        f"{precision:.4f}"
    )

    print(
        f"Overall Recall   : "
        f"{recall:.4f}"
    )

    print(
        f"Overall F1       : "
        f"{f1:.4f}"
    )

    print(
        f"Held-out Recall  : "
        f"{held_out_recall:.4f}"
    )

    print(
        f"Held-out F1      : "
        f"{held_out_f1:.4f}"
    )


    # ========================================================
    # RETURN RESULTS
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
# 8. RUN ALL EXPERIMENTS
# ============================================================

results = []


for attack in difficult_attacks:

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
    # IMPROVED
    # --------------------------------------------------------

    improved_result = run_experiment(
        X_improved,
        "Log-Feature",
        attack,
    )

    results.append(
        improved_result
    )


# ============================================================
# 9. RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(
    results
)


print("\n")
print("=" * 100)

print(
    "BASELINE VS LOG-FEATURE RESULTS"
)

print("=" * 100)


print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 10. CREATE COMPARISON TABLE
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
# 11. CALCULATE IMPROVEMENT
# ============================================================

if (
    "Baseline" in comparison.columns
    and
    "Log-Feature" in comparison.columns
):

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
# 12. DISPLAY COMPARISON
# ============================================================

print("\n")
print("=" * 100)

print(
    "HELD-OUT RECALL COMPARISON"
)

print("=" * 100)


print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 13. SAVE RESULTS
# ============================================================

results_df.to_csv(
    "results/log_feature_experiment.csv",
    index=False
)


comparison.to_csv(
    "results/log_feature_comparison.csv",
    index=False
)


# ============================================================
# 14. COMPLETE
# ============================================================

print("\n")
print("=" * 80)

print(
    "LOG FEATURE EXPERIMENT COMPLETE"
)

print("=" * 80)

print(
    "Detailed results:"
)

print(
    "results/log_feature_experiment.csv"
)

print(
    "Comparison results:"
)

print(
    "results/log_feature_comparison.csv"
)