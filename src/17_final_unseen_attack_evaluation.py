import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "dataset/train_test_network_clean.csv"

RESULT_PATH = (
    "results/final_federated_unseen_attack_results.csv"
)

NUM_CLIENTS = 4

ROUNDS = 10

LOCAL_EPOCHS = 3

LEARNING_RATE = 0.001

BATCH_SIZE = 256

RANDOM_STATE = 42


# ============================================================
# ATTACK TYPES
# ============================================================

ATTACK_TYPES = [
    "backdoor",
    "ddos",
    "dos",
    "injection",
    "mitm",
    "password",
    "ransomware",
    "scanning",
    "xss",
]


# ============================================================
# FEATURES
# ============================================================

FEATURES = [
    "src_port",
    "dst_port",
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
    "http_method",
    "http_request_body_len",
    "http_response_body_len",
    "http_status_code",
]


# ============================================================
# ACTIVATION FUNCTIONS
# ============================================================

def relu(x):

    return np.maximum(
        0,
        x
    )


def relu_derivative(x):

    return (
        x > 0
    ).astype(
        np.float32
    )


def sigmoid(x):

    x = np.clip(
        x,
        -50,
        50
    )

    return (
        1.0
        /
        (
            1.0
            +
            np.exp(-x)
        )
    )


# ============================================================
# FORWARD PASS
# ============================================================

def forward(
    model,
    X,
):

    z1 = (
        X @ model["W1"]
        +
        model["b1"]
    )

    a1 = relu(
        z1
    )

    z2 = (
        a1 @ model["W2"]
        +
        model["b2"]
    )

    a2 = relu(
        z2
    )

    z3 = (
        a2 @ model["W3"]
        +
        model["b3"]
    )

    output = sigmoid(
        z3
    )

    cache = (
        z1,
        a1,
        z2,
        a2,
        output,
    )

    return output, cache


# ============================================================
# PREDICTION
# ============================================================

def predict(
    model,
    X,
):

    probabilities, _ = (
        forward(
            model,
            X
        )
    )

    return (
        probabilities.ravel()
        >= 0.5
    ).astype(
        int
    )


# ============================================================
# MODEL INITIALIZATION
# ============================================================

def initialize_model(
    input_size
):

    hidden1 = 64

    hidden2 = 32

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    model = {

        "W1":
            rng.normal(
                0,
                np.sqrt(
                    2.0 / input_size
                ),
                (
                    input_size,
                    hidden1
                ),
            ).astype(
                np.float32
            ),

        "b1":
            np.zeros(
                hidden1,
                dtype=np.float32
            ),

        "W2":
            rng.normal(
                0,
                np.sqrt(
                    2.0 / hidden1
                ),
                (
                    hidden1,
                    hidden2
                ),
            ).astype(
                np.float32
            ),

        "b2":
            np.zeros(
                hidden2,
                dtype=np.float32
            ),

        "W3":
            rng.normal(
                0,
                np.sqrt(
                    2.0 / hidden2
                ),
                (
                    hidden2,
                    1
                ),
            ).astype(
                np.float32
            ),

        "b3":
            np.zeros(
                1,
                dtype=np.float32
            ),
    }

    return model


# ============================================================
# LOCAL TRAINING
# ============================================================

def train_local_model(
    global_model,
    X_local,
    y_local,
    class_weight_normal,
    class_weight_attack,
    client_seed,
):

    model = {
        key: value.copy()
        for key, value in global_model.items()
    }

    y_local = (
        y_local
        .reshape(-1, 1)
        .astype(
            np.float32
        )
    )

    rng = np.random.default_rng(
        client_seed
    )

    n_samples = len(
        X_local
    )

    for epoch in range(
        LOCAL_EPOCHS
    ):

        order = np.arange(
            n_samples
        )

        rng.shuffle(
            order
        )

        for start in range(
            0,
            n_samples,
            BATCH_SIZE
        ):

            batch_indices = (
                order[
                    start:
                    start + BATCH_SIZE
                ]
            )

            X_batch = (
                X_local[
                    batch_indices
                ]
            )

            y_batch = (
                y_local[
                    batch_indices
                ]
            )

            # ------------------------------------------------
            # FORWARD
            # ------------------------------------------------

            output, cache = (
                forward(
                    model,
                    X_batch
                )
            )

            (
                z1,
                a1,
                z2,
                a2,
                predictions,
            ) = cache

            # ------------------------------------------------
            # CLASS WEIGHTS
            # ------------------------------------------------

            sample_weights = np.where(
                y_batch == 0,
                class_weight_normal,
                class_weight_attack,
            )

            weighted_error = (
                (
                    predictions
                    -
                    y_batch
                )
                *
                sample_weights
            )

            batch_size = len(
                X_batch
            )

            # ------------------------------------------------
            # BACKPROPAGATION
            # ------------------------------------------------

            dz3 = weighted_error

            dW3 = (
                a2.T
                @
                dz3
                /
                batch_size
            )

            db3 = (
                dz3.mean(
                    axis=0
                )
            )

            da2 = (
                dz3
                @
                model["W3"].T
            )

            dz2 = (
                da2
                *
                relu_derivative(
                    z2
                )
            )

            dW2 = (
                a1.T
                @
                dz2
                /
                batch_size
            )

            db2 = (
                dz2.mean(
                    axis=0
                )
            )

            da1 = (
                dz2
                @
                model["W2"].T
            )

            dz1 = (
                da1
                *
                relu_derivative(
                    z1
                )
            )

            dW1 = (
                X_batch.T
                @
                dz1
                /
                batch_size
            )

            db1 = (
                dz1.mean(
                    axis=0
                )
            )

            # ------------------------------------------------
            # GRADIENT CLIPPING
            # ------------------------------------------------

            gradients = [
                dW1,
                db1,
                dW2,
                db2,
                dW3,
                db3,
            ]

            for gradient in gradients:

                np.clip(
                    gradient,
                    -1.0,
                    1.0,
                    out=gradient
                )

            # ------------------------------------------------
            # PARAMETER UPDATE
            # ------------------------------------------------

            model["W1"] -= (
                LEARNING_RATE
                *
                dW1
            )

            model["b1"] -= (
                LEARNING_RATE
                *
                db1
            )

            model["W2"] -= (
                LEARNING_RATE
                *
                dW2
            )

            model["b2"] -= (
                LEARNING_RATE
                *
                db2
            )

            model["W3"] -= (
                LEARNING_RATE
                *
                dW3
            )

            model["b3"] -= (
                LEARNING_RATE
                *
                db3
            )

    return model


# ============================================================
# FEDERATED AVERAGING
# ============================================================

def federated_average(
    local_models,
    local_sizes,
):

    total_samples = sum(
        local_sizes
    )

    global_model = {}

    for key in local_models[0]:

        weighted_sum = (
            np.zeros_like(
                local_models[0][key]
            )
        )

        for model, size in zip(
            local_models,
            local_sizes
        ):

            weight = (
                size
                /
                total_samples
            )

            weighted_sum += (
                weight
                *
                model[key]
            )

        global_model[key] = (
            weighted_sum
        )

    return global_model


# ============================================================
# METRIC FUNCTION
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
):

    return {

        "Accuracy":
            accuracy_score(
                y_true,
                y_pred
            ),

        "Precision":
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            ),

        "Recall":
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            ),

        "F1":
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            ),
    }


# ============================================================
# RUN ONE EXPERIMENT
# ============================================================

def run_experiment(
    held_out_attack
):

    print("\n")
    print("=" * 90)

    print(
        "HELD-OUT ATTACK:",
        held_out_attack.upper()
    )

    print("=" * 90)

    # ========================================================
    # SEPARATE DATA
    # ========================================================

    normal_df = df[
        df["type"] == "normal"
    ].copy()

    held_out_df = df[
        df["type"]
        ==
        held_out_attack
    ].copy()

    other_attacks_df = df[
        (
            df["label"] == 1
        )
        &
        (
            df["type"]
            !=
            held_out_attack
        )
    ].copy()

    # ========================================================
    # SPLIT NORMAL DATA
    # ========================================================

    normal_train, normal_validation = (
        train_test_split(
            normal_df,
            test_size=0.20,
            random_state=RANDOM_STATE,
            shuffle=True,
        )
    )

    # ========================================================
    # SPLIT OTHER ATTACKS
    #
    # Held-out attack is NOT present anywhere here.
    # ========================================================

    other_train, other_validation = (
        train_test_split(
            other_attacks_df,
            test_size=0.20,
            random_state=RANDOM_STATE,
            shuffle=True,
        )
    )

    # ========================================================
    # FEDERATED TRAINING DATA
    # ========================================================

    train_df = pd.concat(
        [
            normal_train,
            other_train,
        ],
        axis=0,
        ignore_index=True,
    )

    # ========================================================
    # VALIDATION DATA
    #
    # Used ONLY for selecting the best round.
    #
    # It contains attacks already represented in training,
    # but NEVER the held-out attack.
    # ========================================================

    validation_df = pd.concat(
        [
            normal_validation,
            other_validation,
        ],
        axis=0,
        ignore_index=True,
    )

    # ========================================================
    # FINAL TEST DATA
    #
    # Normal + completely unseen attack.
    #
    # This dataset is NOT used during training or
    # model-selection.
    # ========================================================

    final_test_df = pd.concat(
        [
            normal_validation,
            held_out_df,
        ],
        axis=0,
        ignore_index=True,
    )

    # Shuffle training data

    train_df = (
        train_df
        .sample(
            frac=1,
            random_state=RANDOM_STATE
        )
        .reset_index(
            drop=True
        )
    )

    validation_df = (
        validation_df
        .sample(
            frac=1,
            random_state=RANDOM_STATE
        )
        .reset_index(
            drop=True
        )
    )

    final_test_df = (
        final_test_df
        .sample(
            frac=1,
            random_state=RANDOM_STATE
        )
        .reset_index(
            drop=True
        )
    )

    print(
        "Training samples:",
        len(train_df)
    )

    print(
        "Validation samples:",
        len(validation_df)
    )

    print(
        "Final test samples:",
        len(final_test_df)
    )

    print(
        "Held-out attack samples:",
        len(held_out_df)
    )

    # ========================================================
    # X / Y
    # ========================================================

    X_train_raw = train_df[
        FEATURES
    ].copy()

    y_train = train_df[
        "label"
    ].astype(
        int
    ).to_numpy()

    X_validation_raw = validation_df[
        FEATURES
    ].copy()

    y_validation = validation_df[
        "label"
    ].astype(
        int
    ).to_numpy()

    X_final_raw = final_test_df[
        FEATURES
    ].copy()

    y_final = final_test_df[
        "label"
    ].astype(
        int
    ).to_numpy()

    # ========================================================
    # PREPROCESSOR
    #
    # IMPORTANT:
    # Fit ONLY on training data.
    # ========================================================

    categorical_features = (
        X_train_raw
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
        X_train_raw
        .select_dtypes(
            exclude=[
                "object",
                "string",
            ]
        )
        .columns
        .tolist()
    )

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

                StandardScaler(),

                numerical_features,
            ),
        ]
    )

    X_train = (
        preprocessor
        .fit_transform(
            X_train_raw
        )
    )

    X_validation = (
        preprocessor
        .transform(
            X_validation_raw
        )
    )

    X_final = (
        preprocessor
        .transform(
            X_final_raw
        )
    )

    X_train = np.asarray(
        X_train,
        dtype=np.float32
    )

    X_validation = np.asarray(
        X_validation,
        dtype=np.float32
    )

    X_final = np.asarray(
        X_final,
        dtype=np.float32
    )

    X_train = np.nan_to_num(
        X_train,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    X_validation = np.nan_to_num(
        X_validation,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    X_final = np.nan_to_num(
        X_final,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    print(
        "Processed features:",
        X_train.shape[1]
    )

    # ========================================================
    # CLASS WEIGHTS
    # ========================================================

    normal_count = np.sum(
        y_train == 0
    )

    attack_count = np.sum(
        y_train == 1
    )

    total_count = (
        normal_count
        +
        attack_count
    )

    class_weight_normal = (
        total_count
        /
        (
            2.0
            *
            normal_count
        )
    )

    class_weight_attack = (
        total_count
        /
        (
            2.0
            *
            attack_count
        )
    )

    # ========================================================
    # CLIENT CREATION
    # ========================================================

    source_train = train_df[
        "src_ip"
    ].copy()

    unique_ips = (
        source_train.unique()
    )

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    rng.shuffle(
        unique_ips
    )

    ip_groups = np.array_split(
        unique_ips,
        NUM_CLIENTS
    )

    client_indices = []

    print("\nClient distribution:")

    for client_id, ip_group in enumerate(
        ip_groups
    ):

        mask = (
            source_train
            .isin(
                ip_group
            )
            .to_numpy()
        )

        indices = np.where(
            mask
        )[0]

        client_indices.append(
            indices
        )

        client_labels = (
            y_train[
                indices
            ]
        )

        normal_client = np.sum(
            client_labels == 0
        )

        attack_client = np.sum(
            client_labels == 1
        )

        print(
            f"Client {client_id + 1}: "
            f"{len(indices)} samples | "
            f"Normal={normal_client} | "
            f"Attack={attack_client}"
        )

    # ========================================================
    # INITIAL GLOBAL MODEL
    # ========================================================

    global_model = (
        initialize_model(
            X_train.shape[1]
        )
    )

    # ========================================================
    # ROUND SELECTION
    #
    # BEST ROUND IS CHOSEN USING VALIDATION F1.
    #
    # The held-out attack is NOT used here.
    # ========================================================

    best_round = 1

    best_validation_f1 = -1.0

    best_validation_metrics = None

    best_model = None

    round_history = []

    # ========================================================
    # FEDERATED TRAINING
    # ========================================================

    for round_number in range(
        1,
        ROUNDS + 1
    ):

        print(
            f"\nRound "
            f"{round_number}/{ROUNDS}"
        )

        local_models = []

        local_sizes = []

        # ----------------------------------------------------
        # LOCAL CLIENT TRAINING
        # ----------------------------------------------------

        for client_id, indices in enumerate(
            client_indices
        ):

            X_client = (
                X_train[
                    indices
                ]
            )

            y_client = (
                y_train[
                    indices
                ]
            )

            local_model = (
                train_local_model(
                    global_model,
                    X_client,
                    y_client,
                    class_weight_normal,
                    class_weight_attack,
                    RANDOM_STATE
                    + round_number
                    + client_id,
                )
            )

            local_models.append(
                local_model
            )

            local_sizes.append(
                len(indices)
            )

        # ----------------------------------------------------
        # FEDAVG
        # ----------------------------------------------------

        global_model = (
            federated_average(
                local_models,
                local_sizes
            )
        )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        validation_pred = predict(
            global_model,
            X_validation
        )

        validation_metrics = (
            calculate_metrics(
                y_validation,
                validation_pred
            )
        )

        validation_f1 = (
            validation_metrics[
                "F1"
            ]
        )

        round_history.append(
            {
                "Round":
                    round_number,

                "Validation_Accuracy":
                    validation_metrics[
                        "Accuracy"
                    ],

                "Validation_Precision":
                    validation_metrics[
                        "Precision"
                    ],

                "Validation_Recall":
                    validation_metrics[
                        "Recall"
                    ],

                "Validation_F1":
                    validation_metrics[
                        "F1"
                    ],
            }
        )

        print(
            f"  Validation Accuracy="
            f"{validation_metrics['Accuracy']:.4f} | "
            f"Validation Precision="
            f"{validation_metrics['Precision']:.4f} | "
            f"Validation Recall="
            f"{validation_metrics['Recall']:.4f} | "
            f"Validation F1="
            f"{validation_metrics['F1']:.4f}"
        )

        # ----------------------------------------------------
        # SELECT BEST ROUND
        #
        # ONLY VALIDATION DATA IS USED.
        # ----------------------------------------------------

        if validation_f1 > best_validation_f1:

            best_validation_f1 = (
                validation_f1
            )

            best_round = (
                round_number
            )

            best_validation_metrics = (
                validation_metrics.copy()
            )

            best_model = {
                key: value.copy()
                for key, value
                in global_model.items()
            }

    # ========================================================
    # FINAL EVALUATION
    #
    # ONLY NOW do we touch the unseen attack.
    # ========================================================

    final_pred = predict(
        best_model,
        X_final
    )

    final_metrics = (
        calculate_metrics(
            y_final,
            final_pred
        )
    )

    # ========================================================
    # HELD-OUT ATTACK METRICS
    # ========================================================

    held_out_mask = (
        final_test_df[
            "type"
        ]
        ==
        held_out_attack
    ).to_numpy()

    held_out_true = (
        y_final[
            held_out_mask
        ]
    )

    held_out_pred = (
        final_pred[
            held_out_mask
        ]
    )

    held_out_recall = (
        recall_score(
            held_out_true,
            held_out_pred,
            zero_division=0
        )
    )

    held_out_precision = (
        precision_score(
            held_out_true,
            held_out_pred,
            zero_division=0
        )
    )

    held_out_f1 = (
        f1_score(
            held_out_true,
            held_out_pred,
            zero_division=0
        )
    )

    # ========================================================
    # PRINT FINAL RESULT
    # ========================================================

    print("\n")
    print("-" * 80)

    print(
        "FINAL UNSEEN-ATTACK EVALUATION"
    )

    print("-" * 80)

    print(
        "Held-out attack:",
        held_out_attack
    )

    print(
        "Selected round:",
        best_round
    )

    print(
        f"Validation F1: "
        f"{best_validation_f1:.4f}"
    )

    print(
        f"Final Accuracy: "
        f"{final_metrics['Accuracy']:.4f}"
    )

    print(
        f"Final Precision: "
        f"{final_metrics['Precision']:.4f}"
    )

    print(
        f"Final Recall: "
        f"{final_metrics['Recall']:.4f}"
    )

    print(
        f"Final F1: "
        f"{final_metrics['F1']:.4f}"
    )

    print(
        f"Held-out Attack Recall: "
        f"{held_out_recall:.4f}"
    )

    print(
        f"Held-out Attack Precision: "
        f"{held_out_precision:.4f}"
    )

    print(
        f"Held-out Attack F1: "
        f"{held_out_f1:.4f}"
    )

    # ========================================================
    # RESULT DICTIONARY
    # ========================================================

    result = {

        "Held_Out_Attack":
            held_out_attack,

        "Training_Samples":
            len(train_df),

        "Validation_Samples":
            len(validation_df),

        "Final_Test_Samples":
            len(final_test_df),

        "Held_Out_Attack_Samples":
            len(held_out_df),

        "Processed_Features":
            X_train.shape[1],

        "Selected_Round":
            best_round,

        "Validation_F1":
            best_validation_f1,

        "Final_Accuracy":
            final_metrics[
                "Accuracy"
            ],

        "Final_Precision":
            final_metrics[
                "Precision"
            ],

        "Final_Recall":
            final_metrics[
                "Recall"
            ],

        "Final_F1":
            final_metrics[
                "F1"
            ],

        "Held_Out_Attack_Recall":
            held_out_recall,

        "Held_Out_Attack_Precision":
            held_out_precision,

        "Held_Out_Attack_F1":
            held_out_f1,
    }

    return (
        result,
        round_history
    )


# ============================================================
# 1. LOAD DATA
# ============================================================

print("=" * 90)

print(
    "FINAL FEDERATED UNSEEN-ATTACK EVALUATION"
)

print("=" * 90)

print(
    "\nLoading cleaned TON_IoT dataset..."
)


df = pd.read_csv(
    DATA_PATH
)


print(
    "Dataset loaded successfully!"
)

print(
    "Rows:",
    len(df)
)

print(
    "Columns:",
    len(df.columns)
)


# ============================================================
# 2. VALIDATE DATA
# ============================================================

required_columns = (
    FEATURES
    +
    [
        "label",
        "type",
        "src_ip",
    ]
)


missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]


if missing_columns:

    raise ValueError(
        "Missing required columns: "
        +
        str(missing_columns)
    )


# ============================================================
# 3. RUN ALL ATTACK TYPES
# ============================================================

all_results = []

all_round_history = []


for attack in ATTACK_TYPES:

    result, history = (
        run_experiment(
            attack
        )
    )

    all_results.append(
        result
    )

    for row in history:

        row[
            "Held_Out_Attack"
        ] = attack

        all_round_history.append(
            row
        )


# ============================================================
# 4. FINAL RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(
    all_results
)


results_df = (
    results_df
    .sort_values(
        "Held_Out_Attack_Recall"
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# 5. PRINT FINAL RESULTS
# ============================================================

print("\n")
print("=" * 110)

print(
    "FINAL FEDERATED UNSEEN-ATTACK RESULTS"
)

print("=" * 110)


display_columns = [
    "Held_Out_Attack",
    "Held_Out_Attack_Samples",
    "Processed_Features",
    "Selected_Round",
    "Validation_F1",
    "Final_Accuracy",
    "Final_Precision",
    "Final_Recall",
    "Final_F1",
    "Held_Out_Attack_Recall",
    "Held_Out_Attack_Precision",
    "Held_Out_Attack_F1",
]


print(
    results_df[
        display_columns
    ].to_string(
        index=False,
        float_format=lambda x:
            f"{x:.4f}"
    )
)


# ============================================================
# 6. SAVE RESULTS
# ============================================================

os.makedirs(
    "results",
    exist_ok=True
)


results_df.to_csv(
    RESULT_PATH,
    index=False
)


round_history_path = (
    "results/"
    "federated_unseen_attack_round_history.csv"
)


pd.DataFrame(
    all_round_history
).to_csv(
    round_history_path,
    index=False
)


print("\n")
print(
    "Final results saved to:"
)

print(
    RESULT_PATH
)


print("\n")
print(
    "Round history saved to:"
)

print(
    round_history_path
)


print("\n")
print("=" * 90)

print(
    "FINAL FEDERATED UNSEEN-ATTACK "
    "EVALUATION COMPLETE"
)

print("=" * 90)