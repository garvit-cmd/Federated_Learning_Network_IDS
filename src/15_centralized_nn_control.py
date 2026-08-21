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
    "results/centralized_nn_control_results.csv"
)

MODEL_PATH = (
    "models/centralized_nn_control.npz"
)

EPOCHS = 12

LEARNING_RATE = 0.001

BATCH_SIZE = 256

RANDOM_STATE = 42


# ============================================================
# 1. LOAD DATA
# ============================================================

print("Loading TON_IoT dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")

print("Rows:", len(df))
print("Columns:", len(df.columns))


# ============================================================
# 2. FEATURES
# ============================================================
#
# Same 24 features used in the federated experiment.
#
# src_ip is deliberately excluded.
# ============================================================

features = [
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


X = df[
    features
].copy()

y = df[
    "label"
].astype(int).copy()


# ============================================================
# 3. TRAIN / TEST SPLIT
# ============================================================

indices = np.arange(
    len(df)
)


train_indices, test_indices = (
    train_test_split(
        indices,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )
)


X_train = X.iloc[
    train_indices
].copy()

y_train = y.iloc[
    train_indices
].copy()

X_test = X.iloc[
    test_indices
].copy()

y_test = y.iloc[
    test_indices
].copy()


print("\n")
print("=" * 70)

print("CENTRALIZED TRAIN / TEST SPLIT")

print("=" * 70)

print(
    "Training samples:",
    len(X_train)
)

print(
    "Testing samples:",
    len(X_test)
)

print(
    "\nTraining class distribution:"
)

print(
    y_train.value_counts()
)

print(
    "\nTesting class distribution:"
)

print(
    y_test.value_counts()
)


# ============================================================
# 4. PREPROCESSING
# ============================================================
#
# EXACTLY the same preprocessing strategy as the federated
# baseline:
#
#   categorical -> OneHotEncoder
#   numerical   -> StandardScaler
#
# The preprocessor is fitted ONLY on training data.
# ============================================================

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


print("\nCategorical features:", len(
    categorical_features
))

print(
    "Numerical features:",
    len(numerical_features)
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


print("\nFitting preprocessing pipeline...")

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


X_train_processed = np.asarray(
    X_train_processed,
    dtype=np.float32,
)

X_test_processed = np.asarray(
    X_test_processed,
    dtype=np.float32,
)


X_train_processed = np.nan_to_num(
    X_train_processed,
    nan=0.0,
    posinf=0.0,
    neginf=0.0,
)

X_test_processed = np.nan_to_num(
    X_test_processed,
    nan=0.0,
    posinf=0.0,
    neginf=0.0,
)


print(
    "Processed features:",
    X_train_processed.shape[1]
)


# ============================================================
# 5. CLASS WEIGHTS
# ============================================================

normal_count = np.sum(
    y_train.to_numpy() == 0
)

attack_count = np.sum(
    y_train.to_numpy() == 1
)

total_count = (
    normal_count
    +
    attack_count
)


class_weight_normal = (
    total_count
    /
    (2.0 * normal_count)
)


class_weight_attack = (
    total_count
    /
    (2.0 * attack_count)
)


print("\n")
print("=" * 70)

print("CLASS WEIGHTS")

print("=" * 70)

print(
    f"Normal : "
    f"{class_weight_normal:.4f}"
)

print(
    f"Attack : "
    f"{class_weight_attack:.4f}"
)


# ============================================================
# 6. NETWORK ARCHITECTURE
# ============================================================

input_size = (
    X_train_processed.shape[1]
)

hidden1 = 64

hidden2 = 32


# ============================================================
# 7. INITIALIZE MODEL
# ============================================================

def initialize_model():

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
# 8. ACTIVATION FUNCTIONS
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
# 9. FORWARD PASS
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


    return (
        output,
        cache
    )


# ============================================================
# 10. CENTRALIZED TRAINING
# ============================================================

def train_model(
    model,
    X_train,
    y_train,
):

    y_train = (
        y_train
        .reshape(-1, 1)
        .astype(
            np.float32
        )
    )


    rng = np.random.default_rng(
        RANDOM_STATE
    )


    n_samples = len(
        X_train
    )


    for epoch in range(
        EPOCHS
    ):

        order = np.arange(
            n_samples
        )

        rng.shuffle(
            order
        )


        epoch_loss = 0.0

        batch_count = 0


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
                X_train[
                    batch_indices
                ]
            )


            y_batch = (
                y_train[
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


            # ------------------------------------------------
            # LOSS
            # ------------------------------------------------

            eps = 1e-7


            clipped_predictions = np.clip(
                predictions,
                eps,
                1.0 - eps
            )


            loss = -np.mean(
                sample_weights
                *
                (
                    y_batch
                    *
                    np.log(
                        clipped_predictions
                    )
                    +
                    (
                        1.0 - y_batch
                    )
                    *
                    np.log(
                        1.0
                        -
                        clipped_predictions
                    )
                )
            )


            epoch_loss += loss

            batch_count += 1


            # ------------------------------------------------
            # BACKPROPAGATION
            # ------------------------------------------------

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


            dz3 = (
                weighted_error
            )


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
            # UPDATE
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


        average_loss = (
            epoch_loss
            /
            batch_count
        )


        # ----------------------------------------------------
        # EPOCH EVALUATION
        # ----------------------------------------------------

        epoch_predictions = predict(
            model,
            X_train
        )


        epoch_accuracy = (
            accuracy_score(
                y_train.ravel(),
                epoch_predictions
            )
        )


        print(
            f"Epoch {epoch + 1:02d}/"
            f"{EPOCHS} | "
            f"Loss={average_loss:.4f} | "
            f"Training Accuracy="
            f"{epoch_accuracy:.4f}"
        )


    return model


# ============================================================
# 11. PREDICTION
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
# 12. TRAIN CENTRALIZED MODEL
# ============================================================

print("\n")
print("=" * 80)

print(
    "STARTING CENTRALIZED NEURAL NETWORK TRAINING"
)

print("=" * 80)


model = initialize_model()


model = train_model(
    model,
    X_train_processed,
    y_train.to_numpy(),
)


# ============================================================
# 13. TEST MODEL
# ============================================================

print("\n")
print(
    "Generating test predictions..."
)


y_pred = predict(
    model,
    X_test_processed
)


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


# ============================================================
# 14. RESULTS
# ============================================================

print("\n")
print("=" * 80)

print(
    "CENTRALIZED NEURAL NETWORK RESULTS"
)

print("=" * 80)


print(
    f"Accuracy : {accuracy:.4f}"
)

print(
    f"Precision: {precision:.4f}"
)

print(
    f"Recall   : {recall:.4f}"
)

print(
    f"F1       : {f1:.4f}"
)


# ============================================================
# 15. SAVE RESULTS
# ============================================================

os.makedirs(
    "results",
    exist_ok=True
)

os.makedirs(
    "models",
    exist_ok=True
)


results = pd.DataFrame(
    [
        {
            "Model":
                "Centralized_Neural_Network",

            "Accuracy":
                accuracy,

            "Precision":
                precision,

            "Recall":
                recall,

            "F1":
                f1,

            "Features":
                X_train_processed.shape[1],

            "Epochs":
                EPOCHS,
        }
    ]
)


results.to_csv(
    RESULT_PATH,
    index=False
)


# ============================================================
# 16. SAVE MODEL
# ============================================================

np.savez(
    MODEL_PATH,
    **model
)


print("\n")
print(
    "Results saved to:"
)

print(
    RESULT_PATH
)


print(
    "\nModel saved to:"
)

print(
    MODEL_PATH
)


# ============================================================
# 17. COMPLETE
# ============================================================

print("\n")
print("=" * 80)

print(
    "CENTRALIZED NN CONTROL COMPLETE"
)

print("=" * 80)