import os
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ============================================================
# CONFIGURATION
# ============================================================

CLEAN_DATA_PATH = "dataset/train_test_network_clean.csv"

PROCESSED_TRAIN_PATH = "dataset/ids_train_processed.csv"
PROCESSED_TEST_PATH = "dataset/ids_test_processed.csv"

RESULTS_DIR = "results"

NUM_CLIENTS = 4
ROUNDS = 10
LOCAL_EPOCHS = 3
BATCH_SIZE = 256
LEARNING_RATE = 0.001

VALIDATION_SIZE = 0.20
RANDOM_STATE = 42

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
# REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)


# ============================================================
# HEADER
# ============================================================

print("=" * 90)
print("CORRECTED FEDERATED UNSEEN-ATTACK EVALUATION")
print("=" * 90)

print(f"Device: {DEVICE}")
print(f"Clients: {NUM_CLIENTS}")
print(f"Federated rounds: {ROUNDS}")
print(f"Local epochs: {LOCAL_EPOCHS}")
print(f"Validation size: {VALIDATION_SIZE:.0%}")
print(f"Random state: {RANDOM_STATE}")


# ============================================================
# 1. LOAD DATA
# ============================================================

print("\n")
print("=" * 90)
print("LOADING DATA")
print("=" * 90)


if not os.path.exists(CLEAN_DATA_PATH):
    raise FileNotFoundError(
        f"Clean dataset not found:\n{CLEAN_DATA_PATH}"
    )

if not os.path.exists(PROCESSED_TRAIN_PATH):
    raise FileNotFoundError(
        f"Processed training dataset not found:\n"
        f"{PROCESSED_TRAIN_PATH}"
    )

if not os.path.exists(PROCESSED_TEST_PATH):
    raise FileNotFoundError(
        f"Processed testing dataset not found:\n"
        f"{PROCESSED_TEST_PATH}"
    )


clean_df = pd.read_csv(
    CLEAN_DATA_PATH
)

processed_train_df = pd.read_csv(
    PROCESSED_TRAIN_PATH
)

processed_test_df = pd.read_csv(
    PROCESSED_TEST_PATH
)


print(
    f"Clean dataset rows: {len(clean_df)}"
)

print(
    f"Processed training rows: "
    f"{len(processed_train_df)}"
)

print(
    f"Processed testing rows: "
    f"{len(processed_test_df)}"
)


# ============================================================
# 2. CHECK REQUIRED COLUMNS
# ============================================================

required_clean_columns = [
    "src_ip",
    "label",
    "type",
]

for column in required_clean_columns:

    if column not in clean_df.columns:

        raise ValueError(
            f"Clean dataset does not contain "
            f"required column: {column}"
        )


if "label" not in processed_train_df.columns:

    raise ValueError(
        "Processed training dataset does not "
        "contain 'label'."
    )


if "label" not in processed_test_df.columns:

    raise ValueError(
        "Processed testing dataset does not "
        "contain 'label'."
    )


# ============================================================
# 3. RECREATE ORIGINAL 80/20 SPLIT
# ============================================================
#
# Your earlier 04_prepare_split.py produced:
#
# Training = 152,379
# Testing  = 38,095
#
# We reproduce that split from the clean dataset so that
# src_ip and type remain available.
#
# This does NOT use the processed features for splitting.
# It only reconstructs the metadata corresponding to the
# already-created train/test datasets.
# ============================================================

print("\n")
print("=" * 90)
print("RECREATING ORIGINAL TRAIN/TEST SPLIT")
print("=" * 90)


clean_train_meta, clean_test_meta = train_test_split(
    clean_df,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=clean_df["label"]
)


clean_train_meta = clean_train_meta.reset_index(
    drop=True
)

clean_test_meta = clean_test_meta.reset_index(
    drop=True
)


print(
    f"Recreated training rows: "
    f"{len(clean_train_meta)}"
)

print(
    f"Recreated testing rows: "
    f"{len(clean_test_meta)}"
)


# ============================================================
# 4. VERIFY ALIGNMENT
# ============================================================

print("\n")
print("=" * 90)
print("VERIFYING TRAIN/TEST ALIGNMENT")
print("=" * 90)


if len(clean_train_meta) != len(processed_train_df):

    raise ValueError(
        "Training row count mismatch.\n"
        f"Clean split: {len(clean_train_meta)}\n"
        f"Processed train: {len(processed_train_df)}\n\n"
        "The processed dataset was probably created "
        "using a different split configuration."
    )


if len(clean_test_meta) != len(processed_test_df):

    raise ValueError(
        "Testing row count mismatch.\n"
        f"Clean split: {len(clean_test_meta)}\n"
        f"Processed test: {len(processed_test_df)}\n\n"
        "The processed dataset was probably created "
        "using a different split configuration."
    )


train_labels_match = np.array_equal(
    clean_train_meta["label"].astype(int).values,
    processed_train_df["label"].astype(int).values
)


test_labels_match = np.array_equal(
    clean_test_meta["label"].astype(int).values,
    processed_test_df["label"].astype(int).values
)


print(
    f"Training label alignment: "
    f"{train_labels_match}"
)

print(
    f"Testing label alignment: "
    f"{test_labels_match}"
)


if not train_labels_match:

    raise ValueError(
        "\nTraining rows are NOT aligned with "
        "the processed dataset.\n\n"
        "We will NOT continue because using mismatched "
        "attack types would invalidate the unseen-attack "
        "experiment.\n\n"
        "The train/test split parameters in "
        "04_prepare_split.py need to be checked."
    )


if not test_labels_match:

    raise ValueError(
        "\nTesting rows are NOT aligned with "
        "the processed dataset.\n\n"
        "We will NOT continue because using mismatched "
        "attack types would invalidate the unseen-attack "
        "experiment.\n\n"
        "The train/test split parameters in "
        "04_prepare_split.py need to be checked."
    )


print(
    "\nAlignment verified successfully."
)


# ============================================================
# 5. ATTACH METADATA
# ============================================================
#
# We now know that these rows correspond exactly:
#
# clean_train_meta <-> processed_train_df
# clean_test_meta  <-> processed_test_df
#
# Therefore:
#
# type    -> clean dataset
# src_ip  -> clean dataset
# label   -> processed dataset
#
# ============================================================

processed_train_df = processed_train_df.copy()
processed_test_df = processed_test_df.copy()


processed_train_df["_attack_type"] = (
    clean_train_meta["type"]
    .astype(str)
    .str.lower()
    .values
)


processed_train_df["_src_ip"] = (
    clean_train_meta["src_ip"]
    .astype(str)
    .values
)


processed_test_df["_attack_type"] = (
    clean_test_meta["type"]
    .astype(str)
    .str.lower()
    .values
)


processed_test_df["_src_ip"] = (
    clean_test_meta["src_ip"]
    .astype(str)
    .values
)


# ============================================================
# 6. IDENTIFY MODEL FEATURES
# ============================================================

MODEL_FEATURE_COLUMNS = [
    column
    for column in processed_train_df.columns
    if column not in [
        "label",
        "_attack_type",
        "_src_ip",
    ]
]


print("\n")
print("=" * 90)
print("MODEL FEATURES")
print("=" * 90)

print(
    f"Processed model features: "
    f"{len(MODEL_FEATURE_COLUMNS)}"
)


# ============================================================
# 7. HELPER FUNCTIONS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred
):
    """
    Calculate binary classification metrics,
    including false positive rate (FPR).
    """

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else float("nan")
    )

    return {
        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "f1": f1_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "fpr": fpr,
    }

def create_model(
    input_dim
):
    """
    Federated neural network.
    """

    model = nn.Sequential(

        nn.Linear(
            input_dim,
            64
        ),

        nn.ReLU(),

        nn.Linear(
            64,
            32
        ),

        nn.ReLU(),

        nn.Linear(
            32,
            1
        )
    )

    return model.to(DEVICE)


def predict(
    model,
    X
):
    """
    Generate binary predictions.
    """

    model.eval()

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    ).to(DEVICE)


    with torch.no_grad():

        logits = model(
            X_tensor
        )

        probabilities = torch.sigmoid(
            logits
        )

        predictions = (
            probabilities >= 0.5
        ).int()

    return (
        predictions
        .cpu()
        .numpy()
        .ravel()
    )


def train_local_model(
    global_state,
    X_client,
    y_client,
    input_dim
):
    """
    Train one federated client.
    """

    local_model = create_model(
        input_dim
    )


    local_model.load_state_dict(
        global_state
    )


    local_model.train()


    X_tensor = torch.tensor(
        X_client,
        dtype=torch.float32
    )


    y_tensor = torch.tensor(
        y_client,
        dtype=torch.float32
    ).reshape(
        -1,
        1
    )


    dataset = TensorDataset(
        X_tensor,
        y_tensor
    )


    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )


    # --------------------------------------------------------
    # CLASS WEIGHT
    # --------------------------------------------------------

    positive_count = np.sum(
        y_client == 1
    )

    negative_count = np.sum(
        y_client == 0
    )


    if (
        positive_count > 0
        and negative_count > 0
    ):

        positive_weight = (
            negative_count
            /
            positive_count
        )

    else:

        positive_weight = 1.0


    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            [positive_weight],
            dtype=torch.float32,
            device=DEVICE
        )
    )


    optimizer = torch.optim.Adam(
        local_model.parameters(),
        lr=LEARNING_RATE
    )


    # --------------------------------------------------------
    # LOCAL EPOCHS
    # --------------------------------------------------------

    for epoch in range(
        LOCAL_EPOCHS
    ):

        for batch_X, batch_y in loader:

            batch_X = batch_X.to(
                DEVICE
            )

            batch_y = batch_y.to(
                DEVICE
            )


            optimizer.zero_grad()


            logits = local_model(
                batch_X
            )


            loss = criterion(
                logits,
                batch_y
            )


            loss.backward()


            optimizer.step()


    return (
        local_model.state_dict(),
        len(X_client)
    )


def fedavg(
    client_states,
    client_sizes
):
    """
    Weighted Federated Averaging.
    """

    total_size = sum(
        client_sizes
    )


    global_state = {}


    for key in client_states[0].keys():

        weighted_state = (
            client_states[0][key]
            *
            (
                client_sizes[0]
                /
                total_size
            )
        )


        for i in range(
            1,
            len(client_states)
        ):

            weighted_state += (
                client_states[i][key]
                *
                (
                    client_sizes[i]
                    /
                    total_size
                )
            )


        global_state[key] = (
            weighted_state
        )


    return global_state


def create_clients(
    X,
    y,
    source_ids,
    num_clients
):
    """
    Simulate federated clients using source IP.

    src_ip is ONLY used for client assignment.
    It is NOT used as a model feature.
    """

    unique_sources = np.unique(
        source_ids
    )


    rng = np.random.default_rng(
        RANDOM_STATE
    )


    shuffled_sources = (
        unique_sources.copy()
    )


    rng.shuffle(
        shuffled_sources
    )


    source_groups = np.array_split(
        shuffled_sources,
        num_clients
    )


    clients = []


    for group in source_groups:

        mask = np.isin(
            source_ids,
            group
        )


        client_X = X[
            mask
        ]


        client_y = y[
            mask
        ]


        clients.append(
            (
                client_X,
                client_y
            )
        )


    return clients


# ============================================================
# 8. RESULT STORAGE
# ============================================================

all_final_results = []

all_round_results = []


# ============================================================
# 9. RUN ONE EXPERIMENT PER HELD-OUT ATTACK
# ============================================================

for held_out_attack in ATTACK_TYPES:

    print("\n")
    print("=" * 90)

    print(
        f"HELD-OUT ATTACK: "
        f"{held_out_attack.upper()}"
    )

    print("=" * 90)


    # ========================================================
    # REMOVE HELD-OUT ATTACK
    # ========================================================

    known_pool = processed_train_df[
        processed_train_df["_attack_type"]
        !=
        held_out_attack
    ].copy()


    held_out_train_rows = (
        len(processed_train_df)
        -
        len(known_pool)
    )


    print(
        f"Known training rows: "
        f"{len(known_pool)}"
    )

    print(
        f"Held-out attack rows removed "
        f"from training: "
        f"{held_out_train_rows}"
    )


    # ========================================================
    # TRAIN / VALIDATION SPLIT
    # ========================================================
    #
    # IMPORTANT:
    #
    # Held-out attack is already removed.
    #
    # Therefore validation contains:
    #
    # normal + known attacks
    #
    # but NEVER the held-out attack.
    # ========================================================

    train_pool, validation_pool = train_test_split(

        known_pool,

        test_size=VALIDATION_SIZE,

        random_state=RANDOM_STATE,

        stratify=known_pool["label"]
    )


    train_pool = train_pool.reset_index(
        drop=True
    )


    validation_pool = (
        validation_pool
        .reset_index(
            drop=True
        )
    )


    print(
        f"Federated training rows: "
        f"{len(train_pool)}"
    )

    print(
        f"Validation rows: "
        f"{len(validation_pool)}"
    )


    # ========================================================
    # PREPARE MODEL ARRAYS
    # ========================================================

    X_train = (
        train_pool[
            MODEL_FEATURE_COLUMNS
        ]
        .values
        .astype(np.float32)
    )


    y_train = (
        train_pool[
            "label"
        ]
        .astype(int)
        .values
    )


    X_validation = (
        validation_pool[
            MODEL_FEATURE_COLUMNS
        ]
        .values
        .astype(np.float32)
    )


    y_validation = (
        validation_pool[
            "label"
        ]
        .astype(int)
        .values
    )


    # ========================================================
    # SOURCE IDS
    # ========================================================

    source_ids = (
        train_pool[
            "_src_ip"
        ]
        .astype(str)
        .values
    )


    # ========================================================
    # CREATE FEDERATED CLIENTS
    # ========================================================

    clients = create_clients(

        X_train,

        y_train,

        source_ids,

        NUM_CLIENTS
    )


    print("\nClient sizes:")


    for client_number, (
        client_X,
        client_y
    ) in enumerate(
        clients,
        start=1
    ):

        print(
            f"Client {client_number}: "
            f"{len(client_X)} samples"
        )


    # ========================================================
    # INITIAL GLOBAL MODEL
    # ========================================================

    input_dim = X_train.shape[1]


    global_model = create_model(
        input_dim
    )


    global_state = (
        global_model.state_dict()
    )


    # ========================================================
    # BEST VALIDATION MODEL
    # ========================================================

    best_validation_f1 = -1.0

    best_round = None

    best_global_state = None

    best_validation_metrics = None


    # ========================================================
    # FEDERATED TRAINING
    # ========================================================

    for round_number in range(
        1,
        ROUNDS + 1
    ):

        print("\n")
        print(
            f"ROUND {round_number}/{ROUNDS}"
        )


        client_states = []

        client_sizes = []


        # ----------------------------------------------------
        # LOCAL CLIENT TRAINING
        # ----------------------------------------------------

        for client_number, (
            client_X,
            client_y
        ) in enumerate(
            clients,
            start=1
        ):

            state, size = (
                train_local_model(

                    global_state,

                    client_X,

                    client_y,

                    input_dim
                )
            )


            client_states.append(
                state
            )


            client_sizes.append(
                size
            )


        # ----------------------------------------------------
        # FEDAVG
        # ----------------------------------------------------

        global_state = fedavg(

            client_states,

            client_sizes
        )


        global_model.load_state_dict(
            global_state
        )


        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        validation_predictions = predict(

            global_model,

            X_validation
        )


        validation_metrics = calculate_metrics(

            y_validation,

            validation_predictions
        )


        print(
            f"Validation Accuracy : "
            f"{validation_metrics['accuracy']:.4f}"
        )


        print(
            f"Validation Precision: "
            f"{validation_metrics['precision']:.4f}"
        )


        print(
            f"Validation Recall   : "
            f"{validation_metrics['recall']:.4f}"
        )


        print(
            f"Validation F1       : "
            f"{validation_metrics['f1']:.4f}"
        )


        # ----------------------------------------------------
        # SAVE ROUND HISTORY
        # ----------------------------------------------------

        all_round_results.append(

            {
                "Held_Out_Attack":
                    held_out_attack,

                "Round":
                    round_number,

                "Validation_Accuracy":
                    validation_metrics[
                        "accuracy"
                    ],

                "Validation_Precision":
                    validation_metrics[
                        "precision"
                    ],

                "Validation_Recall":
                    validation_metrics[
                        "recall"
                    ],

                "Validation_F1":
                    validation_metrics[
                        "f1"
                    ],
                    
                    "Validation_FPR":
    validation_metrics[
        "fpr"
    ],
            }
        )


        # ----------------------------------------------------
        # SELECT BEST ROUND
        # ----------------------------------------------------
        #
        # CRITICAL:
        #
        # The held-out attack is NOT examined here.
        #
        # Only validation F1 is used.
        # ----------------------------------------------------

        if (
            validation_metrics["f1"]
            >
            best_validation_f1
        ):

            best_validation_f1 = (
                validation_metrics["f1"]
            )


            best_round = (
                round_number
            )


            best_global_state = {

                key:
                    value.detach()
                    .cpu()
                    .clone()

                for key, value
                in global_state.items()
            }


            best_validation_metrics = (
                validation_metrics.copy()
            )


    # ========================================================
    # RESTORE BEST MODEL
    # ========================================================

    global_model.load_state_dict(
        best_global_state
    )


    print("\n")
    print(
        "-" * 90
    )


    print(
        f"BEST ROUND: {best_round}"
    )


    print(
        f"BEST VALIDATION F1: "
        f"{best_validation_f1:.4f}"
    )


    # ========================================================
    # FINAL HELD-OUT ATTACK TEST
    # ========================================================
    #
    # IMPORTANT:
    #
    # The held-out attack has NOT been used for:
    #
    # - training
    # - validation
    # - round selection
    #
    # It is evaluated NOW.
    # ========================================================

    held_out_test_df = processed_test_df[
        processed_test_df["_attack_type"]
        ==
        held_out_attack
    ].copy()


    print(
        f"\nHeld-out attack test samples: "
        f"{len(held_out_test_df)}"
    )


    if len(held_out_test_df) == 0:

        raise ValueError(
            f"No held-out test samples found "
            f"for attack: {held_out_attack}"
        )


    X_held_out = (
        held_out_test_df[
            MODEL_FEATURE_COLUMNS
        ]
        .values
        .astype(np.float32)
    )


    y_held_out = (
        held_out_test_df[
            "label"
        ]
        .astype(int)
        .values
    )


    held_out_predictions = predict(

        global_model,

        X_held_out
    )


    held_out_metrics = calculate_metrics(

        y_held_out,

        held_out_predictions
    )


    # ========================================================
    # OVERALL FINAL TEST
    # ========================================================
    #
    # Normal test traffic + held-out attack.
    #
    # This gives the overall binary performance.
    # ========================================================

    normal_test_df = processed_test_df[
        processed_test_df["label"] == 0
    ].copy()


    final_test_df = pd.concat(

        [
            normal_test_df,

            held_out_test_df
        ],

        ignore_index=True
    )


    X_final_test = (
        final_test_df[
            MODEL_FEATURE_COLUMNS
        ]
        .values
        .astype(np.float32)
    )


    y_final_test = (
        final_test_df[
            "label"
        ]
        .astype(int)
        .values
    )


    final_predictions = predict(

        global_model,

        X_final_test
    )


    final_metrics = calculate_metrics(

        y_final_test,

        final_predictions
    )


    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print("\n")
    print("=" * 90)

    print(
        f"FINAL HELD-OUT RESULTS: "
        f"{held_out_attack.upper()}"
    )

    print("=" * 90)


    print(
        f"Selected Round       : "
        f"{best_round}"
    )


    print(
        f"Validation F1        : "
        f"{best_validation_metrics['f1']:.4f}"
    )


    print("\nHeld-out attack:")


    print(
        f"Recall               : "
        f"{held_out_metrics['recall']:.4f}"
    )


    print(
        f"Precision            : "
        f"{held_out_metrics['precision']:.4f}"
    )


    print(
        f"F1                   : "
        f"{held_out_metrics['f1']:.4f}"
    )


    print("\nOverall final test:")


    print(
        f"Accuracy             : "
        f"{final_metrics['accuracy']:.4f}"
    )


    print(
        f"Precision            : "
        f"{final_metrics['precision']:.4f}"
    )


    print(
        f"Recall               : "
        f"{final_metrics['recall']:.4f}"
    )


    print(
        f"F1                   : "
        f"{final_metrics['f1']:.4f}"
    )


    # ========================================================
    # SAVE RESULT
    # ========================================================

    all_final_results.append(

        {

            "Held_Out_Attack":
                held_out_attack,

            "Held_Out_Attack_Samples":
                len(held_out_test_df),

            "Selected_Round":
                best_round,

            "Validation_Accuracy":
                best_validation_metrics[
                    "accuracy"
                ],

            "Validation_Precision":
                best_validation_metrics[
                    "precision"
                ],

            "Validation_Recall":
                best_validation_metrics[
                    "recall"
                ],

            "Validation_F1":
    best_validation_metrics[
        "f1"
    ],

"Validation_FPR":
    best_validation_metrics[
        "fpr"
    ],

"Final_Accuracy":
    final_metrics[
        "accuracy"
    ],

            "Final_Precision":
                final_metrics[
                    "precision"
                ],

            "Final_Recall":
                final_metrics[
                    "recall"
                ],

            "Final_F1":
    final_metrics[
        "f1"
    ],

"Final_FPR":
    final_metrics[
        "fpr"
    ],

"Held_Out_Attack_Recall":
                held_out_metrics[
                    "recall"
                ],

            "Held_Out_Attack_Precision":
                held_out_metrics[
                    "precision"
                ],
"Held_Out_Attack_F1":
    held_out_metrics[
        "f1"
    ],

        }
    )


# ============================================================
# SAVE ROUND HISTORY
# ============================================================

round_history_df = pd.DataFrame(
    all_round_results
)


round_history_path = (
    "results/"
    "corrected_federated_unseen_attack_round_history.csv"
)


round_history_df.to_csv(

    round_history_path,

    index=False
)


# ============================================================
# SAVE FINAL RESULTS
# ============================================================

final_results_df = pd.DataFrame(
    all_final_results
)


final_results_path = (
    "results/"
    "corrected_federated_unseen_attack_results.csv"
)


final_results_df.to_csv(

    final_results_path,

    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 100)

print(
    "CORRECTED FEDERATED UNSEEN-ATTACK "
    "EVALUATION COMPLETE"
)

print("=" * 100)


print("\n")


print(
    final_results_df[
        [
            "Held_Out_Attack",
            "Held_Out_Attack_Samples",
            "Selected_Round",
            "Validation_F1",
            "Held_Out_Attack_Recall",
            "Held_Out_Attack_Precision",
            "Held_Out_Attack_F1",
        ]
    ].to_string(
        index=False,
        float_format=lambda x:
            f"{x:.4f}"
    )
)


print("\n")
print("Results saved to:")

print(
    final_results_path
)

print(
    round_history_path
)


print("\n")
print("=" * 100)

print(
    "METHODOLOGY CHECK"
)

print("=" * 100)

print(
    "Held-out attacks were excluded from federated training."
)

print(
    "Held-out attacks were excluded from validation."
)

print(
    "Best federated round was selected using validation F1 only."
)

print(
    "Held-out attacks were evaluated only after round selection."
)

print("=" * 100)