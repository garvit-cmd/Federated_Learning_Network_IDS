import os
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS_DIR = "results"
FIGURES_DIR = "results/figures"


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    FIGURES_DIR,
    exist_ok=True
)


# ============================================================
# LOAD FINAL FEDERATED UNSEEN-ATTACK RESULTS
# ============================================================

final_unseen_path = (
    "results/corrected_federated_unseen_attack_results.csv"
)

if not os.path.exists(final_unseen_path):

    raise FileNotFoundError(
        "Could not find:\n"
        + final_unseen_path
        + "\n\n"
        "Run src/17_final_unseen_attack_evaluation.py first."
    )


unseen_df = pd.read_csv(
    final_unseen_path
)


# ============================================================
# LOAD FEDERATED ROUND HISTORY
# ============================================================

round_history_path = (
    "results/corrected_federated_unseen_attack_round_history.csv"
)

if os.path.exists(round_history_path):

    round_df = pd.read_csv(
        round_history_path
    )

else:

    round_df = pd.DataFrame()


# ============================================================
# LOAD ABLATION RESULTS
# ============================================================

ablation_path = (
    "results/ablation_results.csv"
)


if os.path.exists(ablation_path):

    ablation_df = pd.read_csv(
        ablation_path
    )

else:

    ablation_df = pd.DataFrame()


# ============================================================
# LOAD PREVIOUS GENERALIZATION RESULTS
# ============================================================

generalization_path = (
    "results/generalization_results.csv"
)


if os.path.exists(generalization_path):

    generalization_df = pd.read_csv(
        generalization_path
    )

else:

    generalization_df = pd.DataFrame()


# ============================================================
# 1. FINAL HELD-OUT ATTACK TABLE
# ============================================================

print("\n")
print("=" * 100)

print(
    "FINAL HELD-OUT ATTACK GENERALIZATION"
)

print("=" * 100)


generalization_columns = [
    "Held_Out_Attack",
    "Held_Out_Attack_Samples",
    "Selected_Round",
    "Validation_F1",
    "Validation_FPR",
    "Final_Accuracy",
    "Final_Precision",
    "Final_Recall",
    "Final_F1",
    "Final_FPR",
    "Held_Out_Attack_Recall",
    "Held_Out_Attack_Precision",
    "Held_Out_Attack_F1",
]


available_columns = [
    column
    for column in generalization_columns
    if column in unseen_df.columns
]


final_generalization = (
    unseen_df[
        available_columns
    ]
    .copy()
)


final_generalization = (
    final_generalization
    .sort_values(
        "Held_Out_Attack_Recall",
        ascending=False
    )
    .reset_index(
        drop=True
    )
)


print(
    final_generalization.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.4f}"
    )
)


final_generalization.to_csv(
    "results/final_attack_generalization.csv",
    index=False
)


# ============================================================
# 2. BEST AND WORST GENERALIZATION
# ============================================================

best_attack = (
    final_generalization
    .iloc[0]
)

worst_attack = (
    final_generalization
    .iloc[-1]
)


print("\n")
print("=" * 80)

print(
    "GENERALIZATION SUMMARY"
)

print("=" * 80)

print(
    f"Best unseen-attack generalization: "
    f"{best_attack['Held_Out_Attack']} "
    f"({best_attack['Held_Out_Attack_Recall']:.4f} recall)"
)

print(
    f"Worst unseen-attack generalization: "
    f"{worst_attack['Held_Out_Attack']} "
    f"({worst_attack['Held_Out_Attack_Recall']:.4f} recall)"
)


# ============================================================
# 3. MODEL COMPARISON
# ============================================================
#
# These values come from the experiments already completed.
#
# Centralized Random Forest:
# Accuracy  = 0.9987
# Precision = 0.9990
# Recall    = 0.9993
# F1        = 0.9992
#
# Centralized Neural Network:
# Accuracy  = 0.9496
# Precision = 0.9869
# Recall    = 0.9479
# F1        = 0.9670
#
# Federated Neural Network:
# Round 7:
# Accuracy  = 0.9327
# Precision = 0.9667
# Recall    = 0.9453
# F1        = 0.9564
#
# ============================================================


model_comparison = pd.DataFrame(

    [

        {
            "Model":
                "Centralized Random Forest",

            "Accuracy":
                0.9987,

            "Precision":
                0.9990,

            "Recall":
                0.9993,

            "F1":
                0.9992,
        },

        {
            "Model":
                "Centralized Neural Network",

            "Accuracy":
                0.9496,

            "Precision":
                0.9869,

            "Recall":
                0.9479,

            "F1":
                0.9670,
        },

        {
            "Model":
                "Federated Neural Network",

            "Accuracy":
                0.9327,

            "Precision":
                0.9667,

            "Recall":
                0.9453,

            "F1":
                0.9564,
        },
    ]
)


print("\n")
print("=" * 80)

print(
    "FINAL MODEL COMPARISON"
)

print("=" * 80)

print(
    model_comparison.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.4f}"
    )
)


model_comparison.to_csv(
    "results/final_model_comparison.csv",
    index=False
)


# ============================================================
# 4. FEDERATED ROUND PERFORMANCE
# ============================================================

if not round_df.empty:

    print("\n")
    print("=" * 80)

    print(
        "FEDERATED ROUND PERFORMANCE"
    )

    print("=" * 80)

    # Average performance across all held-out-attack
    # experiments for each round.

    round_summary = (
        round_df
        .groupby(
            "Round",
            as_index=False
        )
        [
            [
    "Validation_Accuracy",
    "Validation_Precision",
    "Validation_Recall",
    "Validation_F1",
    "Validation_FPR",
]
        ]
        .mean()
    )

    print(
        round_summary.to_string(
            index=False,
            float_format=lambda x:
                f"{x:.4f}"
        )
    )

    round_summary.to_csv(
        "results/final_round_performance.csv",
        index=False
    )

else:

    round_summary = pd.DataFrame()

    print(
        "\nRound history file was not found."
    )


# ============================================================
# 5. FIGURE 1 — HELD-OUT ATTACK RECALL
# ============================================================

plt.figure(
    figsize=(11, 6)
)

plt.bar(
    final_generalization[
        "Held_Out_Attack"
    ],
    final_generalization[
        "Held_Out_Attack_Recall"
    ]
)

plt.xlabel(
    "Held-Out Attack"
)

plt.ylabel(
    "Recall"
)

plt.title(
    "Federated IDS Generalization to Unseen Attacks"
)

plt.ylim(
    0,
    1.05
)

plt.xticks(
    rotation=30
)

plt.tight_layout()

plt.savefig(
    "results/figures/held_out_recall.png",
    dpi=300
)

plt.close()


# ============================================================
# 6. FIGURE 2 — HELD-OUT ATTACK F1
# ============================================================

plt.figure(
    figsize=(11, 6)
)

plt.bar(
    final_generalization[
        "Held_Out_Attack"
    ],
    final_generalization[
        "Held_Out_Attack_F1"
    ]
)

plt.xlabel(
    "Held-Out Attack"
)

plt.ylabel(
    "F1 Score"
)

plt.title(
    "Federated IDS F1 Score on Unseen Attacks"
)

plt.ylim(
    0,
    1.05
)

plt.xticks(
    rotation=30
)

plt.tight_layout()

plt.savefig(
    "results/figures/held_out_f1.png",
    dpi=300
)

plt.close()


# ============================================================
# 7. FIGURE 3 — FEDERATED ROUND PERFORMANCE
# ============================================================

if not round_summary.empty:

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        round_summary[
            "Round"
        ],
        round_summary[
            "Validation_F1"
        ],
        marker="o"
    )

    plt.xlabel(
        "Federated Round"
    )

    plt.ylabel(
        "Mean Validation F1"
    )

    plt.title(
        "Federated Learning Validation Performance Across Rounds"
    )

    plt.xticks(
        round_summary[
            "Round"
        ]
    )

    plt.ylim(
        0,
        1.05
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        "results/figures/federated_round_performance.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 8. FIGURE 4 — MODEL COMPARISON
# ============================================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
]


x = range(
    len(metrics)
)

width = 0.25


plt.figure(
    figsize=(11, 6)
)


for index, row in model_comparison.iterrows():

    positions = [
        value
        +
        (
            index
            -
            1
        )
        *
        width
        for value in x
    ]

    plt.bar(
        positions,
        [
            row[metric]
            for metric in metrics
        ],
        width=width,
        label=row["Model"]
    )


plt.xlabel(
    "Metric"
)

plt.ylabel(
    "Score"
)

plt.title(
    "Centralized and Federated IDS Performance Comparison"
)

plt.xticks(
    list(x),
    metrics
)

plt.ylim(
    0,
    1.05
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "results/figures/model_comparison.png",
    dpi=300
)

plt.close()


# ============================================================
# 9. ABLATION SUMMARY
# ============================================================

if not ablation_df.empty:

    print("\n")
    print("=" * 80)

    print(
        "ABLATION RESULTS"
    )

    print("=" * 80)

    print(
        ablation_df.to_string(
            index=False
        )
    )


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 100)

print(
    "FINAL RESULTS PACKAGE CREATED"
)

print("=" * 100)


print(
    "\nCSV files:"
)

print(
    "results/final_model_comparison.csv"
)

print(
    "results/final_attack_generalization.csv"
)

print(
    "results/final_round_performance.csv"
)


print(
    "\nFigures:"
)

print(
    "results/figures/held_out_recall.png"
)

print(
    "results/figures/held_out_f1.png"
)

print(
    "results/figures/federated_round_performance.png"
)

print(
    "results/figures/model_comparison.png"
)


print("\n")
print(
    "All final results have been organized successfully."
)

print("=" * 100)