# Federated Learning for Network Intrusion Detection and Unseen-Attack Generalization

## Overview

This project investigates the use of **Federated Learning (FL)** for network intrusion detection, with a particular focus on how well a federated neural-network model can generalize to attack types that were not seen during training.

The project uses a **held-out attack evaluation methodology**. For each experiment, one attack category is excluded from federated training and validation. The best federated round is selected using validation F1-score, and the selected model is then evaluated on the previously unseen attack.

The project also evaluates Accuracy, Precision, Recall, F1-score, and **False Positive Rate (FPR)** to provide a broader assessment of intrusion-detection performance.

## Objective

The main objectives are:

1. Build a neural-network-based network intrusion detection model.
2. Train the model using a simulated federated-learning environment.
3. Evaluate whether the federated model can detect attack categories that were completely unseen during training and validation.
4. Analyze model performance using Accuracy, Precision, Recall, F1-score, and False Positive Rate.
5. Compare federated performance with centralized baseline models.

---

## Methodology

The project uses a feed-forward neural network trained through a simulated federated-learning environment.

Four clients are simulated by partitioning the network traffic data according to source IP information. The source IP is used for client assignment but is not used as a predictive feature by the model.

Each client trains a local copy of the neural network. After local training, the client model parameters are sent to the central server, where they are combined using **weighted Federated Averaging (FedAvg)**.

### Federated Training Configuration

| Parameter | Value |
|---|---:|
| Number of clients | 4 |
| Federated rounds | 10 |
| Local epochs | 3 |
| Batch size | 256 |
| Learning rate | 0.001 |
| Aggregation method | Weighted FedAvg |

### Neural Network

The federated model is a feed-forward neural network with the following structure:

```text
Input Features
      |
      v
Dense Layer (64)
      |
     ReLU
      |
      v
Dense Layer (32)
      |
     ReLU
      |
      v
Output Layer (1)
      |
Binary Classification
```

The model performs binary classification of network traffic as normal or attack.

---

## Unseen-Attack Evaluation

A key part of the project is evaluating whether the model can generalize to attacks that were not present during training.

For each experiment, one attack category is treated as a **held-out attack**.

The held-out attack is:

1. Excluded from federated training.
2. Excluded from validation.
3. Not used when selecting the best federated round.
4. Evaluated only after the best round has been selected.

The best federated round is selected using **validation F1-score**.

The selected model is then evaluated on the previously unseen attack.

This provides a more challenging evaluation than testing only on attack categories that were already present during training.

---

## Evaluation Metrics

The project uses multiple metrics to evaluate model performance.

### Accuracy

Measures the proportion of all predictions that are correct.

### Precision

Measures the proportion of samples predicted as attacks that are actually attacks.

### Recall

Measures the proportion of actual attacks that are successfully detected.

### F1-score

The harmonic mean of precision and recall.

### False Positive Rate

FPR measures the proportion of benign samples that are incorrectly classified as attacks.

FPR is included in validation and final evaluation to provide additional information about false alarms.

---

## Results

The final experiments compare centralized and federated models and evaluate generalization to attack categories that were excluded from training.

### Centralized vs Federated Models

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Centralized Random Forest | 0.9987 | 0.9990 | 0.9993 | 0.9992 |
| Centralized Neural Network | 0.9496 | 0.9869 | 0.9479 | 0.9670 |
| Federated Neural Network | 0.9327 | 0.9667 | 0.9453 | 0.9564 |

The centralized Random Forest achieves the highest overall performance in this comparison.

The federated neural network performs below the centralized models, illustrating that federated training introduces trade-offs compared with centralized training.

The purpose of the project is not to claim that federated learning automatically produces the highest classification accuracy, but to investigate its performance in a distributed training setting and, in particular, its ability to generalize to unseen attacks.

### Unseen-Attack Generalization

| Held-Out Attack | Recall | Precision | F1 |
|---|---:|---:|---:|
| Injection | 1.0000 | 1.0000 | 1.0000 |
| Password | 0.9995 | 1.0000 | 0.9997 |
| Backdoor | 0.9926 | 1.0000 | 0.9963 |
| MITM | 0.9567 | 1.0000 | 0.9779 |
| DDoS | 0.9504 | 1.0000 | 0.9746 |
| Scanning | 0.9178 | 1.0000 | 0.9571 |
| XSS | 0.8763 | 1.0000 | 0.9341 |
| Ransomware | 0.7442 | 1.0000 | 0.8534 |
| DoS | 0.0914 | 1.0000 | 0.1674 |

### Key Findings

The results show that unseen-attack generalization varies substantially between attack categories.

The strongest result was obtained for **Injection**, with an unseen-attack recall of **1.0000** and F1-score of **1.0000**.

The weakest result was obtained for **DoS**, with an unseen-attack recall of **0.0914** and F1-score of **0.1674**.

This demonstrates that strong overall classification performance does not necessarily mean that a model will generalize equally well to previously unseen attack types.

### False Positive Rate

FPR was included in the validation and final evaluation to measure how frequently benign traffic was incorrectly classified as malicious.

The final FPR varied across the held-out attack experiments. This shows why intrusion-detection performance should be evaluated using multiple metrics rather than relying only on accuracy or recall.

---

## Limitations

The current implementation has several limitations:

1. **Simulated federated environment**  
   The federated clients are simulated on a single machine rather than deployed across physically separate organizations or devices.

2. **Dataset dependency**  
   Results depend on the characteristics and distribution of the dataset used in the experiments.

3. **Uneven unseen-attack generalization**  
   The model performs very differently across unseen attack categories. In particular, unseen DoS detection is weak.

4. **Binary classification**  
   The primary neural network performs binary normal-versus-attack classification rather than directly classifying every attack category.

5. **No live deployment**  
   The current implementation evaluates network traffic from datasets rather than operating as a real-time network monitoring system.

6. **No formal privacy mechanism**  
   The project uses federated learning, but does not currently implement or experimentally evaluate mechanisms such as differential privacy or secure aggregation.

---

## Future Work

Possible directions for extending the project include:

- Investigating the poor generalization observed for unseen DoS attacks.
- Testing the approach on additional intrusion-detection datasets.
- Evaluating more realistic non-IID client distributions.
- Deploying federated training across real devices or separate environments.
- Exploring multiclass attack classification.
- Testing additional federated optimization methods.
- Investigating explainable AI techniques for intrusion detection.
- Adding differential privacy or secure aggregation.
- Evaluating the model on streaming or real-time network traffic.
- Studying robustness against adversarial or poisoned client updates.

---

## Project Structure

```text
Federated_Healthcare_IDS/
│
├── src/
│   ├── 01_inspect_dataset.py
│   ├── 02_feature_analysis.py
│   ├── 03_deep_feature_analysis.py
│   ├── 04_prepare_split.py
│   ├── 05_preprocess.py
│   ├── 06_train_baseline.py
│   ├── 07_ablation_experiment.py
│   ├── 08_generalization_test.py
│   ├── 09_error_analysis.py
│   ├── 10_false_negative_analysis.py
│   ├── 11_false_negative_distribution.py
│   ├── 12_log_feature_experiment.py
│   ├── 13_full_generalization_comparison.py
│   ├── 15_centralized_nn_control.py
│   ├── 16_federated_unseen_attack_test.py
│   ├── 16_federated_unseen_attack_test_baseline.py
│   ├── 17_final_unseen_attack_evaluation.py
│   ├── 18_generate_final_results.py
│   └── 18_generate_final_results_baseline.py
│
├── dataset/
│
├── models/
│
├── results/
│   ├── final_model_comparison.csv
│   ├── final_attack_generalization.csv
│   ├── final_round_performance.csv
│   └── figures/
│       ├── federated_round_performance.png
│       ├── held_out_f1.png
│       ├── held_out_recall.png
│       └── model_comparison.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Dataset

The raw and processed dataset files are not included in the GitHub repository because of their size and potential redistribution or licensing restrictions.

The required dataset files should be placed inside the `dataset/` directory before running the preprocessing and training scripts.

---

## Models

Generated model files are excluded from version control. They can be recreated by running the appropriate training scripts.

---

## Installation

### 1. Create a virtual environment

```bash
python -m venv .venv
```

### 2. Activate the virtual environment

#### Windows PowerShell

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install the required dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Final Evaluation

After installing the dependencies and placing the required dataset files in the `dataset/` directory, the final unseen-attack experiment can be run with:

```powershell
python src/16_federated_unseen_attack_test.py
```

The final results package can then be generated with:

```powershell
python src/18_generate_final_results.py
```

The generated results include:

```text
results/final_model_comparison.csv
results/final_attack_generalization.csv
results/final_round_performance.csv
```

The generated figures include:

```text
results/figures/federated_round_performance.png
results/figures/held_out_f1.png
results/figures/held_out_recall.png
results/figures/model_comparison.png
```

---

## Research Focus

The central research question explored by this project is:

> How well can a federated neural-network intrusion detection model generalize to attack categories that were completely unseen during training and validation?

The experiments show that the model can generalize strongly to several unseen attacks, while also revealing significant weaknesses for specific attack categories.

This highlights the importance of evaluating intrusion detection systems not only on conventional in-distribution performance, but also on their ability to handle previously unseen attack patterns.

---

## Reproducibility

The repository includes the source code, dependency specification, and final experimental results.

Large dataset files and generated model binaries are excluded from version control.

The exact dataset source and redistribution requirements should be checked before obtaining or redistributing the dataset.

---

## Disclaimer

This project is intended for academic research, experimentation, and defensive cybersecurity purposes.

All experiments should be conducted using authorized datasets and systems.