import pandas as pd


file_path = "dataset/train_test_network_clean.csv"

print("Loading cleaned TON_IoT dataset...")

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Rows:", len(df))
print("Columns:", len(df.columns))



normal = df[df["label"] == 0]
attack = df[df["label"] == 1]

print("\n========== CLASS COUNTS ==========")
print("Normal records:", len(normal))
print("Attack records:", len(attack))



numeric_features = [
    "src_port",
    "dst_port",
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


print("\n========== NUMERICAL FEATURE ANALYSIS ==========")

for feature in numeric_features:

    normal_mean = normal[feature].mean()
    attack_mean = attack[feature].mean()

    normal_median = normal[feature].median()
    attack_median = attack[feature].median()

    print(f"\n{feature}")
    print(f"  Normal mean:   {normal_mean:.4f}")
    print(f"  Attack mean:   {attack_mean:.4f}")
    print(f"  Normal median: {normal_median:.4f}")
    print(f"  Attack median: {attack_median:.4f}")



categorical_features = [
    "proto",
    "service",
    "conn_state",
    "dns_AA",
    "dns_RD",
    "dns_RA",
    "dns_rejected",
]


print("\n========== CATEGORICAL FEATURE ANALYSIS ==========")

for feature in categorical_features:

    print(f"\n--- {feature} ---")

    distribution = pd.crosstab(
        df[feature],
        df["label"],
        normalize="index"
    ) * 100

    print(distribution.round(2))



print("\n========== ATTACK TYPE DISTRIBUTION ==========")

print(df["type"].value_counts())


summary = []

for feature in numeric_features:

    summary.append({
        "feature": feature,
        "normal_mean": normal[feature].mean(),
        "attack_mean": attack[feature].mean(),
        "normal_median": normal[feature].median(),
        "attack_median": attack[feature].median(),
    })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    "results/numeric_feature_summary.csv",
    index=False
)

print("\nFeature analysis completed.")
print("Summary saved to: results/numeric_feature_summary.csv")