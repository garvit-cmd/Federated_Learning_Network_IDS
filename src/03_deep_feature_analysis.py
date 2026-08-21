import pandas as pd

# -------------------------------------------------
# 1. Load cleaned dataset
# -------------------------------------------------

file_path = "dataset/train_test_network_clean.csv"

print("Loading cleaned TON_IoT dataset...")

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")


# -------------------------------------------------
# 2. Inspect important DNS values
# -------------------------------------------------

dns_features = [
    "dns_qclass",
    "dns_qtype",
    "dns_rcode"
]

print("\n========== DNS VALUE COUNTS ==========")

for feature in dns_features:
    print(f"\n--- {feature} ---")
    print(df[feature].value_counts().sort_index())


# -------------------------------------------------
# 3. Inspect protocol values
# -------------------------------------------------

print("\n========== PROTOCOL VALUES ==========")

print(df["proto"].value_counts())


# -------------------------------------------------
# 4. Inspect service values
# -------------------------------------------------

print("\n========== SERVICE VALUES ==========")

print(df["service"].value_counts())


# -------------------------------------------------
# 5. Inspect connection states
# -------------------------------------------------

print("\n========== CONNECTION STATES ==========")

print(df["conn_state"].value_counts())


# -------------------------------------------------
# 6. Inspect most common destination ports
# -------------------------------------------------

print("\n========== TOP DESTINATION PORTS ==========")

print(df["dst_port"].value_counts().head(20))


# -------------------------------------------------
# 7. Attack rate for destination ports
# -------------------------------------------------

print("\n========== ATTACK RATE BY DESTINATION PORT ==========")

port_analysis = (
    df.groupby("dst_port")["label"]
    .agg(
        records="count",
        attack_rate="mean"
    )
    .sort_values("records", ascending=False)
    .head(20)
)

port_analysis["attack_rate"] *= 100

print(port_analysis.round(2))


# -------------------------------------------------
# 8. Attack rate by protocol
# -------------------------------------------------

print("\n========== ATTACK RATE BY PROTOCOL ==========")

proto_analysis = (
    df.groupby("proto")["label"]
    .agg(
        records="count",
        attack_rate="mean"
    )
)

proto_analysis["attack_rate"] *= 100

print(proto_analysis.round(2))


# -------------------------------------------------
# 9. Attack rate by service
# -------------------------------------------------

print("\n========== ATTACK RATE BY SERVICE ==========")

service_analysis = (
    df.groupby("service")["label"]
    .agg(
        records="count",
        attack_rate="mean"
    )
)

service_analysis["attack_rate"] *= 100

print(service_analysis.round(2))


# -------------------------------------------------
# 10. Attack rate by connection state
# -------------------------------------------------

print("\n========== ATTACK RATE BY CONNECTION STATE ==========")

state_analysis = (
    df.groupby("conn_state")["label"]
    .agg(
        records="count",
        attack_rate="mean"
    )
    .sort_values("records", ascending=False)
)

state_analysis["attack_rate"] *= 100

print(state_analysis.round(2))


print("\nDeep feature analysis completed.")