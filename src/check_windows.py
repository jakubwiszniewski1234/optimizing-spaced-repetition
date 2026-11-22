import pandas as pd

df = pd.read_csv("data/algebra05/preprocessed_data.csv", sep="\t")
# Obliczamy różnicę czasu (w sekundach) między kolejnymi interakcjami tego samego ucznia
df["time_diff"] = df.groupby("user_id")["timestamp"].diff()

# czas POMIĘDZY interakcjami
for mins in [1, 5, 15, 1440]:
    pct = (df["time_diff"] <= mins * 60).mean() * 100
    print(f"Interakcje w oknie <= {mins} min: {pct:.2f}%")



