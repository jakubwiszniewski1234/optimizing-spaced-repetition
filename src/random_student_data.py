# Skrypt, który losuje jednego ucznia i wyświetla jego:
# - liczbę interakcji,
# - liczbę dni, podczas których korzystał z programu do nauki,  
# - liczbę dni, która upłynęła od początku do końca nauki,
# - najdłuższy ciąg dni nauki pod rząd,
# - średnią ilość interakcji na dzień,
# - tabelę z podsumowaniem każdego dnia (liczba interakcji, poprawność, czas sesji, ilość dni, którę upłynęły od poprzedniej sesji)
 
# Ten skrypt pozwolił nam obejrzeć jak uczniowie korzystali z systemu. 
# Na przykład na zbiorze algebra05 po obejrzeniu danych kilku losowych uczniów można zauważyć, że jedna 
# sesja pracy z programem rzadko przekracza 30 minut, a jeszcze rzadziej 60.
# Na tej podstawie postanowiliśmy dodać więcej okien czasowych, krótszych od 60 minut, do modelu DAS3H.

# === WYLOSOWANY UCZEŃ: user_id = 192 ===
#Łącznie interakcji: 230
#Liczba aktywnych dni: 10
#Rozpiętość nauki: 64 dni (od dnia 0 do 63)
#Najdłuższy ciąg dni pod rząd: 3
#Średnio interakcji na dzień aktywności: 23.0

# day  interakcje  poprawne_pct  czas_sesji_min  przerwa_dni
#   0          63          87.3            66.7            0
#   2          70          90.0            53.8            2
#  12           1         100.0             0.0           10
#  40          22          95.5            10.2           28
#  42           2         100.0            40.0            2
#  44          23          87.0            46.1            2
#  56          36          69.4            19.9           12
#  61           2           0.0            11.2            5
#  62           1         100.0             0.0            1
#  63          10          80.0            16.2            1

import pandas as pd
import numpy as np
import os
import datasets
import argparse
    
DATA_FOLDER = datasets.DATA_FOLDER

parser = argparse.ArgumentParser(description="Analyze interaction time windows for a given dataset.")
parser.add_argument("--dataset", type=str, required=True)
args = parser.parse_args()
# Wczytanie danych
df = pd.read_csv(os.path.join(DATA_FOLDER, args.dataset, "preprocessed_data.csv"), sep="\t")

# Losowanie jednego studenta 
random_user = np.random.choice(df["user_id"].unique())
u_df = df[df["user_id"] == random_user].copy().sort_values("timestamp")

# Przeliczenie timestampu (w sekundach) na numer dnia (od 0 = pierwszy dzień nauki tego ucznia)
u_df["day"] = (u_df["timestamp"] - u_df["timestamp"].min()) // 86400

# Grupowanie po dniach
daily = u_df.groupby("day").agg(
    interakcje=("correct", "count"),
    poprawne_pct=("correct", lambda x: round(x.mean() * 100, 1)),
    czas_sesji_min=("timestamp", lambda x: round((x.max() - x.min()) / 60, 1))
).reset_index()

# Przerwa w dniach od poprzedniego aktywnego dnia
daily["przerwa_dni"] = daily["day"].diff().fillna(0).astype(int)

# Najdłuższy ciąg kolejnych dni pod rząd
streaks = (daily["przerwa_dni"] != 1).cumsum()
max_streak = daily.groupby(streaks).size().max()

print(f"=== WYLOSOWANY UCZEŃ: user_id = {random_user} ===")
print(f"Łącznie interakcji: {len(u_df)}")
print(f"Liczba aktywnych dni: {len(daily)}")
print(f"Rozpiętość nauki: {daily['day'].max() + 1} dni (od dnia 0 do {daily['day'].max()})")
print(f"Najdłuższy ciąg dni pod rząd: {max_streak}")
print(f"Średnio interakcji na dzień aktywności: {daily['interakcje'].mean():.1f}\n")

print(daily.to_string(index=False))