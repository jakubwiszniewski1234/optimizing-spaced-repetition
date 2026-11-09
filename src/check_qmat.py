# plik sprawdzający czy generowanie qmatrix przebiegło poprawnie

import pandas as pd
from scipy import sparse
import numpy as np

data_path = "data/neurips2020/" 

print("--- WERYFIKACJA DANYCH DLA KTM ---")

# 1. Wczytanie danych
df = pd.read_csv(data_path + "preprocessed_data.csv", sep="\t")
q_mat = sparse.load_npz(data_path + "q_mat.npz").toarray()

print(f"Kształt ramki danych (interakcje): {df.shape}")
print(f"Kształt Q-Matrix (liczba pytań, liczba unikalnych skilli): {q_mat.shape}")

# 2. Walidacja indeksów
max_item_id = df["item_id"].max()
max_skill_id = df["skill_id"].max()

print(f"\nMaksymalne item_id w CSV: {max_item_id}")
if max_item_id < q_mat.shape[0]:
    print("-> OK: Wymiar Q-Matrix obejmuje wszystkie pytania.")
else:
    print("-> BŁĄD: Q-Matrix jest za mała! Oczekiwano więcej wierszy.")

# 3. Weryfikacja kodowania multi-skill (czy są pytania z wieloma umiejętnościami)
skills_per_item = q_mat.sum(axis=1)
multi_skill_items = np.sum(skills_per_item > 1)
print(f"\nLiczba pytań powiązanych z więcej niż 1 umiejętnością: {multi_skill_items}")

# 4. Sprawdzenie mechanizmu z encode.py
try:
    # Symulacja linijki: skills = Q_mat[df_user[:, 1].astype(int)].copy()
    sample_item_ids = df["item_id"].values[:5]
    extracted_skills = q_mat[sample_item_ids]
    print("\n-> OK: Mechanizm wyciągania wektorów z Q-Matrix dla 'encode.py' działa poprawnie.")
    print("Przykładowe wektory (5 pierwszych interakcji):")
    print(extracted_skills)
except IndexError as e:
    print(f"\n-> BŁĄD indeksowania: {e}")