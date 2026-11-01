import pandas as pd
from pathlib import Path

DATA_FOLDER = "../data/"

DS_ASSISTMENTS = "assistments12.csv"

DS_MAIMEMO_RAW = "opensource_dataset.tsv"
DS_MAIMEMO_DIFFICULTY = "opensource_dataset_difficulty.tsv"
DS_MAIMEMO_FORGETTING_CURVE = "opensource_dataset_forgetting_curve.tsv"

def has_format(data_name:str):
    return(len(data_name.split(".")) > 1)
    
def format(data_name:str):
    if has_format(data_name): return data_name
    return data_name + ".csv"

pd.read_xlsx = pd.read_excel

def read(file_path:str):
    ext = file_path.split(".")[-1]
    return getattr(pd, f"read_{ext}")(file_path)

def load_dataset(data_name: str, directory: str | Path = DATA_FOLDER) -> pd.DataFrame:
    return read(str(directory) + format(data_name))