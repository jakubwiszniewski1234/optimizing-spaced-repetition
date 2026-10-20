import pandas as pd
from pathlib import Path

DATA_FOLDER = "../data/"

DS_MAIMEMO_RAW = "opensource_dataset.tsv"
DS_MAIMEMO_DIFFICULTY = "opensource_dataset_difficulty.tsv"
DS_MAIMEMO_FORGETTING_CURVE = "opensource_dataset_forgetting_curve.tsv"

def loadDataset(fileName: str, directory: str | Path = DATA_FOLDER) -> pd.DataFrame:
    datasetPath = str(directory) + fileName
    
    try:
        dataset = pd.read_csv(datasetPath, sep='\t')
        return dataset
    except FileNotFoundError:
        print(f"File {datasetPath} not found.")
        print(f"MaiMemo open-source datasets: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/VAGUL0")
        raise