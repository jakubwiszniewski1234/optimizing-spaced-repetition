import os
import ast
import pandas as pd
import numpy as np
from scipy import sparse
from string import digits
from pathlib import Path
import argparse
import datasets

import functools
import inspect

def log_method_calls(cls):
    for name, attr in list(cls.__dict__.items()):
        if inspect.isfunction(attr):
            @functools.wraps(attr)
            def make_wrapper(func, func_name):
                @functools.wraps(func)
                def wrapper(*args, **kwargs):
                    print(f"Calling method: {func_name}")
                    return func(*args, **kwargs)
                return wrapper

            setattr(cls, name, make_wrapper(attr, name))
            
    return cls

@log_method_calls
class Prepare:
    def __init__(self, data_name:str, min_interactions:int = 10, remove_nan_skills:bool = True):
        self.data_name = data_name.split(".")[0]
        
        if self.data_name.startswith("neurips"):
            self.df, self.data_path = self._load_neurips_data()
        elif self.data_name.startswith("algebra"):
            self.df, self.data_path = self._load_algebra_data()
        else:
            self.df = datasets.load_dataset(data_name)
            self.data_path = datasets.DATA_FOLDER + self.data_name + "/"
            
        self.min_interactions = min_interactions
        self._handle_nan_skills = (self._remove_nan_skills if remove_nan_skills else self._swap_nan_skills)

    def _load_algebra_data(self):
        BASE_DIR = Path(__file__).resolve().parent.parent
        data_folder = BASE_DIR / "data" 
        
        out_folder = data_folder / self.data_name
        if not os.path.exists(out_folder):
            os.makedirs(out_folder)

        txt_files = [f for f in data_folder.glob("algebra_*.txt")]
        if not txt_files:
            raise FileNotFoundError(f"Nie znaleziono pliku algebra_*.txt w głównym folderze {data_folder}.")
        file_path = txt_files[0]

        df = pd.read_csv(file_path, sep='\t', low_memory=False)
        
        col_map = {
            "Anon Student Id": "user_id",
            "Correct First Attempt": "correct",
            "KC(Default)": "skill_id"
        }
        
        if "Step Start Time" in df.columns:
            col_map["Step Start Time"] = "timestamp"
        elif "First Transaction Time" in df.columns:
            col_map["First Transaction Time"] = "timestamp"
            
        df = df.rename(columns=col_map)
        
        # W KDD Cup unikalne pytanie to kombinacja Problem Name i Step Name
        if "Problem Name" in df.columns and "Step Name" in df.columns:
            df["item_id"] = df["Problem Name"].astype(str) + "_" + df["Step Name"].astype(str)
            
        # Odfiltrowujemy braki w umiejętnościach i odpowiedziach
        df = df.dropna(subset=["skill_id", "correct"])
        
        # Rzutowanie na int aby odsiać ewentualne śmieciowe stringi z kolumny correct
        df["correct"] = pd.to_numeric(df["correct"], errors='coerce')
        df = df.dropna(subset=["correct"])
        
        # Rozbijanie umiejętności rozdzielonych znakami '~~' na listę
        df["skill_id"] = df["skill_id"].astype(str).str.split("~~")
        
        out_path = str(out_folder) + "/"
        return df, out_path

    def _load_neurips_data(self):
        BASE_DIR = Path(__file__).resolve().parent.parent
        TRAIN_PATH = BASE_DIR / "data" / "train_data" / "train_task_1_2.csv"
        ANS_META_PATH = BASE_DIR / "data" / "metadata" / "answer_metadata_task_1_2.csv"
        Q_META_PATH = BASE_DIR / "data" / "metadata" / "question_metadata_task_1_2.csv"
        
        out_path = str(BASE_DIR / "data" / self.data_name) + "/"
        if not os.path.exists(out_path):
            os.makedirs(out_path)

        cols_interactions = ["QuestionId", "UserId", "AnswerId", "IsCorrect"]

        df = pd.read_csv(TRAIN_PATH, usecols=cols_interactions, dtype={"QuestionId": "int32", "UserId": "int32", "IsCorrect": "int8"})

        ans_meta = pd.read_csv(ANS_META_PATH, usecols=["AnswerId", "DateAnswered"]).dropna(subset=["AnswerId"])
        ans_meta["DateAnswered"] = pd.to_datetime(ans_meta["DateAnswered"])

        q_meta = pd.read_csv(Q_META_PATH, usecols=["QuestionId", "SubjectId"]).dropna(subset=["SubjectId"])

        def parse_skills(x):
            if pd.isna(x): return []
            if isinstance(x, str) and x.startswith('['):
                return ast.literal_eval(x)
            return [int(float(x))]
            
        q_meta["SubjectId"] = q_meta["SubjectId"].apply(parse_skills)   

        df = df.merge(ans_meta, on="AnswerId", how="left")
        df = df.merge(q_meta, on="QuestionId", how="left")

        df = df.rename(columns={
            "QuestionId": "item_id",
            "UserId": "user_id",
            "IsCorrect": "correct",
            "DateAnswered": "timestamp",
            "SubjectId": "skill_id"
        })
        
        df.drop(columns=["AnswerId"], inplace=True)
        return df, out_path

    def _handle_timestamps(self):
        if self.data_name == "assistments09":
            self.df = self.df.rename(columns={"problem_id": "item_id"})
            self.df["timestamp"] = np.zeros(len(self.df), dtype=np.int64)
        elif self.data_name == "assistments12":
            self.df = self.df.rename(columns={"problem_id": "item_id"})
            self.df["timestamp"] = pd.to_datetime(self.df["start_time"], format="mixed")
            self.df["timestamp"] = self.df["timestamp"] - self.df["timestamp"].min()
            self.df["timestamp"] = self.df["timestamp"].apply(lambda x: x.total_seconds()).astype(np.int64)
        elif self.data_name == "assistments15":
            self.df = self.df.rename(columns={"sequence_id": "item_id"})
            self.df["skill_id"] = self.df["item_id"]
            self.df["timestamp"] = np.zeros(len(self.df), dtype=np.int64)
        elif self.data_name == "assistments17":
            self.df = self.df.rename(columns={"startTime": "timestamp",
                                    "studentId": "user_id",
                                    "problemId": "item_id",
                                    "skill": "skill_id"})
            self.df["timestamp"] = self.df["timestamp"] - self.df["timestamp"].min()
        elif self.data_name.startswith("neurips") or self.data_name.startswith("algebra"):
            # Formatowanie timestampów (bezpieczne parsowanie)
            self.df["timestamp"] = pd.to_datetime(self.df["timestamp"], format="mixed", errors='coerce')
            self.df = self.df.dropna(subset=["timestamp"])
            self.df["timestamp"] = self.df["timestamp"] - self.df["timestamp"].min()
            self.df["timestamp"] = self.df["timestamp"].apply(lambda x: x.total_seconds()).astype(np.int64)
            
        return self

    def _remove_continous_answers(self):
        self.df = self.df[self.df["correct"].isin([0, 1])]
        self.df["correct"] = self.df["correct"].astype(np.int32)
        return self

    def _remove_nan_skills(self):
        self.df = self.df[~self.df["skill_id"].isnull()]
        return self
    
    def _swap_nan_skills(self, value : int = -1):
        self.df.loc[self.df["skill_id"].isnull(), "skill_id"] = value
        return self

    def _remove_row_duplicates(self):
        if self.data_name == "assistments09":
            self.df = self.df.drop_duplicates("order_id")
        elif self.data_name == "assistments17":
            self.df = self.df.drop_duplicates(["user_id", "timestamp"])

    def _handle_unique(self):
        self.df["user_id"] = np.unique(self.df["user_id"], return_inverse=True)[1]
        self.df["item_id"] = np.unique(self.df["item_id"], return_inverse=True)[1]
        self.df["skill_id"] = np.unique(self.df["skill_id"], return_inverse=True)[1]
        return self

    def _remove_too_short(self):
        self.df = self.df.groupby("user_id").filter(lambda x: len(x) >= self.min_interactions)
        return self

    def _sort_data(self):
        if self.data_name in ["assistments12", "assistments17"] or self.data_name.startswith("neurips") or self.data_name.startswith("algebra"):
            self.df.sort_values(by="timestamp", inplace=True)
        elif self.data_name == "assistments09":
            self.df.sort_values(by="order_id", inplace=True)
        elif self.data_name == "assistments15":
            self.df.sort_values(by="log_id", inplace=True)

        self.df = pd.concat([u_df for _, u_df in self.df.groupby("user_id")])

    def prepare_assistments(self):
        self._handle_timestamps()._remove_continous_answers()
        self._remove_too_short()._handle_nan_skills()._handle_unique()
        self._sort_data()

    # --- NEURIPS ---
    def prepare_neurips(self):
        self._handle_timestamps()
        self._remove_continous_answers()
        
        self.df = self.df.explode("skill_id")
        self.df = self.df.dropna(subset=["skill_id"]) 
        
        self._remove_too_short()
        self._handle_nan_skills()
        self._handle_unique()
        self._sort_data()

    # --- ALGEBRA ---
    def prepare_algebra(self):
        self._handle_timestamps()
        self._remove_continous_answers()
        
        # W Algebra I skille rozbite z formatu 'skill1~~skill2' też lądują w osobnych wierszach
        self.df = self.df.explode("skill_id")
        self.df = self.df.dropna(subset=["skill_id"]) 
        
        self._remove_too_short()
        self._handle_nan_skills()
        self._handle_unique()
        self._sort_data()

    def prepare_individually(self):
        getattr(self, f"prepare_{''.join((l for l in self.data_name if not l.isdigit()))}")()

    def build_q_matrix(self):
        self.Q_mat = np.zeros((len(self.df["item_id"].unique()), len(self.df["skill_id"].unique())), dtype=np.int8)

        self.Q_mat[self.df["item_id"].values, self.df["skill_id"].values] = 1
        
        self.unique_skill_ids = np.unique(self.Q_mat, axis=0, return_inverse=True)[1]
        
        item_to_skill_map = pd.Series(self.unique_skill_ids, index=np.arange(len(self.unique_skill_ids))).to_dict()
        self.df["skill_id"] = self.df["item_id"].map(item_to_skill_map)
        
        self.df = self.df.drop_duplicates(subset=["user_id", "item_id", "timestamp"])

    def split(self, train_split:float = 0.8):
        users = self.df["user_id"].unique()
        np.random.shuffle(users)
        split = int(train_split * len(users))
        return self.df[self.df["user_id"].isin(users[:split])], self.df[self.df["user_id"].isin(users[split:])]

    def save(self, n_splits: int = 5, seed: int = 42):
        bkt_dataset = self.df[["user_id", "item_id", "correct"]]
        bkt_skills = self.unique_skill_ids

        sparse.save_npz(os.path.join(self.data_path, "q_mat.npz"), sparse.csr_matrix(self.Q_mat))
        self.df.to_csv(os.path.join(self.data_path, "preprocessed_data.csv"), sep="\t", index=False)

        rng = np.random.default_rng(seed)
        users = self.df["user_id"].unique().copy()
        rng.shuffle(users)
        user_folds = np.array_split(users, n_splits)

        folds_dir = os.path.join(self.data_path, "folds")
        user_to_fold = {}

        for fold_idx, test_users in enumerate(user_folds):
            fold_dir = os.path.join(folds_dir, f"fold{fold_idx}")
            os.makedirs(fold_dir, exist_ok=True)

            test_mask = self.df["user_id"].isin(test_users)
            df_train_fold = self.df[~test_mask]
            df_test_fold = self.df[test_mask]

            df_train_fold.to_csv(
                os.path.join(fold_dir, "preprocessed_data_train.csv"),
                sep="\t",
                index=False
            )
            df_test_fold.to_csv(
                os.path.join(fold_dir, "preprocessed_data_test.csv"),
                sep="\t",
                index=False
            )

            for u in test_users:
                user_to_fold[u] = fold_idx

        sorted_users = np.sort(users)
        bkt_split = np.array([user_to_fold[u] for u in sorted_users]).reshape(1, -1)

        np.savetxt(os.path.join(self.data_path, "bkt_dataset.txt"), bkt_dataset, fmt='%i')
        np.savetxt(os.path.join(self.data_path, "bkt_expert_labels.txt"), bkt_skills, fmt='%i')
        np.savetxt(os.path.join(self.data_path, "bkt_splits.txt"), bkt_split, fmt='%i')

    def prepare(self, save:bool = True):
        self.prepare_individually()
        self.build_q_matrix()

        self.df = self.df[["user_id", "item_id", "timestamp", "correct", "skill_id"]]
        self.df.reset_index(inplace=True, drop=True)
        self.df_train, self.df_test = self.split()
        if save: self.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze interaction time windows for a given dataset.")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name (e.g., algebra05, neurips2020).")
    args = parser.parse_args()
    pr = Prepare(args.dataset)
    pr.prepare(save=True)