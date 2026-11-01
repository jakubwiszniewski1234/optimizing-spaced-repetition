import os
import pandas as pd
import numpy as np
from scipy import sparse
from string import digits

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
        self.df = datasets.load_dataset(data_name)
        self.data_path = datasets.DATA_FOLDER + self.data_name + "/"
        self.min_interactions = min_interactions
        self._handle_nan_skills = (self._remove_nan_skills if remove_nan_skills else self._swap_nan_skills)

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
        return self

    def _remove_continous_answers(self):
        self.df = self.df[self.df["correct"].isin([0, 1])]
        self.df["correct"] = self.df["correct"].astype(np.int32)
        return self

    def _remove_nan_skills(self):
        self.df[~self.df["skill_id"].isnull()]
        return self
    
    def _swap_nan_skills(self, value : int = -1):
        self.df.ix[self.df["skill_id"].isnull(), "skill_id"] = value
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
        if self.data_name in ["assistments12", "assistments17"]:
            self.df.sort_values(by="timestamp", inplace=True)
        elif self.data_name == "assistments09":
            self.df.sort_values(by="order_id", inplace=True)
        elif self.data_name == "assistments15":
            self.df.sort_values(by="log_id", inplace=True)

        self.df = pd.concat([u_df for _, u_df in self.df.groupby("user_id")])

    def prepare_assistments(self):
        self._handle_timestamps()._remove_continous_answers()
        self._remove_too_short()._handle_nan_skills()._handle_unique()

    def prepare_individually(self):
        getattr(self, f"prepare_{"".join((l for l in self.data_name if not l.isdigit()))}")()

    def build_q_matrix(self):
        self.Q_mat = np.zeros((len(self.df["item_id"].unique()), len(self.df["skill_id"].unique())), dtype=np.int8)
        print(self.df[["item_id", "skill_id"]].to_numpy())
        for item_id, skill_id in self.df[["item_id", "skill_id"]].to_numpy():
            self.Q_mat[item_id][skill_id] = 1
        self.unique_skill_ids = np.unique(self.Q_mat, axis=0, return_inverse=True)[1]
        self.df["skill_id"] = self.unique_skill_ids[self.df["item_id"]]

    def split(self, train_split:float = 0.8):
        users = self.df["user_id"].unique()
        np.random.shuffle(users)
        split = int(train_split * len(users))
        return self.df[self.df["user_id"].isin(users[:split])], self.df[self.df["user_id"].isin(users[split:])]

    def save(self):
        bkt_dataset = self.df[["user_id", "item_id", "correct"]]
        bkt_skills = self.unique_skill_ids
        bkt_split = np.random.randint(low=0, high=5, size=self.df["user_id"].nunique()).reshape(1, -1)
        sparse.save_npz(os.path.join(self.data_path, "q_mat.npz"), sparse.csr_matrix(self.Q_mat))
        self.df_train.to_csv(os.path.join(self.data_path, "preprocessed_data_train.csv"), sep="\t", index=False)
        self.df_test.to_csv(os.path.join(self.data_path, "preprocessed_data_test.csv"), sep="\t", index=False)
        self.df.to_csv(os.path.join(self.data_path, "preprocessed_data.csv"), sep="\t", index=False)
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
    pr = Prepare("assistments12")
    pr.prepare(save = True)