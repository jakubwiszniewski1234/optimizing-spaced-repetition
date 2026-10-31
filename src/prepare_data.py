import os
import pandas as pd
import numpy as np
from scipy import sparse
from string import digits

import datasets

class Prepare:
    def __init__(self, data_name:str, min_interactions:int = 10, remove_nan_skills:bool = True):
        self.data_name = data_name.split(".")[0]
        self.df = datasets.load_dataset(data_name)
        self.min_interactions = min_interactions
        self.handle_nan_skills = (self._remove_nan_skills if remove_nan_skills else self._swap_nan_skills)

    def _handle_timestamps(self):
        # Only 2012 and 2017 versions have timestamps
        if self.data_name == "assistments09":
            self.df = self.df.rename(columns={"problem_id": "item_id"})
            self.df["timestamp"] = np.zeros(len(self.df), dtype=np.int64)
        elif self.data_name == "assistments12":
            self.df = self.df.rename(columns={"problem_id": "item_id"})
            self.df["timestamp"] = pd.to_datetime(self.df["start_time"])
            self.df["timestamp"] = self.df["timestamp"] - self.df["timestamp"].min()
            self.df["timestamp"] = self.df["timestamp"].apply(lambda x: x.total_seconds()).astype(np.int64)
        elif self.data_name == "assistments15":
            self.df = self.df.rename(columns={"sequence_id": "item_id"})
            self.df["skill_id"] = df["item_id"]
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
        self._remove_too_short()._handle_nan_skills()

    def prepare_individually(self):
        getattr(self, f"prepare_{self.data_name.replace(digits, "")}")

    def build_q_matrix(self):
        self.Q_mat = np.zeros((len(self.df["item_id"].unique()), len(self.df["skill_id"].unique())))
        for item_id, skill_id in self.df[["item_id", "skill_id"]].values:
            self.Q_mat[item_id, skill_id] = 1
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
        bkt_split = np.random.randint(low=0, high=5, size=df["user_id"].nunique()).reshape(1, -1)
        sparse.save_npz(os.path.join(self.data_path, "q_mat.npz"), sparse.csr_matrix(self.Q_mat))
        self.train_df.to_csv(os.path.join(self.data_path, "preprocessed_data_train.csv"), sep="\t", index=False)
        self.test_df.to_csv(os.path.join(self.data_path, "preprocessed_data_test.csv"), sep="\t", index=False)
        self.df.to_csv(os.path.join(self.data_path, "preprocessed_data.csv"), sep="\t", index=False)
        np.savetxt(os.path.join(self.data_path, "bkt_dataset.txt"), bkt_dataset, fmt='%i')
        np.savetxt(os.path.join(self.data_path, "bkt_expert_labels.txt"), bkt_skills, fmt='%i')
        np.savetxt(os.path.join(self.data_path, "bkt_splits.txt"), bkt_split, fmt='%i')

    def prepare(self):
        self.prepare_individually()
        self.build_q_matrix()

        self.df = self.df[["user_id", "item_id", "timestamp", "correct", "skill_id"]]
        self.df.reset_index(inplace=True, drop=True)
        self.df_train, self.df_test = self.split()
        
        

    

def prepare_assistments(data_name, min_interactions_per_user, remove_nan_skills, train_split=0.8):
    """Preprocess ASSISTments dataset.
    
    Arguments:
        data_name: "assistments09", "assistments12", "assistments15" or "assistments17"
        min_interactions_per_user (int): minimum number of interactions per student
        remove_nan_skills (bool): if True, remove interactions with no skill tag
        train_split (float): proportion of data to use for training

    Outputs:
        df (pandas DataFrame): preprocessed ASSISTments dataset with user_id, item_id,
            timestamp, correct and unique skill features
        Q_mat (item-skill relationships sparse array): corresponding q-matrix
    """

    df = datasets.load_dataset(data_name)

    # Build Q-matrix
    

    # Remove row duplicates due to multiple skills for one item
    

    # Get unique skill id from combination of all skill ids
    

    # Sort data by users, preserving temporal order for each user

    

    # Text files for BKT implementation (https://github.com/robert-lindsey/WCRP/)
    

    # Train-test split
    

    # Save data


if __name__ == "__main__":
    pr = Prepare("empty.xlsx")