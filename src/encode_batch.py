from prepare_data import Prepare
import datasets


import os
import argparse
import numpy as np
import pandas as pd
from scipy import sparse
from collections import defaultdict
from sklearn.preprocessing import OneHotEncoder
import glob

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

class TimeWindowQueue:
    """A queue for counting efficiently the number of events within time windows.
    Complexity:
        All operators in amortized O(W) time where W is the number of windows.

    From JJ's KTM repository: https://github.com/jilljenn/ktm.
    """
    def __init__(self, window_lengths):
        self.queue = []
        self.window_lengths = window_lengths
        self.cursors = [0] * len(self.window_lengths)

    def __len__(self):
        return len(self.queue)

    def get_counters(self, t):
        self.update_cursors(t)
        return [len(self.queue)] + [len(self.queue) - cursor for cursor in self.cursors]

    def push(self, time):
        self.queue.append(time)

    def update_cursors(self, t):
        for pos, length in enumerate(self.window_lengths):
            while (self.cursors[pos] < len(self.queue) and
                   t - self.queue[self.cursors[pos]] >= length):
                self.cursors[pos] += 1


def phi(x):
    return np.log(1 + x)


WINDOW_LENGTHS = [3600 * 24 * 30, 3600 * 24 * 7, 3600 * 24, 3600]
WINDOW_LENGTHS = [3600 * 24 * 30, 3600 * 24 * 7, 3600 * 24 * 1, 3600]
NUM_WINDOWS = len(WINDOW_LENGTHS) + 1


import os
from collections import defaultdict
import numpy as np
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder

def df_to_sparse_disk_chunked(df, Q_mat, active_features, output_dir="sparse_chunks", chunk_size=10000):
    os.makedirs(output_dir, exist_ok=True)
    
    num_items, num_skills = Q_mat.shape

    # 1. Transform Q-matrix to a lookup set
    Q_mat_dict = {i: set() for i in range(num_items)}
    for i, j in np.argwhere(Q_mat == 1):
        Q_mat_dict[i].add(j)

    counters = defaultdict(lambda: TimeWindowQueue(WINDOW_LENGTHS))

    # Pre-fit global encoders once
    if 'u' in active_features:
        u_cats = np.unique(df['user_id'])
        u_encoder = OneHotEncoder(categories=[u_cats], sparse_output=True).fit(df[['user_id']])
    else:
        u_encoder = None

    if 'i' in active_features:
        i_cats = np.unique(df['item_id'])
        i_encoder = OneHotEncoder(categories=[i_cats], sparse_output=True).fit(df[['item_id']])
    else:
        i_encoder = None

    grouped = df[["user_id", "item_id", "timestamp", "correct", "skill_id"]].groupby("user_id", sort=False)
    
    chunk_index = 0
    saved_files = []

    def _process_and_save_chunk(group_batch, c_idx):
        print(f"Running process and save chunk. Chunk no. {chunk_index}")
        features_list = defaultdict(list)

        for user_id, df_user_df in group_batch:
            df_user = df_user_df.values
            num_items_user = df_user.shape[0]

            skills = Q_mat[df_user[:, 1].astype(int)].copy()
            features_list['df'].append(df_user)

            item_ids = df_user[:, 1].reshape(-1, 1)
            labels = df_user[:, 3].reshape(-1, 1)

            if 's' in active_features:
                features_list['s'].append(sparse.csr_matrix(skills))

            if 'a' in active_features:
                if 'tw' in active_features:
                    attempts = np.zeros((num_items_user, (num_skills + 2) * NUM_WINDOWS))
                    for i, (item_id, ts) in enumerate(df_user[:, 1:3]):
                        if 'sc' in active_features:
                            for skill_id in Q_mat_dict[item_id]:
                                counts = phi(np.array(counters[user_id, skill_id, "skill"].get_counters(ts)))
                                attempts[i, skill_id * NUM_WINDOWS:(skill_id + 1) * NUM_WINDOWS] = counts
                                counters[user_id, skill_id, "skill"].push(ts)

                        if 'ic' in active_features:
                            counts = phi(np.array(counters[user_id, item_id, "item"].get_counters(ts)))
                            attempts[i, -2 * NUM_WINDOWS:-1 * NUM_WINDOWS] = counts
                            counters[user_id, item_id, "item"].push(ts)

                        if 'tc' in active_features:
                            counts = phi(np.array(counters[user_id].get_counters(ts)))
                            attempts[i, -1 * NUM_WINDOWS:] = counts
                            counters[user_id].push(ts)
                else:
                    attempts = np.zeros((num_items_user, num_skills + 2))
                    if 'sc' in active_features:
                        tmp = np.vstack((np.zeros(num_skills), skills))[:-1]
                        attempts[:, :num_skills] = phi(np.cumsum(tmp, 0) * skills)

                    if 'ic' in active_features:
                        cat_range = np.arange(df_user[:, 1].max() + 1)
                        onehot_item = OneHotEncoder(categories=[cat_range], sparse_output=True)
                        item_ids_onehot = onehot_item.fit_transform(item_ids)
                        tmp = np.vstack((np.zeros(item_ids_onehot.shape[1]), np.cumsum(item_ids_onehot.toarray(), 0)))[:-1]
                        attempts[:, -2] = phi(tmp[np.arange(num_items_user), df_user[:, 1]])

                    if 'tc' in active_features:
                        attempts[:, -1] = phi(np.arange(num_items_user))

                features_list['a'].append(sparse.csr_matrix(attempts))

            if "w" in active_features:
                if 'tw' in active_features:
                    wins = np.zeros((num_items_user, (num_skills + 2) * NUM_WINDOWS))
                    for i, (item_id, ts, correct) in enumerate(df_user[:, 1:4]):
                        if 'sc' in active_features:
                            for skill_id in Q_mat_dict[item_id]:
                                counts = phi(np.array(counters[user_id, skill_id, "skill", "correct"].get_counters(ts)))
                                wins[i, skill_id * NUM_WINDOWS:(skill_id + 1) * NUM_WINDOWS] = counts
                                if correct:
                                    counters[user_id, skill_id, "skill", "correct"].push(ts)

                        if 'ic' in active_features:
                            counts = phi(np.array(counters[user_id, item_id, "item", "correct"].get_counters(ts)))
                            wins[i, -2 * NUM_WINDOWS:-1 * NUM_WINDOWS] = counts
                            if correct:
                                counters[user_id, item_id, "item", "correct"].push(ts)

                        if 'tc' in active_features:
                            counts = phi(np.array(counters[user_id, "correct"].get_counters(ts)))
                            wins[i, -1 * NUM_WINDOWS:] = counts
                            if correct:
                                counters[user_id, "correct"].push(ts)
                else:
                    wins = np.zeros((num_items_user, num_skills + 2))
                    if 'sc' in active_features:
                        tmp = np.vstack((np.zeros(num_skills), skills))[:-1]
                        corrects = np.hstack((np.array(0), df_user[:, 3])).reshape(-1, 1)[:-1]
                        wins[:, :num_skills] = phi(np.cumsum(tmp * corrects, 0) * skills)

                    if 'ic' in active_features:
                        cat_range = np.arange(df_user[:, 1].max() + 1)
                        onehot_item = OneHotEncoder(categories=[cat_range], sparse_output=True)
                        item_ids_onehot = onehot_item.fit_transform(item_ids)
                        tmp = np.vstack((np.zeros(item_ids_onehot.shape[1]), np.cumsum(item_ids_onehot.toarray() * labels, 0)))[:-1]
                        wins[:, -2] = phi(tmp[np.arange(num_items_user), df_user[:, 1]])

                    if 'tc' in active_features:
                        wins[:, -1] = phi(np.concatenate((np.zeros(1), np.cumsum(df_user[:, 3])[:-1])))

                features_list['w'].append(sparse.csr_matrix(wins))

        chunk_features = {}
        chunk_features['df'] = np.vstack(features_list['df'])

        for key in ['s', 'a', 'w']:
            if key in active_features:
                chunk_features[key] = sparse.vstack(features_list[key])

        if u_encoder is not None:
            chunk_features['u'] = u_encoder.transform(chunk_features["df"][:, 0].reshape(-1, 1))
        if i_encoder is not None:
            chunk_features['i'] = i_encoder.transform(chunk_features["df"][:, 1].reshape(-1, 1))

        horiz_blocks = [sparse.csr_matrix(chunk_features['df'])] + [
            chunk_features[x] for x in chunk_features if x != 'df'
        ]
        chunk_csr = sparse.hstack(horiz_blocks).tocsr()

        # Save to disk and drop references for GC
        filepath = os.path.join(output_dir, f"chunk_{c_idx:04d}.npz")
        sparse.save_npz(filepath, chunk_csr)
        return filepath

    current_batch = []
    for user_id, df_user_df in grouped:
        current_batch.append((user_id, df_user_df))
        if len(current_batch) >= chunk_size:
            saved_files.append(_process_and_save_chunk(current_batch, chunk_index))
            chunk_index += 1
            current_batch = []

    if current_batch:
        saved_files.append(_process_and_save_chunk(current_batch, chunk_index))

    return saved_files

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Encode sparse feature matrix for logistic regression.')
    parser.add_argument('--dataset', type=str)
    parser.add_argument('-u', action='store_true',
                        help='If True, include user one hot encoding.')
    parser.add_argument('-i', action='store_true',
                        help='If True, include item one hot encoding.')
    parser.add_argument('-s', action='store_true',
                        help='If True, include skills many hot encoding .')
    parser.add_argument('-ic', action='store_true',
                        help='If True, include item historical counts.')
    parser.add_argument('-sc', action='store_true',
                        help='If True, include skills historical counts.')
    parser.add_argument('-tc', action='store_true',
                        help='If True, include total historical counts.')
    parser.add_argument('-w', action='store_true',
                        help='If True, historical counts include wins.')
    parser.add_argument('-a', action='store_true',
                        help='If True, historical counts include attempts.')
    parser.add_argument('-tw', action='store_true',
                        help='If True, historical counts are encoded as time windows.')
    args = parser.parse_args()


    data_path = datasets.DATA_FOLDER + args.dataset + "/"

    print("Loading dataset")
    df = pd.read_csv(os.path.join(data_path, 'preprocessed_data.csv'), sep="\t")
    df = df[["user_id", "item_id", "timestamp", "correct", "skill_id"]]
    print("Loading Q_mat")
    Q_mat = sparse.load_npz(os.path.join(data_path, 'q_mat.npz')).toarray()

    print("Extracting features")
    all_features = ['u', 'i', 's', 'ic', 'sc', 'tc', 'w', 'a', 'tw']
    active_features = [features for features in all_features if vars(args)[features]]
    features_suffix = ''.join(active_features)

    print("Running to sparse chunked")
    saved_files = df_to_sparse_disk_chunked(df, Q_mat, active_features)

    def combine_sparse_chunks(chunk_folder="./sparse_chunks", final_output_path=data_path+f"X-{features_suffix}"):
        saved_files = sorted(glob.glob(os.path.join(chunk_folder, "*.npz")))
        
        if not saved_files:
            raise FileNotFoundError(f"No .npz files found in {chunk_folder}")
            
        print(f"Found {len(saved_files)} chunks. Combining...")

        chunks = [sparse.load_npz(f) for f in saved_files]
        X_full = sparse.vstack(chunks, format='csr')

        sparse.save_npz(final_output_path, X_full)
        print(f"Successfully saved combined matrix with shape {X_full.shape} to {final_output_path}")
    
    
    combine_sparse_chunks()