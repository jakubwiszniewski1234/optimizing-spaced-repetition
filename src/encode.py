from prepare_data import Prepare
import datasets

import os
import argparse
import numpy as np
import pandas as pd
from scipy import sparse
from collections import defaultdict
from sklearn.preprocessing import OneHotEncoder
from time_windows import TimeWindowQueue

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

def phi(x):
    return np.log(1 + x)

CJ_WINDOW_LENGTHS = [7776000, 2592000, 1209600, 604800, 3600, 600, 300, 180, 60]
WINDOW_LENGTHS = [30 * 24 * 3600, 7 * 24 * 3600, 24 * 3600, 3600]
NUM_WINDOWS = len(WINDOW_LENGTHS) + 1


def df_to_sparse(df, Q_mat, active_features):
    num_items, num_skills = Q_mat.shape
    windows = CJ_WINDOW_LENGTHS if "cj" in active_features else WINDOW_LENGTHS

    features_list = defaultdict(list)
    counters = defaultdict(lambda: TimeWindowQueue(windows))
    NUM_WINDOWS = len(windows) + 1

    Q_mat_dict = {i: set() for i in range(num_items)}
    for i, j in np.argwhere(Q_mat == 1):
        Q_mat_dict[i].add(j)

    grouped = df[["user_id", "item_id", "timestamp", "correct", "skill_id"]].groupby("user_id", sort=False)

    for user_id, df_user_df in grouped:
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
                    onehot = OneHotEncoder(categories=[np.arange(df_user[:, 1].max() + 1)])
                    item_ids_onehot = onehot.fit_transform(item_ids).toarray()
                    tmp = np.vstack((np.zeros(item_ids_onehot.shape[1]), np.cumsum(item_ids_onehot, 0)))[:-1]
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
                    onehot = OneHotEncoder(categories=[np.arange(df_user[:, 1].max() + 1)])
                    item_ids_onehot = onehot.fit_transform(item_ids).toarray()
                    tmp = np.vstack((np.zeros(item_ids_onehot.shape[1]), np.cumsum(item_ids_onehot * labels, 0)))[:-1]
                    wins[:, -2] = phi(tmp[np.arange(num_items_user), df_user[:, 1]])

                if 'tc' in active_features:
                    wins[:, -1] = phi(np.concatenate((np.zeros(1), np.cumsum(df_user[:, 3])[:-1])))

            features_list['w'].append(sparse.csr_matrix(wins))

    features = {}
    features['df'] = np.vstack(features_list['df'])

    for key in ['s', 'a', 'w']:
        if key in active_features:
            features[key] = sparse.vstack(features_list[key])

    onehot = OneHotEncoder()
    if 'u' in active_features:
        features['u'] = onehot.fit_transform(features["df"][:, 0].reshape(-1, 1))
    if 'i' in active_features:
        features['i'] = onehot.fit_transform(features["df"][:, 1].reshape(-1, 1))

    X = sparse.hstack([sparse.csr_matrix(features['df']),
                       sparse.hstack([features[x] for x in features.keys() if x != 'df'])]).tocsr()
    return X


ALGO_FEATURES = {
    "irt": ["i"],
    "pfa": ["s", "sc", "w", "a"],
    "das3h": ["i", "s", "sc", "w", "a", "tw"],
    "das3h-cj": ["i", "s", "sc", "w", "a", "tw", "cj"],
    "best-lr": ["i", "s", "ic", "sc", "tc", "w", "a"],
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Encode sparse feature matrix for logistic regression.')
    parser.add_argument('--dataset', type=str, required=True)

    algo_group = parser.add_mutually_exclusive_group(required=True)
    algo_group.add_argument('--irt', dest='algo', action='store_const', const='irt',
                            help='Encode features for IRT (-i).')
    algo_group.add_argument('--pfa', dest='algo', action='store_const', const='pfa',
                            help='Encode features for PFA (-s -sc -w -a).')
    algo_group.add_argument('--das3h', dest='algo', action='store_const', const='das3h',
                            help='Encode features for DAS3H (-i -s -sc -w -a -tw).')
    algo_group.add_argument('--das3h-cj', dest='algo', action='store_const', const='das3h-cj',
                            help='Encode features for DAS3H-CJ (-i -s -sc -w -a -tw -cj).')
    algo_group.add_argument('--best-lr', dest='algo', action='store_const', const='best-lr',
                            help='Encode features for Best-LR (-i -s -ic -sc -tc -w -a).')

    args = parser.parse_args()

    data_path = datasets.DATA_FOLDER + args.dataset + "/"
    Q_mat = sparse.load_npz(os.path.join(data_path, 'q_mat.npz')).toarray()

    active_features = ALGO_FEATURES[args.algo]
    features_suffix = ''.join(active_features)

    folds_path = os.path.join(data_path, "folds")
    num_folds = len([d for d in os.listdir(folds_path) if os.path.isdir(os.path.join(folds_path, d))])

    for fold in range(num_folds):
        fold_path = os.path.join(folds_path, f"fold{fold}")
        df_train = pd.read_csv(os.path.join(fold_path, 'preprocessed_data_train.csv'), sep="\t")
        df_test = pd.read_csv(os.path.join(fold_path, 'preprocessed_data_test.csv'), sep="\t")
        df = pd.concat([df_train, df_test], ignore_index=True)
        df = df[["user_id", "item_id", "timestamp", "correct", "skill_id"]]

        X = df_to_sparse(df, Q_mat, active_features)
        sparse.save_npz(os.path.join(fold_path, f"X-{features_suffix}"), X)