import numpy as np
import pandas as pd
import scipy.sparse as sp_sparse
from collections import defaultdict
from sklearn.preprocessing import OneHotEncoder

try:
    import cupy as cp
    import cupyx.scipy.sparse as cp_sparse
    import cudf
    from cuml.preprocessing import OneHotEncoder as cuOneHotEncoder
    CUDA_AVAILABLE = True
    print("Using GPU")
except ImportError:
    CUDA_AVAILABLE = False
    print("Using CPU")


class TimeWindowQueue:
    def __init__(self, window_lengths):
        self.queue = []
        self.window_lengths = window_lengths
        self.cursors = [0] * len(self.window_lengths)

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


class CPUComputeStrategy:
    def __init__(self, xp, xpsparse):
        self.xp = xp
        self.xpsparse = xpsparse
        self.phi = lambda x: self.xp.log1p(x)

    def compute_cumulative_features(self, df_values, Q_mat, active_features, is_wins=False):
        num_skills = Q_mat.shape[1]
        N = len(df_values)
        res = self.xp.zeros((N, num_skills + 2), dtype=self.xp.float32)
        
        user_ids = df_values["user_id"].values
        item_ids = df_values["item_id"].values
        corrects = df_values["correct"].values
        
        skills = Q_mat[item_ids]
        
        mask = self.xp.append(self.xp.array([True]), self.xp.array(user_ids[1:] != user_ids[:-1]))
        group_starts = self.xp.nonzero(mask)[0]
        
        if 'sc' in active_features:
            shifted = self.xp.zeros_like(skills)
            if is_wins:
                shifted[1:] = skills[:-1] * corrects[:-1, None]
            else:
                shifted[1:] = skills[:-1]
            shifted[group_starts] = 0
            
            g_cumsum = self.xp.cumsum(shifted, axis=0)
            if len(group_starts) > 1:
                offsets = self.xp.zeros((len(group_starts), shifted.shape[1]), dtype=shifted.dtype)
                offsets[1:] = g_cumsum[group_starts[1:] - 1]
                ends = self.xp.append(group_starts[1:], N)
                group_lengths = ends - group_starts
                expanded_offsets = self.xp.repeat(offsets, group_lengths, axis=0)
                g_cumsum -= expanded_offsets
            
            res[:, :num_skills] = self.phi(g_cumsum * skills)

        if 'ic' in active_features:
            if is_wins:
                ic_vals = df_values.groupby(['user_id', 'item_id'])['correct'].cumsum().values - corrects
            else:
                ic_vals = df_values.groupby(['user_id', 'item_id']).cumcount().values
            res[:, -2] = self.phi(self.xp.array(ic_vals, dtype=self.xp.float32))

        if 'tc' in active_features:
            if is_wins:
                tc_vals = df_values.groupby('user_id')['correct'].cumsum().values - corrects
            else:
                tc_vals = df_values.groupby('user_id').cumcount().values
            res[:, -1] = self.phi(self.xp.array(tc_vals, dtype=self.xp.float32))

        return res

    def compute_windowed_features(self, df_values, Q_mat, window_lengths, active_features, num_windows, is_wins=False):
        num_items, num_skills = Q_mat.shape
        Q_mat_dict = {i: set(np.argwhere(Q_mat[i] == 1).flatten()) for i in range(num_items)}
        counters = defaultdict(lambda: TimeWindowQueue(window_lengths))
        
        N = len(df_values)
        res = np.zeros((N, (num_skills + 2) * num_windows), dtype=np.float32)
        
        df_vals_arr = df_values[["user_id", "item_id", "timestamp", "correct"]].values
        
        for i, (user_id, item_id, ts, correct) in enumerate(df_vals_arr):
            if 'sc' in active_features:
                for skill_id in Q_mat_dict[item_id]:
                    c_key = ("skill", "correct", user_id, skill_id) if is_wins else ("skill", user_id, skill_id)
                    counts = self.phi(np.array(counters[c_key].get_counters(ts)))
                    res[i, skill_id * num_windows:(skill_id + 1) * num_windows] = counts
                    if not is_wins or correct:
                        counters[c_key].push(ts)
                        
            if 'ic' in active_features:
                c_key = ("item", "correct", user_id, item_id) if is_wins else ("item", user_id, item_id)
                counts = self.phi(np.array(counters[c_key].get_counters(ts)))
                res[i, -2 * num_windows:-1 * num_windows] = counts
                if not is_wins or correct:
                    counters[c_key].push(ts)
                    
            if 'tc' in active_features:
                c_key = ("tc", "correct", user_id) if is_wins else ("tc", user_id)
                counts = self.phi(np.array(counters[c_key].get_counters(ts)))
                res[i, -1 * num_windows:] = counts
                if not is_wins or correct:
                    counters[c_key].push(ts)
                    
        return self.xp.array(res)


class GPUComputeStrategy:
    def __init__(self, xp, xpsparse):
        self.xp = xp
        self.xpsparse = xpsparse
        self.phi = lambda x: self.xp.log1p(x)

    def _get_global_time(self, time_vals, group_starts, ends):
        max_time = self.xp.max(time_vals) + 1000000
        offsets = self.xp.arange(len(group_starts), dtype=time_vals.dtype) * max_time
        return time_vals + self.xp.repeat(offsets, ends - group_starts)

    def compute_cumulative_features(self, df_values, Q_mat, active_features, is_wins=False):
        num_skills = Q_mat.shape[1]
        N = len(df_values)
        res = self.xp.zeros((N, num_skills + 2), dtype=self.xp.float32)
        
        user_ids = df_values["user_id"].values
        item_ids = df_values["item_id"].values
        corrects = df_values["correct"].values
        
        skills = self.xp.array(Q_mat, dtype=self.xp.float32)[item_ids]
        
        mask = self.xp.append(self.xp.array([True]), self.xp.array(user_ids[1:] != user_ids[:-1]))
        group_starts = self.xp.nonzero(mask)[0]

        if 'sc' in active_features:
            shifted = self.xp.zeros_like(skills)
            if is_wins:
                shifted[1:] = skills[:-1] * corrects[:-1, None]
            else:
                shifted[1:] = skills[:-1]
            shifted[group_starts] = 0
            
            g_cumsum = self.xp.cumsum(shifted, axis=0)
            if len(group_starts) > 1:
                offsets = self.xp.zeros((len(group_starts), shifted.shape[1]), dtype=shifted.dtype)
                offsets[1:] = g_cumsum[group_starts[1:] - 1]
                ends = self.xp.append(group_starts[1:], N)
                group_lengths = ends - group_starts
                expanded_offsets = self.xp.repeat(offsets, group_lengths, axis=0)
                g_cumsum -= expanded_offsets
            
            res[:, :num_skills] = self.phi(g_cumsum * skills)

        if 'ic' in active_features:
            if is_wins:
                df_values['cumsum_correct'] = df_values.groupby(['user_id', 'item_id'])['correct'].cumsum()
                ic_vals = (df_values['cumsum_correct'] - df_values['correct']).values
            else:
                ic_vals = df_values.groupby(['user_id', 'item_id']).cumcount().values
            res[:, -2] = self.phi(ic_vals.astype(self.xp.float32))

        if 'tc' in active_features:
            if is_wins:
                df_values['cumsum_correct_tc'] = df_values.groupby('user_id')['correct'].cumsum()
                tc_vals = (df_values['cumsum_correct_tc'] - df_values['correct']).values
            else:
                tc_vals = df_values.groupby('user_id').cumcount().values
            res[:, -1] = self.phi(tc_vals.astype(self.xp.float32))

        return res

    def compute_windowed_features(self, df_values, Q_mat, window_lengths, active_features, num_windows, is_wins=False):
        num_skills = Q_mat.shape[1]
        N = len(df_values)
        res = self.xp.zeros((N, (num_skills + 2) * num_windows), dtype=self.xp.float32)
        
        user_ids = df_values["user_id"].values
        time_vals = df_values["timestamp"].values
        corrects = df_values["correct"].values.astype(self.xp.float32)
        
        mask = self.xp.append(self.xp.array([True]), self.xp.array(user_ids[1:] != user_ids[:-1]))
        group_starts = self.xp.nonzero(mask)[0]
        ends = self.xp.append(group_starts[1:], N)
        user_start_idx = self.xp.repeat(group_starts, ends - group_starts)
        
        global_time = self._get_global_time(time_vals, group_starts, ends)

        valid_starts_list = []
        for w_len in window_lengths:
            vs = self.xp.searchsorted(global_time, global_time - w_len, side='left')
            vs = self.xp.maximum(vs, user_start_idx)
            valid_starts_list.append(vs)

        if 'sc' in active_features:
            item_ids = df_values['item_id'].values
            skills_arr = self.xp.array(Q_mat, dtype=self.xp.float32)[item_ids]
            val_arr = skills_arr * corrects[:, None] if is_wins else skills_arr
            
            g_cumsum = self.xp.cumsum(val_arr, axis=0)
            offsets = self.xp.zeros((len(group_starts), val_arr.shape[1]), dtype=val_arr.dtype)
            offsets[1:] = g_cumsum[group_starts[1:] - 1]
            expanded_offsets = self.xp.repeat(offsets, ends - group_starts, axis=0)
            cum_val = g_cumsum - expanded_offsets
            
            res_sc = self.xp.zeros((N, num_skills, num_windows), dtype=self.xp.float32)
            res_sc[:, :, 0] = self.phi((cum_val - val_arr) * skills_arr)
            
            for w_idx, vs in enumerate(valid_starts_list):
                w_cum_val = cum_val - cum_val[vs]
                res_sc[:, :, w_idx + 1] = self.phi((w_cum_val - val_arr) * skills_arr)
                
            res[:, :num_skills * num_windows] = res_sc.reshape(N, -1)

        if 'ic' in active_features:
            df_values = df_values.sort_values(['user_id', 'item_id', 'timestamp']).reset_index(drop=True)
            sorted_user_ids = df_values["user_id"].values
            sorted_item_ids = df_values["item_id"].values
            sorted_time = df_values["timestamp"].values
            sorted_corrects = df_values["correct"].values.astype(self.xp.float32)
            sorted_idx = df_values.index.values

            combo_mask = self.xp.append(
                self.xp.array([True]),
                (sorted_user_ids[1:] != sorted_user_ids[:-1]) | (sorted_item_ids[1:] != sorted_item_ids[:-1])
            )
            c_starts = self.xp.nonzero(combo_mask)[0]
            c_ends = self.xp.append(c_starts[1:], N)
            c_start_idx = self.xp.repeat(c_starts, c_ends - c_starts)
            
            c_global_time = self._get_global_time(sorted_time, c_starts, c_ends)
            
            c_val = sorted_corrects if is_wins else self.xp.ones(N, dtype=self.xp.float32)
            c_cumsum = self.xp.cumsum(c_val)
            c_offsets = self.xp.zeros(len(c_starts), dtype=c_val.dtype)
            c_offsets[1:] = c_cumsum[c_starts[1:] - 1]
            c_cum_val = c_cumsum - self.xp.repeat(c_offsets, c_ends - c_starts)
            
            res_ic = self.xp.zeros((N, num_windows), dtype=self.xp.float32)
            res_ic[sorted_idx, 0] = self.phi(c_cum_val - c_val)
            
            for w_idx, w_len in enumerate(window_lengths):
                cvs = self.xp.searchsorted(c_global_time, c_global_time - w_len, side='left')
                cvs = self.xp.maximum(cvs, c_start_idx)
                w_c_cum = c_cum_val - c_cum_val[cvs]
                res_ic[sorted_idx, w_idx + 1] = self.phi(w_c_cum - c_val)
                
            res[:, -2 * num_windows:-1 * num_windows] = res_ic

        if 'tc' in active_features:
            t_val = corrects if is_wins else self.xp.ones(N, dtype=self.xp.float32)
            t_cumsum = self.xp.cumsum(t_val)
            t_offsets = self.xp.zeros(len(group_starts), dtype=t_val.dtype)
            t_offsets[1:] = t_cumsum[group_starts[1:] - 1]
            t_cum_val = t_cumsum - self.xp.repeat(t_offsets, ends - group_starts)
            
            res_tc = self.xp.zeros((N, num_windows), dtype=self.xp.float32)
            res_tc[:, 0] = self.phi(t_cum_val - t_val)
            
            for w_idx, vs in enumerate(valid_starts_list):
                w_t_cum = t_cum_val - t_cum_val[vs]
                res_tc[:, w_idx + 1] = self.phi(w_t_cum - t_val)
                
            res[:, -1 * num_windows:] = res_tc

        return res


class Encoder:
    def __init__(self, df, Q_mat, active_features, num_windows, window_lengths, device="cpu"):
        self.df_raw = df
        self.Q_mat = Q_mat
        self.active_features = active_features
        self.num_windows = num_windows
        self.window_lengths = window_lengths
        self.device = device
        
        self._set_backend()
        self._initialize_global_matrices()

    def _set_backend(self):
        if self.device == "cuda" and CUDA_AVAILABLE:
            self.xp = cp
            self.xpsparse = cp_sparse
            self.df = cudf.DataFrame(self.df_raw)
            self.encoder_cls = cuOneHotEncoder
            self.strategy = GPUComputeStrategy(self.xp, self.xpsparse)
        else:
            self.device = "cpu"
            self.xp = np
            self.xpsparse = sp_sparse
            self.df = pd.DataFrame(self.df_raw)
            self.encoder_cls = OneHotEncoder
            self.strategy = CPUComputeStrategy(self.xp, self.xpsparse)

    def _initialize_global_matrices(self):
        df_vals = self.xp.array(self.df[["user_id", "item_id", "timestamp", "correct", "skill_id"]].values, dtype=self.xp.float32)
        self.base_sparse = self.xpsparse.csr_matrix(df_vals)

    def _encode_base_features(self):
        matrices = [self.base_sparse]
        
        if 'u' in self.active_features:
            enc_u = self.encoder_cls()
            u_vals = self.df[['user_id']]
            u_encoded = enc_u.fit_transform(u_vals)
            matrices.append(self.xpsparse.csr_matrix(u_encoded))
            
        if 'i' in self.active_features:
            enc_i = self.encoder_cls()
            i_vals = self.df[['item_id']]
            i_encoded = enc_i.fit_transform(i_vals)
            matrices.append(self.xpsparse.csr_matrix(i_encoded))
            
        if 's' in self.active_features:
            import scipy.sparse as sps
            import numpy as np
            
            # 1. Explicitly move item_ids to the CPU
            item_ids_raw = self.df['item_id'].values
            if hasattr(item_ids_raw, 'get'):
                item_ids_cpu = item_ids_raw.get()
            elif hasattr(item_ids_raw, 'to_numpy'):
                item_ids_cpu = item_ids_raw.to_numpy()
            else:
                item_ids_cpu = np.array(item_ids_raw)
                
            # 2. Explicitly move Q_mat to the CPU
            if hasattr(self.Q_mat, 'get'):
                Q_mat_cpu = self.Q_mat.get()
            else:
                Q_mat_cpu = np.array(self.Q_mat)
                
            # 3. Create the base sparse matrix on the CPU
            Q_sparse_cpu = sps.csr_matrix(Q_mat_cpu, dtype=np.float32)
            
            # 4. Perform sparse indexing on the CPU
            # This directly outputs a sparse matrix, completely avoiding the 6GB dense allocation
            skills_sparse_cpu = Q_sparse_cpu[item_ids_cpu]
            
            # 5. Push the resulting sparse matrix directly into GPU memory
            matrices.append(self.xpsparse.csr_matrix(skills_sparse_cpu))
            
        return matrices

    def _process_cumulative_attempts(self):
        return self.strategy.compute_cumulative_features(self.df, self.Q_mat, self.active_features, is_wins=False)

    def _process_cumulative_wins(self):
        return self.strategy.compute_cumulative_features(self.df, self.Q_mat, self.active_features, is_wins=True)

    def _process_windowed_attempts(self):
        return self.strategy.compute_windowed_features(self.df, self.Q_mat, self.window_lengths, self.active_features, self.num_windows, is_wins=False)
        
    def _process_windowed_wins(self):
        return self.strategy.compute_windowed_features(self.df, self.Q_mat, self.window_lengths, self.active_features, self.num_windows, is_wins=True)

    def execute(self):
        matrices = self._encode_base_features()
        
        if 'a' in self.active_features:
            if 'tw' in self.active_features:
                feat_a = self._process_windowed_attempts()
            else:
                feat_a = self._process_cumulative_attempts()
            matrices.append(self.xpsparse.csr_matrix(feat_a))
            
        if 'w' in self.active_features:
            if 'tw' in self.active_features:
                feat_w = self._process_windowed_wins()
            else:
                feat_w = self._process_cumulative_wins()
            matrices.append(self.xpsparse.csr_matrix(feat_w))
            
        return self._build_final_sparse_matrix(matrices)

    def _build_final_sparse_matrix(self, matrices):
        return self.xpsparse.hstack(matrices).tocsr()

if __name__ == "__main__":
    import argparse
    import os
    import pandas as pd
    import scipy.sparse as sp_sparse
    import datasets

    WINDOW_LENGTHS = [3600 * 24 * 30, 3600 * 24 * 7, 3600 * 24, 3600]
    NUM_WINDOWS = len(WINDOW_LENGTHS) + 1

    parser = argparse.ArgumentParser(description='Encode sparse feature matrix for logistic regression.')
    parser.add_argument('--dataset', type=str, default='assistments12')
    parser.add_argument('-u', action='store_true')
    parser.add_argument('-i', action='store_true')
    parser.add_argument('-s', action='store_true')
    parser.add_argument('-ic', action='store_true')
    parser.add_argument('-sc', action='store_true')
    parser.add_argument('-tc', action='store_true')
    parser.add_argument('-w', action='store_true')
    parser.add_argument('-a', action='store_true')
    parser.add_argument('-tw', action='store_true')
    parser.add_argument('--force-cpu', action='store_true')
    args = parser.parse_args()

    data_path = os.path.join(datasets.DATA_FOLDER, args.dataset)

    df = pd.read_csv(os.path.join(data_path, 'preprocessed_data.csv'), sep="\t")
    df = df[["user_id", "item_id", "timestamp", "correct", "skill_id"]]
    Q_mat = sp_sparse.load_npz(os.path.join(data_path, 'q_mat.npz')).toarray()

    all_features = ['u', 'i', 's', 'ic', 'sc', 'tc', 'w', 'a', 'tw']
    active_features = [feature for feature in all_features if vars(args)[feature]]
    features_suffix = ''.join(active_features)

    target_device = "cpu" if args.force_cpu else "cuda"

    encoder = Encoder(
        df=df,
        Q_mat=Q_mat,
        active_features=active_features,
        num_windows=NUM_WINDOWS if 'tw' in active_features else 1,
        window_lengths=WINDOW_LENGTHS if 'tw' in active_features else [],
        device=target_device
    )
    
    X = encoder.execute()

    if encoder.device == "cuda":
        X = X.get()

    output_file = os.path.join(data_path, f"X-{features_suffix}.npz")
    sp_sparse.save_npz(output_file, X)