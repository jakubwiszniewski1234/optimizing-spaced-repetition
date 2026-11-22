import os
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import sparse

from time_windows import TimeWindowQueue

try:
    import datasets
    DATA_FOLDER = datasets.DATA_FOLDER
except ImportError:
    DATA_FOLDER = "../data/"

DEFAULT_WINDOWS = [
    30 * 24 * 3600,
    7 * 24 * 3600,
    24 * 3600,
    3600,
    2400,
    1800,
    1500,
    1200,
    900,
    600,
    300,
    60,
]


def format_duration(seconds: int) -> str:
    if seconds % 86400 == 0:
        return f"{seconds // 86400}d"
    if seconds % 3600 == 0:
        return f"{seconds // 3600}h"
    if seconds % 60 == 0:
        return f"{seconds // 60}m"
    return f"{seconds}s"


def analyze_time_windows(
    dataset: str,
    window_lengths: list[int] = DEFAULT_WINDOWS,
    level: str = "user",
) -> pd.DataFrame:
    data_path = os.path.join(DATA_FOLDER, dataset)
    df = pd.read_csv(os.path.join(data_path, "preprocessed_data.csv"), sep="\t")
    df = df[["user_id", "item_id", "timestamp"]]

    all_counts = []

    if level == "user":
        for _, df_user in df.groupby("user_id", sort=False):
            queue = TimeWindowQueue(window_lengths)
            for ts in df_user["timestamp"].values:
                all_counts.append(queue.get_counters(ts))
                queue.push(ts)
    elif level == "skill":
        q_mat = sparse.load_npz(os.path.join(data_path, "q_mat.npz")).toarray()
        q_mat_dict = defaultdict(list)
        for item_id, skill_id in np.argwhere(q_mat == 1):
            q_mat_dict[item_id].append(skill_id)

        for _, df_user in df.groupby("user_id", sort=False):
            queues = defaultdict(lambda: TimeWindowQueue(window_lengths))
            for item_id, ts in zip(df_user["item_id"].values, df_user["timestamp"].values):
                for skill_id in q_mat_dict[item_id]:
                    all_counts.append(queues[skill_id].get_counters(ts))
                    queues[skill_id].push(ts)

    counts_matrix = np.asarray(all_counts, dtype=np.float64)
    labels = ["All-time"] + [format_duration(w) for w in window_lengths]

    rows = []
    for idx, label in enumerate(labels):
        col = counts_matrix[:, idx]
        rows.append({
            "window": label,
            "seconds": np.inf if idx == 0 else window_lengths[idx - 1],
            "non_zero_%": (col > 0).mean() * 100,
            "mean": np.mean(col),
            "median": np.median(col),
            "p90": np.percentile(col, 90),
            "max": int(np.max(col)),
            "mean_log1p": np.mean(np.log1p(col)),
        })

    summary_df = pd.DataFrame(rows)
    print(f"Dataset: {dataset} | Level: {level} | Evaluated samples: {len(counts_matrix)}")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    return summary_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze TimeWindowQueue count distributions for a dataset.")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name (e.g., algebra05, neurips2020).")
    parser.add_argument(
        "--windows",
        type=int,
        nargs="+",
        default=DEFAULT_WINDOWS,
        help="Window lengths in seconds (defaults to DAS3H WINDOW_LENGTHS).",
    )
    parser.add_argument(
        "--level",
        type=str,
        choices=["user", "skill"],
        default="user",
        help="Count total user history ('user', like -tc) or per-skill history ('skill', like -sc).",
    )
    args = parser.parse_args()

    analyze_time_windows(args.dataset, args.windows, args.level)