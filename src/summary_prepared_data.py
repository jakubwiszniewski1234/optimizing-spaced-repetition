import os
import argparse
import numpy as np
import pandas as pd
from scipy import sparse

import datasets


def discover_prepared_datasets(data_folder):
    """Finds all subdirectories in DATA_FOLDER that contain preprocessed_data.csv."""
    found = []
    if not os.path.isdir(data_folder):
        return found
    for entry in sorted(os.listdir(data_folder)):
        sub_path = os.path.join(data_folder, entry)
        if os.path.isdir(sub_path) and os.path.exists(os.path.join(sub_path, "preprocessed_data.csv")):
            found.append(entry)
    return found


def summarize_dataset(dataset_name, data_folder=datasets.DATA_FOLDER):
    dataset_dir = os.path.join(data_folder, dataset_name)
    csv_path = os.path.join(dataset_dir, "preprocessed_data.csv")
    qmat_path = os.path.join(dataset_dir, "q_mat.npz")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing {csv_path}. Run Prepare('{dataset_name}').prepare(save=True) first.")

    # Load only ID columns in int32 for fast execution and minimal RAM on large datasets
    df = pd.read_csv(
        csv_path,
        sep="\t",
        usecols=["user_id", "item_id", "skill_id"],
        dtype={
            "user_id": np.int32,
            "item_id": np.int32,
            "skill_id": np.int32,
        },
    )

    n_interactions = int(len(df))
    n_students = int(df["user_id"].nunique())
    n_items = int(df["item_id"].nunique())
    n_unique_skill_combos = int(df["skill_id"].nunique())

    # If q_mat.npz exists, also read the number of individual atomic skills (Q_mat columns)
    if os.path.exists(qmat_path):
        q_mat = sparse.load_npz(qmat_path)
        n_atomic_skills = int(q_mat.shape[1])
        skills_display = (
            f"{n_unique_skill_combos:,} ({n_atomic_skills:,} atomic)"
            if n_unique_skill_combos != n_atomic_skills
            else f"{n_unique_skill_combos:,}"
        )
    else:
        n_atomic_skills = n_unique_skill_combos
        skills_display = f"{n_unique_skill_combos:,}"

    return {
        "dataset": dataset_name,
        "num of interactions after cleaning and deduplication": n_interactions,
        "number of students after filtrating min_interactions": n_students,
        "number of unique items": n_items,
        "number of unique skills": n_unique_skill_combos,
        "atomic_skills_qmat": n_atomic_skills,
        "skills_display": skills_display,
    }


def format_markdown_table(rows):
    headers = [
        "dataset",
        "num of interactions after cleaning and deduplication",
        "number of students after filtrating min_interactions",
        "number of unique items",
        "number of unique skills",
    ]

    formatted_rows = []
    for r in rows:
        formatted_rows.append([
            r["dataset"],
            f"{r['num of interactions after cleaning and deduplication']:,}",
            f"{r['number of students after filtrating min_interactions']:,}",
            f"{r['number of unique items']:,}",
            r["skills_display"],
        ])

    col_widths = [
        max(len(headers[i]), max((len(row[i]) for row in formatted_rows), default=0))
        for i in range(len(headers))
    ]

    header_line = "| " + " | ".join(headers[i].ljust(col_widths[i]) for i in range(len(headers))) + " |"
    sep_line = "| " + " | ".join("-" * col_widths[i] for i in range(len(headers))) + " |"
    body_lines = [
        "| " + " | ".join(row[i].ljust(col_widths[i]) for i in range(len(headers))) + " |"
        for row in formatted_rows
    ]

    return "\n".join([header_line, sep_line] + body_lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate summary statistics table for prepared datasets.")
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=None,
        help="Dataset names to include (e.g., --datasets algebra05 assistments12 neurips2020). Defaults to all prepared datasets in DATA_FOLDER.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output CSV path (default: <DATA_FOLDER>/prepared_datasets_summary.csv)",
    )
    args = parser.parse_args()

    data_folder = str(datasets.DATA_FOLDER)
    target_datasets = args.datasets if args.datasets is not None else discover_prepared_datasets(data_folder)

    if not target_datasets:
        raise RuntimeError(f"No prepared datasets found in {data_folder}.")

    summary_rows = [summarize_dataset(ds, data_folder=data_folder) for ds in target_datasets]

    print("\n" + format_markdown_table(summary_rows) + "\n")

    # Save clean numeric CSV with the exact requested columns
    export_cols = [
        "dataset",
        "num of interactions after cleaning and deduplication",
        "number of students after filtrating min_interactions",
        "number of unique items",
        "number of unique skills",
    ]
    out_df = pd.DataFrame(summary_rows)[export_cols]
    out_path = args.out or os.path.join(data_folder, "prepared_datasets_summary.csv")
    out_df.to_csv(out_path, index=False)
    print(f"Saved summary table CSV to: {out_path}")