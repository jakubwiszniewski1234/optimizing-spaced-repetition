import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

import datasets


# Standard DAS3H windows in seconds: 1 hour, 1 day, 7 days, 30 days, infinity
DEFAULT_DAS3H_WINDOWS = [3600, 86400, 604800, 2592000, np.inf]
DEFAULT_DAS3H_LABELS = ["1h", "1d", "7d", "30d", "∞"]

# Example custom (-cj) windows in seconds (override via --cj_windows)
DEFAULT_CJ_WINDOWS = [np.inf, 7776000, 2592000, 1209600, 604800, 3600, 600, 300, 180, 60][::-1]


def format_seconds_short(sec):
    if np.isinf(sec):
        return "∞"
    sec = float(sec)
    if sec < 60:
        return f"{int(sec)}s"
    if sec < 3600:
        return f"{sec / 60:.0f}m" if sec % 60 == 0 else f"{sec / 60:.1f}m"
    if sec < 86400:
        return f"{sec / 3600:.0f}h" if sec % 3600 == 0 else f"{sec / 3600:.1f}h"
    if sec < 604800:
        return f"{sec / 86400:.0f}d" if sec % 86400 == 0 else f"{sec / 86400:.1f}d"
    if sec < 2592000:
        return f"{sec / 604800:.0f}w" if sec % 604800 == 0 else f"{sec / 604800:.1f}w"
    return f"{sec / 2592000:.0f}mo" if sec % 2592000 == 0 else f"{sec / 2592000:.1f}mo"


def load_preprocessed(data_path):
    csv_path = os.path.join(data_path, "preprocessed_data.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Could not find {csv_path}. Run Prepare first.")

    df = pd.read_csv(
        csv_path,
        sep="\t",
        usecols=["user_id", "item_id", "timestamp", "correct", "skill_id"],
        dtype={
            "user_id": np.int32,
            "item_id": np.int32,
            "timestamp": np.int64,
            "correct": np.int8,
            "skill_id": np.int32,
        },
    )
    return df


def compute_temporal_stats(df, das3h_wins, cj_wins, sample_users=10000, seed=42):
    u = df["user_id"].to_numpy()
    s = df["skill_id"].to_numpy()
    t = df["timestamp"].to_numpy()
    y = df["correct"].to_numpy()

    # 1. Per-student overall inter-trial lags (any skill) & student active lifespans
    order_u = np.lexsort((t, u))
    u_u = u[order_u]
    t_u = t[order_u]

    same_u = u_u[1:] == u_u[:-1]
    dt_user = t_u[1:][same_u] - t_u[:-1][same_u]

    # Student active span (max_t - min_t) and trial counts per student
    u_changes = np.flatnonzero(np.concatenate(([True], u_u[1:] != u_u[:-1])))
    u_starts = u_changes
    u_ends = np.concatenate((u_changes[1:] - 1, [len(u_u) - 1]))
    student_spans = t_u[u_ends] - t_u[u_starts]
    student_counts = (u_ends - u_starts) + 1

    # 2. Same-skill inter-trial lags (exact signal used by DAS3H / DAS3H-CJ windows)
    order_us = np.lexsort((t, s, u))
    u_us = u[order_us]
    s_us = s[order_us]
    t_us = t[order_us]
    y_us = y[order_us]

    same_us = (u_us[1:] == u_us[:-1]) & (s_us[1:] == s_us[:-1])
    dt_skill = t_us[1:][same_us] - t_us[:-1][same_us]
    y_skill_repeat = y_us[1:][same_us]

    # Per-student median same-skill lag
    u_rep = u_us[1:][same_us]
    rep_df = pd.DataFrame({"u": u_rep, "dt": dt_skill})
    student_median_dt = rep_df.groupby("u")["dt"].median().to_numpy()

    # 3. Exclusive bucket occupancy (% of repeat skill interactions falling in each (W_{k-1}, W_k])
    def bucket_shares(lags, windows):
        edges = np.asarray(windows, dtype=np.float64)
        idx = np.searchsorted(edges, lags, side="right")
        counts = np.bincount(idx, minlength=len(edges))[:len(edges)]
        return counts / max(1, len(lags))

    das3h_shares = bucket_shares(dt_skill, das3h_wins)
    cj_shares = bucket_shares(dt_skill, cj_wins)

    # 4. Multi-item capture per window on a sample of students (how many historical items fall in [0, W_k])
    unique_users = u_us[u_starts]
    rng = np.random.default_rng(seed)
    if len(unique_users) > sample_users:
        chosen_users = np.sort(rng.choice(unique_users, size=sample_users, replace=False))
        mask_sample = np.isin(u_us, chosen_users)
        u_sub, s_sub, t_sub = u_us[mask_sample], s_us[mask_sample], t_us[mask_sample]
    else:
        u_sub, s_sub, t_sub = u_us, s_us, t_us

    def avg_items_per_window(u_arr, s_arr, t_arr, windows):
        # Group boundaries for (user_id, skill_id)
        grp_starts = np.flatnonzero(
            np.concatenate(([True], (u_arr[1:] != u_arr[:-1]) | (s_arr[1:] != s_arr[:-1])))
        )
        grp_ends = np.concatenate((grp_starts[1:], [len(u_arr)]))
        totals = np.zeros(len(windows), dtype=np.float64)
        n_trials = len(u_arr)

        for st, en in zip(grp_starts, grp_ends):
            if en - st <= 1:
                continue
            ts_seq = t_arr[st:en]
            idx_cur = np.arange(en - st)
            for w_idx, w_val in enumerate(windows):
                if np.isinf(w_val):
                    totals[w_idx] += np.sum(idx_cur)
                else:
                    left_idx = np.searchsorted(ts_seq, ts_seq - w_val, side="left")
                    totals[w_idx] += np.sum(idx_cur - left_idx)
        return totals / max(1, n_trials)

    das3h_mean_items = avg_items_per_window(u_sub, s_sub, t_sub, das3h_wins)
    cj_mean_items = avg_items_per_window(u_sub, s_sub, t_sub, cj_wins)

    return {
        "n_interactions": len(df),
        "n_students": len(unique_users),
        "student_spans": student_spans,
        "student_counts": student_counts,
        "student_median_dt": student_median_dt,
        "dt_user": dt_user,
        "dt_skill": dt_skill,
        "y_skill_repeat": y_skill_repeat,
        "das3h_shares": das3h_shares,
        "cj_shares": cj_shares,
        "das3h_mean_items": das3h_mean_items,
        "cj_mean_items": cj_mean_items,
    }


def plot_pretraining_analysis(stats, dataset_name, das3h_wins, cj_wins, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5), constrained_layout=True)

    # Shared log10 time axis ticks (1s, 1m, 10m, 1h, 6h, 1d, 7d, 30d, 180d)
    ref_ticks_sec = [1, 60, 600, 3600, 21600, 86400, 604800, 2592000, 15552000]
    ref_tick_labels = ["1s", "1m", "10m", "1h", "6h", "1d", "7d", "30d", "180d"]

    dt_skill_pos = stats["dt_skill"][stats["dt_skill"] > 0]
    dt_user_pos = stats["dt_user"][stats["dt_user"] > 0]
    zero_skill_frac = float(np.mean(stats["dt_skill"] == 0))

    max_sec = max(float(dt_skill_pos.max()), float(dt_user_pos.max()), 2592000.0 * 2)
    log_bins = np.linspace(0, np.log10(max_sec), 75)

    # -------------------------------------------------------------------------
    # PANEL A: Log-Scale Inter-Trial Lag Distribution + Window Boundaries
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    ax.hist(
        np.log10(dt_user_pos),
        bins=log_bins,
        density=True,
        alpha=0.32,
        color="#7f8c8d",
        label="Any-item lag Δt (student session rhythm)",
    )
    ax.hist(
        np.log10(dt_skill_pos),
        bins=log_bins,
        density=True,
        alpha=0.55,
        color="#1f77b4",
        label=f"Same-skill lag Δt (Δt=0s: {zero_skill_frac:.1%})",
    )

    for i, w in enumerate(w for w in das3h_wins if np.isfinite(w)):
        ax.axvline(
            np.log10(w),
            color="#d62728",
            linestyle="--",
            linewidth=1.5,
            label="Standard DAS3H cutoffs" if i == 0 else None,
        )

    for i, w in enumerate(w for w in cj_wins if np.isfinite(w)):
        ax.axvline(
            np.log10(w),
            color="#2ca02c",
            linestyle=":",
            linewidth=1.8,
            label="Custom (-cj) cutoffs" if i == 0 else None,
        )

    valid_ticks = [(np.log10(s), lbl) for s, lbl in zip(ref_ticks_sec, ref_tick_labels) if np.log10(s) <= np.log10(max_sec)]
    ax.set_xticks([x[0] for x in valid_ticks])
    ax.set_xticklabels([x[1] for x in valid_ticks], fontsize=9)
    ax.set_xlabel("Elapsed Time Between Trials (log10 scale)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Density", fontsize=10.5, fontweight="bold")
    ax.set_title("A. Inter-Trial Time Lag Distribution vs. Window Boundaries", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(fontsize=8.5, frameon=True)

    # -------------------------------------------------------------------------
    # PANEL B: Empirical Retention Decay Curve Across Time Lags
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    lag_all = stats["dt_skill"]
    y_all = stats["y_skill_repeat"]

    # Bin positive lags on log10 scale + include a dedicated bin for lag == 0s
    decay_edges = np.linspace(0, np.log10(max_sec), 28)
    bin_centers = []
    bin_acc = []
    bin_se = []

    if np.sum(lag_all == 0) >= 50:
        y0 = y_all[lag_all == 0]
        bin_centers.append(-0.3)
        bin_acc.append(float(np.mean(y0)))
        bin_se.append(float(np.std(y0) / np.sqrt(len(y0))))

    log_pos = np.log10(np.maximum(lag_all, 1))
    pos_mask = lag_all > 0
    bin_idx = np.digitize(log_pos[pos_mask], decay_edges)
    y_pos = y_all[pos_mask]

    for b in range(1, len(decay_edges)):
        m = bin_idx == b
        if np.sum(m) >= 50:
            yb = y_pos[m]
            bin_centers.append(0.5 * (decay_edges[b - 1] + decay_edges[b]))
            bin_acc.append(float(np.mean(yb)))
            bin_se.append(float(np.std(yb) / np.sqrt(len(yb))))

    bin_centers = np.array(bin_centers)
    bin_acc = np.array(bin_acc)
    bin_se = np.array(bin_se)

    ax.plot(bin_centers, bin_acc, marker="o", linewidth=2.2, color="#1f77b4", label="Empirical P(correct | Δt_skill)")
    ax.fill_between(bin_centers, bin_acc - 1.96 * bin_se, bin_acc + 1.96 * bin_se, color="#1f77b4", alpha=0.18, label="95% CI")

    for i, w in enumerate(w for w in das3h_wins if np.isfinite(w)):
        ax.axvline(np.log10(w), color="#d62728", linestyle="--", linewidth=1.4, label="DAS3H cutoff" if i == 0 else None)
    for i, w in enumerate(w for w in cj_wins if np.isfinite(w)):
        ax.axvline(np.log10(w), color="#2ca02c", linestyle=":", linewidth=1.7, label="Custom (-cj) cutoff" if i == 0 else None)

    ax.set_xticks([x[0] for x in valid_ticks])
    ax.set_xticklabels([x[1] for x in valid_ticks], fontsize=9)
    ax.set_xlabel("Time Since Last Attempt on Same Skill (log10 scale)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Empirical Correctness Rate", fontsize=10.5, fontweight="bold")
    ax.set_title("B. Empirical Forgetting Curve & Window Cutoff Alignment", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(fontsize=8.5, frameon=True)

    # -------------------------------------------------------------------------
    # PANEL C: Student Population Temporal Heterogeneity
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    spans_pos = stats["student_spans"][stats["student_spans"] > 0]
    med_dt_pos = stats["student_median_dt"][stats["student_median_dt"] > 0]

    span_bins = np.linspace(0, np.log10(max(float(spans_pos.max()), 2592000.0 * 2)), 45)
    ax.hist(
        np.log10(spans_pos),
        bins=span_bins,
        alpha=0.55,
        color="#9467bd",
        density=True,
        label=f"Student total active span (median: {format_seconds_short(np.median(spans_pos))})",
    )
    ax.hist(
        np.log10(med_dt_pos),
        bins=span_bins,
        alpha=0.55,
        color="#ff7f0e",
        density=True,
        label=f"Student median skill lag (median: {format_seconds_short(np.median(med_dt_pos))})",
    )

    for w in [3600, 86400, 604800, 2592000]:
        if np.log10(w) <= span_bins[-1]:
            ax.axvline(np.log10(w), color="#444444", linestyle="--", linewidth=1.0, alpha=0.7)

    span_ticks = [(np.log10(s), lbl) for s, lbl in zip(ref_ticks_sec, ref_tick_labels) if np.log10(s) <= span_bins[-1]]
    ax.set_xticks([x[0] for x in span_ticks])
    ax.set_xticklabels([x[1] for x in span_ticks], fontsize=9)
    ax.set_xlabel("Duration (log10 scale)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Density Across Students", fontsize=10.5, fontweight="bold")
    ax.set_title(f"C. Student Temporal Horizons ({stats['n_students']:,} students)", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(fontsize=8.5, frameon=True)

    # -------------------------------------------------------------------------
    # PANEL D: Exclusive Bucket Occupancy (DAS3H vs. Custom -cj)
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    das3h_lbls = [f"≤{format_seconds_short(w)}" if np.isfinite(w) else f">{format_seconds_short(das3h_wins[-2])}" for w in das3h_wins]
    cj_lbls = [f"≤{format_seconds_short(w)}" if np.isfinite(w) else f">{format_seconds_short(cj_wins[-2])}" for w in cj_wins]

    # Plot stacked horizontal bars comparing how repeat skill trials are partitioned across windows
    y_pos_bars = [1.0, 0.0]
    cmap_d = plt.get_cmap("Blues")
    cmap_c = plt.get_cmap("Greens")

    left = 0.0
    for i, (share, lbl) in enumerate(zip(stats["das3h_shares"], das3h_lbls)):
        color = cmap_d(0.35 + 0.55 * (i / max(1, len(das3h_lbls) - 1)))
        ax.barh(1.0, share * 100.0, left=left, height=0.42, color=color, edgecolor="white", linewidth=1.2)
        if share >= 0.06:
            ax.text(left + share * 50.0, 1.0, f"{lbl}\n({share:.0%})", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#111111")
        left += share * 100.0

    left = 0.0
    for i, (share, lbl) in enumerate(zip(stats["cj_shares"], cj_lbls)):
        color = cmap_c(0.35 + 0.55 * (i / max(1, len(cj_lbls) - 1)))
        ax.barh(0.0, share * 100.0, left=left, height=0.42, color=color, edgecolor="white", linewidth=1.2)
        if share >= 0.055:
            ax.text(left + share * 50.0, 0.0, f"{lbl}\n({share:.0%})", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")
        left += share * 100.0

    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels(["Custom (-cj)\nWindows", "Standard DAS3H\nWindows"], fontsize=10, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of Repeat Skill Interactions Captured in Exclusive Window (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("D. Pre-Training Window Occupancy Partitioning", fontsize=11.5, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.3)

    fig.suptitle(
        f"{dataset_name} — Pre-Training Temporal Distribution & Window Diagnostics ({stats['n_interactions']:,} interactions)",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved pre-training diagnostic figure to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze student timestamp distributions and time-window coverage before training.")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name (e.g., algebra05, assistments12, neurips2020)")
    parser.add_argument(
        "--cj_windows",
        type=float,
        nargs="+",
        default=None,
        help="Custom window cutoffs in seconds (e.g., --cj_windows 600 3600 21600 86400 604800 2592000). 'inf' is appended automatically if omitted.",
    )
    parser.add_argument("--out", type=str, default=None, help="Output PNG path")
    args = parser.parse_args()

    if args.cj_windows is not None:
        cj_wins = sorted(args.cj_windows)
        if np.isfinite(cj_wins[-1]):
            cj_wins.append(np.inf)
    else:
        cj_wins = DEFAULT_CJ_WINDOWS

    data_path = os.path.join(datasets.DATA_FOLDER, args.dataset)
    df = load_preprocessed(data_path)
    stats = compute_temporal_stats(df, DEFAULT_DAS3H_WINDOWS, cj_wins)

    print(f"=== Pre-Training Temporal Summary: {args.dataset} ===")
    print(f"Total interactions : {stats['n_interactions']:,}")
    print(f"Total students     : {stats['n_students']:,}")
    print(f"Repeat skill trials: {len(stats['dt_skill']):,} ({len(stats['dt_skill']) / max(1, stats['n_interactions']):.1%} of dataset)")
    print(f"Student span (med) : {format_seconds_short(np.median(stats['student_spans']))} (90th pct: {format_seconds_short(np.percentile(stats['student_spans'], 90))})")
    print(f"Skill lag percentiles -> 10%: {format_seconds_short(np.percentile(stats['dt_skill'], 10))}, "
          f"25%: {format_seconds_short(np.percentile(stats['dt_skill'], 25))}, "
          f"50%: {format_seconds_short(np.percentile(stats['dt_skill'], 50))}, "
          f"75%: {format_seconds_short(np.percentile(stats['dt_skill'], 75))}, "
          f"90%: {format_seconds_short(np.percentile(stats['dt_skill'], 90))}")

    print("\n--- Standard DAS3H Window Occupancy & Mean Prior Items Detected ---")
    for i, w in enumerate(DEFAULT_DAS3H_WINDOWS):
        lbl = f"≤ {format_seconds_short(w)}" if np.isfinite(w) else f"> {format_seconds_short(DEFAULT_DAS3H_WINDOWS[-2])}"
        print(f"  Window {i+1} ({lbl:<8}): {stats['das3h_shares'][i]:6.2%} of repeat lags | avg {stats['das3h_mean_items'][i]:.2f} prior items in cumulative window")

    print("\n--- Custom (-cj) Window Occupancy & Mean Prior Items Detected ---")
    for i, w in enumerate(cj_wins):
        lbl = f"≤ {format_seconds_short(w)}" if np.isfinite(w) else f"> {format_seconds_short(cj_wins[-2])}"
        print(f"  Window {i+1} ({lbl:<8}): {stats['cj_shares'][i]:6.2%} of repeat lags | avg {stats['cj_mean_items'][i]:.2f} prior items in cumulative window")

    out_path = args.out or os.path.join(data_path, f"pretrain_time_analysis_{args.dataset}.png")
    plot_pretraining_analysis(stats, args.dataset, DEFAULT_DAS3H_WINDOWS, cj_wins, out_path)