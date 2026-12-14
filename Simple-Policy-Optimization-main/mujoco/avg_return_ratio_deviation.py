import os
import numpy as np
import pandas as pd


def analyze_run(run_dir, return_tag="charts_episodic_return", ratio_tag="charts_ratio_deviation"):
    """
    Analyzes a single run directory:
    - Computes mean episodic return over the last 10% of training steps.
    - Returns the full ratio deviation DataFrame across training for that seed.
    """
    last_10_mean = None
    df_ratio = pd.DataFrame()

    # 1. Episodic Return (Last 10% of steps)
    return_csv = os.path.join(run_dir, f"{return_tag}.csv")
    if os.path.exists(return_csv):
        df_return = pd.read_csv(return_csv)
        if not df_return.empty and {"training_step", "value"}.issubset(df_return.columns):
            df_return = df_return.sort_values("training_step")
            max_step = df_return["training_step"].max()
            min_step = df_return["training_step"].min()
            threshold_step = min_step + 0.9 * (max_step - min_step)

            last_10_df = df_return[df_return["training_step"] >= threshold_step]
            if not last_10_df.empty:
                last_10_mean = float(last_10_df["value"].mean())
        else:
            print(f"Warning: {return_csv} is empty or missing required columns.")
    else:
        print(f"Warning: Could not find {return_csv}")

    # 2. Ratio Deviation (Full trajectory per seed, preserving each batch/row)
    ratio_csv = os.path.join(run_dir, f"{ratio_tag}.csv")
    if os.path.exists(ratio_csv):
        raw_ratio = pd.read_csv(ratio_csv)
        if not raw_ratio.empty and {"training_step", "value"}.issubset(raw_ratio.columns):
            df_ratio = raw_ratio.dropna(subset=["value"]).copy()
            df_ratio["_orig_order"] = np.arange(len(df_ratio))
            df_ratio = df_ratio.sort_values(["training_step", "_orig_order"]).reset_index(drop=True)
            df_ratio["batch_idx"] = np.arange(1, len(df_ratio) + 1)
            df_ratio["batch_in_step"] = df_ratio.groupby("training_step").cumcount() + 1
            df_ratio = df_ratio[["training_step", "batch_idx", "batch_in_step", "value"]]
        else:
            print(f"Warning: {ratio_csv} is empty or missing required columns.")
    else:
        print(f"Warning: Could not find {ratio_csv}")

    return last_10_mean, df_ratio


def analyze_algorithm(run_dirs, algo_name, return_tag="charts_episodic_return", ratio_tag="charts_ratio_deviation"):
    """
    Aggregates last-10% return across seeds and collects per-seed ratio deviation rows.
    """
    last_10_pct_returns = []
    ratio_frames = []

    for seed_idx, run_dir in enumerate(run_dirs, start=1):
        last_10_mean, df_ratio = analyze_run(run_dir, return_tag=return_tag, ratio_tag=ratio_tag)
        if last_10_mean is not None:
            last_10_pct_returns.append(last_10_mean)
        if not df_ratio.empty:
            df_ratio = df_ratio.copy()
            df_ratio.insert(0, "seed", seed_idx)
            df_ratio.insert(0, "algorithm", algo_name)
            ratio_frames.append(df_ratio)

    all_ratios_df = pd.concat(ratio_frames, ignore_index=True) if ratio_frames else pd.DataFrame(
        columns=["algorithm", "seed", "training_step", "batch_idx", "batch_in_step", "value"]
    )

    return {
        "return_mean": float(np.mean(last_10_pct_returns)) if last_10_pct_returns else None,
        "return_std": float(np.std(last_10_pct_returns)) if last_10_pct_returns else None,
        "ratios_df": all_ratios_df,
    }


if __name__ == "__main__":
    ppo_runs = [
        "PointMaze_UMaze-v3/python_ppo_0.2_layers_3_mini_bs_512_seed_1",
        "PointMaze_UMaze-v3/python_ppo_0.2_layers_3_mini_bs_512_seed_2",
        "PointMaze_UMaze-v3/python_ppo_0.2_layers_3_mini_bs_512_seed_3",
        "PointMaze_UMaze-v3/python_ppo_0.2_layers_3_mini_bs_512_seed_4",
        "PointMaze_UMaze-v3/python_ppo_0.2_layers_3_mini_bs_512_seed_5",
    ]

    spo_runs = [
        "PointMaze_UMaze-v3/python_spo_0.2_layers_3_mini_bs_512_seed_1",
        "PointMaze_UMaze-v3/python_spo_0.2_layers_3_mini_bs_512_seed_2",
        "PointMaze_UMaze-v3/python_spo_0.2_layers_3_mini_bs_512_seed_3",
        "PointMaze_UMaze-v3/python_spo_0.2_layers_3_mini_bs_512_seed_4",
        "PointMaze_UMaze-v3/python_spo_0.2_layers_3_mini_bs_512_seed_5",
    ]

    # --- PPO ---
    ppo_stats = analyze_algorithm(ppo_runs, "PPO", return_tag="charts_episodic_return", ratio_tag="charts_ratio_deviation")
    print("--- PPO Results ---")
    print(f"Last 10% Return (Mean ± Std): {ppo_stats['return_mean']:.2f} ± {ppo_stats['return_std']:.2f}")

    #change this path to the desired output directory for PPO results
    output_dir_ppo = "PointMaze_UMaze-v3/python_ppo_0.2_layers_3_mini_bs_512_summary"
    
    os.makedirs(output_dir_ppo, exist_ok=True)
    pd.DataFrame([{"algorithm": "PPO", "return_mean": ppo_stats["return_mean"], "return_std": ppo_stats["return_std"],}]).to_csv(
        os.path.join(output_dir_ppo, "summary.csv"), index=False
    )
    ppo_stats["ratios_df"].to_csv(os.path.join(output_dir_ppo, "ratio_deviation_per_seed.csv"), index=False)

    # --- SPO ---
    spo_stats = analyze_algorithm(spo_runs, "SPO", return_tag="charts_episodic_return", ratio_tag="charts_ratio_deviation")
    print("\n--- SPO Results ---")
    print(f"Last 10% Return (Mean ± Std): {spo_stats['return_mean']:.2f} ± {spo_stats['return_std']:.2f}")

    #change this 
    output_dir_spo = "PointMaze_UMaze-v3/python_spo_0.2_layers_3_mini_bs_512_summary"
    
    os.makedirs(output_dir_spo, exist_ok=True)
    pd.DataFrame([{"algorithm": "SPO", "return_mean": spo_stats["return_mean"], "return_std": spo_stats["return_std"],}]).to_csv(
        os.path.join(output_dir_spo, "summary.csv"), index=False
    )
    spo_stats["ratios_df"].to_csv(os.path.join(output_dir_spo, "ratio_deviation_per_seed.csv"), index=False)