import matplotlib.pyplot as plt
import pandas as pd
import os

# 1. Load the semicolon-separated CSV
path = "Humanoid-v4\\python_ppo_0.2_layers_3_mini_bs_512_summary"
df = pd.read_csv(os.path.join(path, "ratio_deviation_per_seed.csv"), sep=";")

# Optional: filter to a single seed (e.g., seed == 1), or average across seeds 1-5
seed_to_plot = 1  # Set to 1, 2, 3, 4, or 5 for one seed; keep None for mean across seeds

if seed_to_plot is not None:
  data = df[df["seed"] == seed_to_plot]
  series = data.pivot(
      index="training_step", columns="batch_in_step", values="value"
  )
  title_suffix = f"Seed {seed_to_plot}"
else:
  series = (
      df.groupby(["training_step", "batch_in_step"])["value"].mean().unstack()
  )
  title_suffix = "Mean Across Seeds"

# 2. Choose which batch_in_step values to plot (or use range(1, 41) for all 40)
batches = [1, 5, 10, 20, 30, 40]
smooth_window = 25  # Set to 1 for unsmoothed raw values

plt.figure(figsize=(11, 5.5))
for b in batches:
  y = series[b].rolling(window=smooth_window, min_periods=1).mean()
  plt.plot(series.index, y, label=f"Batch {b}")

plt.title(f"Ratio Deviation Over Training by Batch ({title_suffix})")
plt.xlabel("Training Step")
plt.ylabel("Ratio Deviation")
plt.legend(title="batch_in_step", ncol=2)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(path, "evolution_by_batch.png"), dpi=150)
plt.show()