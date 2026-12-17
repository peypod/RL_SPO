"""
Figures and result tables for the PPO vs. SPO comparison (poster + report).

Finds every exported run folder <env>/<[python_]algo_eps_layers_L_mini_bs_B_seed_S> next to this file
(folders in sub-folders such as Humanoid-v4/jupyter/ are ignored), keeps only complete runs and writes to
figures/:

    coverage.csv                      which env x eps x algo has which seeds (check this first)
    results_table.csv / .md           final return per env x eps x algo: mean, std, 95% CI, ratio deviation:
                                      mean_ratio_dev = mean |r - 1| over the whole training (averaged over seeds),
                                      max_ratio_dev = largest minibatch mean |r - 1| during training, averaged over
                                      seeds (the paper's Table 1 metric), max_ratio_dev_worst_seed = largest seed
    comparison_table.csv / .md        SPO vs. PPO per env x eps: difference, exact permutation-test p-value and
                                      Welch t-test p-value (needs scipy)
    learning_curves_eps<eps>.png/.pdf average return over env steps, one panel per env, mean +- band over seeds
    eps_sweep.png/.pdf                final return against eps, one panel per env with >= 2 eps values
    captions.md                       a suggested caption per figure (the figures carry no titles, as in the
                                      UZH chart templates)
    ratio_deviation_eps<eps>.png/.pdf mean |r - 1| over training, PPO vs. SPO, dashed line at eps

Final return = mean episodic return over the last 10% of training steps (same definition as
avg_return_ratio_deviation.py). Std uses ddof=1 (sample std), so it is slightly larger than np.std there.

Usage (from this folder):
    python plot_results.py                 # band = 95% confidence interval of the mean over seeds
    python plot_results.py --band std      # band = +- 1 standard deviation
    python plot_results.py --smooth 50     # rolling window in updates for the curves (default 25)
"""
import argparse
import itertools
import math
import os
import random
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

try:
    from scipy import stats
except ImportError:  # the script still works without scipy: table t-quantiles, no Welch test
    stats = None

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")

RUN_RE = re.compile(r"^(?:(python)_)?(ppo|spo)_([0-9.]+)_layers_(\d+)_mini_bs_(\d+)_seed_(\d+)$")
AVG_RETURN = "This is for plotting_average_return.csv"
EPISODIC_RETURN = "charts_episodic_return.csv"
RATIO_DEV = "charts_ratio_deviation.csv"

BATCH_SIZE = 2048          # num_envs (8) x num_steps (256): env steps per update
NUM_UPDATES = 4882         # 10M env steps / 2048
MIN_COMPLETE = 0.95        # a run counts as complete with >= 95% of the updates logged
EXCLUDE_ENVS = {"PointMaze_UMaze-v3"}   # run, but not reported (team decision: only UMazeDense)
# (env, eps) groups left out of the FIGURES only (still in the tables): Humanoid is the only env with eps = 0.3,
# so its 0.3 point would make the eps sweep inconsistent across envs
EXCLUDE_FROM_FIGURES = {("Humanoid-v4", 0.3)}

# UZH chart style, taken from the UZH Excel chart templates (uzh-diagrams-crtx.zip, "UZH line chart.crtx"):
# theme colours accent1..6, Source Sans Pro, 2.25 pt data lines without markers, no chart title, no gridlines,
# no tick marks, a light grey category-axis line, grey axis text, bold legend below the plot.
UZH_BLUE, UZH_CYAN, UZH_APPLE, UZH_GOLD, UZH_ORANGE, UZH_BERRY = (
    "#0028A5", "#4AC9E3", "#A4D233", "#FFC845", "#FC4C02", "#BF0D3E")
UZH_GREY_DARK, UZH_GREY_LIGHT = "#666666", "#D7D7D7"
TEXT_GREY = "#595959"      # tx1 at lumMod 65% / lumOff 35% (axis titles and tick labels)
AXIS_GREY = "#D9D9D9"      # tx1 at lumMod 15% / lumOff 85% (axis line)
LINE_WIDTH = 2.25          # 28575 EMU
FONTS = ["Source Sans Pro", "Source Sans 3", "Arial", "DejaVu Sans"]   # first installed one is used

# Blue/orange from the UZH palette: on brand and still distinguishable for colour-blind readers
COLORS = {"ppo": UZH_ORANGE, "spo": UZH_BLUE}
LABELS = {"ppo": "PPO", "spo": "SPO"}


def apply_uzh_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONTS,
        "font.size": 12,                      # 1197 = 11.97 pt
        "axes.labelsize": 13.3,               # 1330 = 13.3 pt
        "axes.titlesize": 13.3,
        "axes.titleweight": "bold",
        "axes.titlecolor": "black",
        "axes.labelcolor": TEXT_GREY,
        "xtick.color": TEXT_GREY,
        "ytick.color": TEXT_GREY,
        "xtick.major.size": 0,                # majorTickMark none
        "ytick.major.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
        "axes.grid": False,                   # majorGridlines noFill
        "axes.edgecolor": AXIS_GREY,
        "axes.linewidth": 0.75,               # 9525 EMU
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "lines.linewidth": LINE_WIDTH,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,                   # embed TrueType so the PDF stays editable
    })


# Two-sided 95% t quantiles for df = 1..10 (fallback without scipy); larger df -> 1.96
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


# ----------------------------------------------------------------------------- discovery

def find_runs():
    """Return {(env, algo, eps, seed): folder} for complete runs, preferring python_-prefixed folders."""
    runs, skipped = {}, []
    for env in sorted(os.listdir(HERE)):
        env_dir = os.path.join(HERE, env)
        if not os.path.isdir(env_dir) or "-v" not in env:
            continue
        if env in EXCLUDE_ENVS:
            skipped.append((env, "excluded (EXCLUDE_ENVS)"))
            continue
        for name in sorted(os.listdir(env_dir)):
            m = RUN_RE.match(name)
            folder = os.path.join(env_dir, name)
            if not m or not os.path.isdir(folder):
                continue
            prefixed, algo, eps, _, _, seed = m.groups()
            key = (env, algo, float(eps), int(seed))

            avg_csv = os.path.join(folder, AVG_RETURN)
            if not os.path.exists(avg_csv):
                skipped.append((f"{env}/{name}", "not exported (no CSVs)"))
                continue
            n_updates = sum(1 for _ in open(avg_csv)) - 1
            if n_updates < MIN_COMPLETE * NUM_UPDATES:
                skipped.append((f"{env}/{name}", f"incomplete ({n_updates} of {NUM_UPDATES} updates)"))
                continue
            if key in runs and not prefixed:
                skipped.append((f"{env}/{name}", "duplicate of a python_ run"))
                continue
            if key in runs:
                skipped.append((os.path.relpath(runs[key], HERE), "duplicate of a python_ run"))
            runs[key] = folder
    return runs, skipped


# ----------------------------------------------------------------------------- per-run data

def final_return(folder):
    df = pd.read_csv(os.path.join(folder, EPISODIC_RETURN)).sort_values("training_step")
    lo, hi = df["training_step"].min(), df["training_step"].max()
    return float(df.loc[df["training_step"] >= lo + 0.9 * (hi - lo), "value"].mean())


def return_curve(folder):
    """Average return per update, indexed by update number 1..NUM_UPDATES."""
    df = pd.read_csv(os.path.join(folder, AVG_RETURN))
    return df.groupby("training_step")["value"].mean()


def ratio_curve(folder, agg="mean"):
    """|r - 1| per update, indexed by env step. The trainer logs one value per minibatch (the minibatch mean of
    |r - 1|, 40 per update); agg="mean" averages them, agg="max" takes the largest (the paper's Table 1 quantity)."""
    df = pd.read_csv(os.path.join(folder, RATIO_DEV))
    return df.groupby("training_step")["value"].agg(agg)


def max_ratio_deviation(folder):
    """Largest logged minibatch mean |r - 1| over the whole run: the 'ratio deviation' of Xie et al. 2025, Table 1
    (max over training of the average |r - 1| in a batch; the trainer logs one value per minibatch)."""
    return float(pd.read_csv(os.path.join(folder, RATIO_DEV))["value"].max())


# ----------------------------------------------------------------------------- statistics

def t975(df):
    if stats is not None:
        return float(stats.t.ppf(0.975, df))
    return T975.get(df, 1.96)


def ci95_half_width(values):
    n = len(values)
    if n < 2:
        return float("nan")
    return t975(n - 1) * np.std(values, ddof=1) / math.sqrt(n)


def welch_p(a, b):
    """Two-sided Welch t-test p-value (unequal variances); NaN without scipy."""
    if stats is None or len(a) < 2 or len(b) < 2:
        return float("nan")
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def permutation_p(a, b, max_exact=20000, n_random=20000):
    """Two-sided p-value for a difference in means; exact over all splits when feasible."""
    pooled = np.array(list(a) + list(b))
    n_a, observed = len(a), abs(np.mean(a) - np.mean(b))
    total = math.comb(len(pooled), n_a)
    if total <= max_exact:
        splits = itertools.combinations(range(len(pooled)), n_a)
    else:
        rng = random.Random(0)
        splits = (rng.sample(range(len(pooled)), n_a) for _ in range(n_random))
        total = n_random
    hits = 0
    for idx in splits:
        mask = np.zeros(len(pooled), dtype=bool)
        mask[list(idx)] = True
        if abs(pooled[mask].mean() - pooled[~mask].mean()) >= observed - 1e-12:
            hits += 1
    return hits / total


def band(curves, kind):
    """Mean and band over seeds for curves aligned on a common index."""
    table = pd.concat(curves, axis=1)
    mean = table.mean(axis=1)
    if kind == "std":
        half = table.std(axis=1, ddof=1)
    else:
        n = table.count(axis=1)
        half = table.std(axis=1, ddof=1) / np.sqrt(n) * n.map(lambda k: t975(k - 1) if k > 1 else np.nan)
    return mean, mean - half, mean + half


# ----------------------------------------------------------------------------- figures

def style_axis(ax, title):
    ax.set_title(title, loc="left", pad=10)


def env_name(env):
    """Humanoid-v4 -> Humanoid, PointMaze_UMaze-v3 -> PointMaze UMaze (version goes into the caption)."""
    return env.rsplit("-v", 1)[0].replace("_", " ")


def legend_below(fig, axes):
    """One bold legend centred under all panels, as in the UZH template (legendPos b, bold, black)."""
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.02),
               prop={"weight": "bold", "size": 12}, labelcolor="black", handlelength=1.6, columnspacing=1.8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))


CAPTIONS = {}
SUFFIX = ""               # appended to figure names; set per environment in main()


def save(fig, name, caption):
    name += SUFFIX
    for ext in ("png", "pdf"):
        try:
            fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
        except PermissionError:   # e.g. the PDF is open in a viewer on Windows
            print(f"  WARNING: figures/{name}.{ext} is locked (open in another program?), not updated")
    plt.close(fig)
    CAPTIONS[name] = caption
    print(f"  wrote figures/{name}")


def panel_grid(n):
    cols = min(n, 4)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(max(4.4 * cols, 6.5), 3.6 * rows + (0.6 if n == 1 else 0)),
                             squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, list(axes.flat[:n])


def envs_with_both(groups, eps):
    return sorted({env for (env, e, algo) in groups if e == eps
                   and (env, e, "ppo") in groups and (env, e, "spo") in groups})


def plot_learning_curves(groups, eps, smooth, band_kind):
    envs = envs_with_both(groups, eps)
    if not envs:
        return
    fig, axes = panel_grid(len(envs))
    seeds = set()
    for i, (ax, env) in enumerate(zip(axes, envs)):
        for algo in ("ppo", "spo"):
            folders = groups[(env, eps, algo)]
            seeds.add(len(folders))
            curves = [return_curve(f).rolling(smooth, min_periods=1).mean() for f in folders]
            mean, lo, hi = band(curves, band_kind)
            x = mean.index * BATCH_SIZE / 1e6
            ax.fill_between(x, lo, hi, color=COLORS[algo], alpha=0.15, linewidth=0)
            ax.plot(x, mean, color=COLORS[algo], label=LABELS[algo])
        style_axis(ax, env_name(env))
        ax.set_xlabel("Environment steps (millions)")
        if i % 4 == 0:
            ax.set_ylabel("Average return")
    legend_below(fig, axes)
    band_text = "95% confidence interval of the mean" if band_kind == "ci" else "±1 standard deviation"
    save(fig, f"learning_curves_eps{eps:g}",
         f"Average return over training at ε = {eps:g} ({', '.join(envs)}). Lines: mean over "
         f"{'/'.join(map(str, sorted(seeds)))} seeds, smoothed over {smooth} updates; shaded: {band_text}.")


def plot_eps_sweep(results):
    envs = [env for env, df in results.groupby("env") if df["eps"].nunique() >= 2]
    if not envs:
        return
    fig, axes = panel_grid(len(envs))
    for i, (ax, env) in enumerate(zip(axes, envs)):
        df = results[results["env"] == env]
        for algo in ("ppo", "spo"):
            d = df[df["algo"] == algo].sort_values("eps")
            if d.empty:
                continue
            ax.errorbar(d["eps"], d["final_mean"], yerr=d["ci95_half"], color=COLORS[algo], marker="o",
                        markersize=5, capsize=3, elinewidth=0.75, capthick=0.75, label=LABELS[algo])
        style_axis(ax, env_name(env))
        ax.set_xticks(sorted(df["eps"].unique()))
        ax.set_xlabel("ε")
        if i % 4 == 0:
            ax.set_ylabel("Final return")
    legend_below(fig, axes)
    save(fig, "eps_sweep",
         f"Final return against the trust-region bound ε ({', '.join(envs)}). Final return = mean episodic "
         f"return over the last 10% of training; points: mean over seeds; error bars: 95% confidence interval.")


def plot_ratio_deviation(groups, eps, smooth):
    envs = envs_with_both(groups, eps)
    if not envs:
        return
    fig, axes = panel_grid(len(envs))
    for i, (ax, env) in enumerate(zip(axes, envs)):
        for algo in ("ppo", "spo"):
            curves = [ratio_curve(f).rolling(smooth, min_periods=1).mean() for f in groups[(env, eps, algo)]]
            mean, lo, hi = band(curves, "std")
            x = mean.index / 1e6
            ax.fill_between(x, lo, hi, color=COLORS[algo], alpha=0.15, linewidth=0)
            ax.plot(x, mean, color=COLORS[algo], label=LABELS[algo])
        ax.axhline(eps, color=UZH_GREY_DARK, linestyle=(0, (4, 3)), linewidth=1, label=f"ε = {eps:g}")
        style_axis(ax, env_name(env))
        ax.set_xlabel("Environment steps (millions)")
        if i % 4 == 0:
            ax.set_ylabel("Mean |r − 1|")
    legend_below(fig, axes)
    save(fig, f"ratio_deviation_eps{eps:g}",
         f"Deviation of the probability ratio from 1 at ε = {eps:g} ({', '.join(envs)}): mean |r − 1| over "
         f"the minibatches of each update, mean over seeds, smoothed over {smooth} updates; shaded: "
         f"±1 standard deviation; dashed: ε.")


def plot_max_ratio_deviation(groups, eps, smooth):
    """Largest minibatch mean |r - 1| per update over training (log scale: PPO reaches values > 100)."""
    envs = envs_with_both(groups, eps)
    if not envs:
        return
    fig, axes = panel_grid(len(envs))
    for i, (ax, env) in enumerate(zip(axes, envs)):
        for algo in ("ppo", "spo"):
            # rolling MAX, so a single large update stays visible instead of being averaged away
            curves = pd.concat([ratio_curve(f, "max").rolling(smooth, min_periods=1).max()
                                for f in groups[(env, eps, algo)]], axis=1).dropna()
            x = curves.index / 1e6
            ax.fill_between(x, curves.min(axis=1), curves.max(axis=1), color=COLORS[algo], alpha=0.15, linewidth=0)
            ax.plot(x, curves.mean(axis=1), color=COLORS[algo], label=LABELS[algo])
        ax.axhline(eps, color=UZH_GREY_DARK, linestyle=(0, (4, 3)), linewidth=1, label=f"ε = {eps:g}")
        ax.set_yscale("log")
        lo, hi = ax.get_ylim()   # wide ranges (PPO on Humanoid: 5 decades) only get labels at powers of 10
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1,) if math.log10(hi / lo) > 2.5 else (1, 2, 5)))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        style_axis(ax, env_name(env))
        ax.set_xlabel("Environment steps (millions)")
        if i % 4 == 0:
            ax.set_ylabel("Max |r − 1| (log scale)")
    legend_below(fig, axes)
    save(fig, f"max_ratio_deviation_eps{eps:g}",
         f"Largest deviation of the probability ratio from 1 at ε = {eps:g} ({', '.join(envs)}): per update, the "
         f"largest of the 40 minibatch means of |r − 1|; per seed, the maximum over a window of {smooth} updates; "
         f"line: mean over seeds, shaded: range over seeds (min to max); dashed: ε; log scale.")


# ----------------------------------------------------------------------------- main

OVERVIEW_COLS = [("final_mean", "Final return"), ("final_std", "Std"), ("mean_ratio_dev", "Mean |r − 1|"),
                 ("max_ratio_dev", "Max |r − 1|"), ("max_ratio_dev_worst_seed", "Max |r − 1|\nworst seed")]


def fmt_number(v):
    """Compact numbers for the overview table: 4,891 / 25.0 / 1.45 / 0.026."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    a = abs(v)
    return f"{v:,.0f}" if a >= 100 else f"{v:.1f}" if a >= 10 else f"{v:.2f}" if a >= 1 else f"{v:.3f}"


def results_overview(results):
    """results_table reshaped: one row per env x eps, a PPO block and an SPO block of columns side by side.
    Writes results_overview.csv (two header rows), .tex (booktabs, for the report) and .png/.pdf (for the poster)."""
    wide = results.pivot_table(index=["env", "eps"], columns="algo", values=[c for c, _ in OVERVIEW_COLS])
    wide = wide.reorder_levels([1, 0], axis=1)
    wide = wide[[(a, c) for a in ("PPO", "SPO") for c, _ in OVERVIEW_COLS]].sort_index()
    wide.to_csv(os.path.join(OUT, "results_overview.csv"))

    # LaTeX (booktabs + multicolumn headers)
    names = [n.replace("\n", " ").replace("|r − 1|", "$|r-1|$") for _, n in OVERVIEW_COLS]
    k = len(OVERVIEW_COLS)
    tex = ["\\begin{tabular}{ll" + "r" * 2 * k + "}", "\\toprule",
           " & & \\multicolumn{%d}{c}{PPO} & \\multicolumn{%d}{c}{SPO} \\\\" % (k, k),
           "\\cmidrule(lr){3-%d}\\cmidrule(lr){%d-%d}" % (2 + k, 3 + k, 2 + 2 * k),
           "Environment & $\\varepsilon$ & " + " & ".join(names * 2) + " \\\\", "\\midrule"]
    last_env = None
    for (env, eps), row in wide.iterrows():
        if last_env is not None and env != last_env:
            tex.append("\\midrule")
        cells = [fmt_number(row[(a, c)]).replace(",", "{,}") for a in ("PPO", "SPO") for c, _ in OVERVIEW_COLS]
        tex.append(f"{env_name(env) if env != last_env else ''} & {eps:g} & " + " & ".join(cells) + " \\\\")
        last_env = env
    tex += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(OUT, "results_overview.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")

    # Figure: drawn as text on an empty axis, UZH style (no grid, light rules, coloured algorithm headers)
    n_rows = len(wide)
    col_w = [2.3, 0.55] + [1.05] * (2 * k)
    x = np.cumsum([0] + col_w)                     # left edge of every column, in inches
    width, row_h, head_h = x[-1], 0.34, 0.95
    height = head_h + row_h * n_rows + 0.15
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, width); ax.set_ylim(height, 0); ax.axis("off")

    def right(i):                                  # numbers are right-aligned at the column's right edge
        return x[i + 1] - 0.08

    for j, algo in enumerate(("PPO", "SPO")):
        lo, hi = x[2 + j * k] + 0.1, x[2 + (j + 1) * k] - 0.05
        ax.text((lo + hi) / 2, 0.2, algo, ha="center", va="center", fontsize=12, fontweight="bold",
                color=COLORS[algo.lower()])
        ax.plot([lo, hi], [0.36, 0.36], color=COLORS[algo.lower()], lw=1.5, solid_capstyle="butt")
        for i, (_, name) in enumerate(OVERVIEW_COLS):
            ax.text(right(2 + j * k + i), head_h - 0.1, name, ha="right", va="bottom", fontsize=9.5,
                    color=TEXT_GREY, linespacing=1.1)
    ax.text(x[0] + 0.05, head_h - 0.1, "Environment", ha="left", va="bottom", fontsize=9.5, color=TEXT_GREY)
    ax.text(right(1), head_h - 0.1, "ε", ha="right", va="bottom", fontsize=9.5, color=TEXT_GREY)
    ax.plot([0, width], [head_h, head_h], color=UZH_GREY_DARK, lw=0.75)

    last_env = None
    for r, ((env, eps), row) in enumerate(wide.iterrows()):
        y = head_h + row_h * (r + 0.5)
        if last_env is not None and env != last_env:
            ax.plot([0, width], [y - row_h / 2] * 2, color=AXIS_GREY, lw=0.75)
        if env != last_env:
            ax.text(x[0] + 0.05, y, env_name(env), ha="left", va="center", fontsize=10.5, fontweight="bold")
        ax.text(right(1), y, f"{eps:g}", ha="right", va="center", fontsize=10.5)
        for j, algo in enumerate(("PPO", "SPO")):
            for i, (c, _) in enumerate(OVERVIEW_COLS):
                ax.text(right(2 + j * k + i), y, fmt_number(row[(algo, c)]), ha="right", va="center", fontsize=10.5)
        last_env = env
    ax.plot([0, width], [height - 0.15] * 2, color=UZH_GREY_DARK, lw=0.75)
    save(fig, "results_overview",
         "Final return (mean over the last 10% of training, mean and sample std over 5 seeds) and ratio deviation "
         "per environment and ε. Mean |r − 1|: average over training; Max |r − 1|: largest minibatch mean during "
         "training (Xie et al. 2025, Table 1), averaged over seeds; worst seed: the largest of the 5 seeds.")


def to_markdown(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = [f"{v:.4g}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def results_page(results, comparison):
    """figures/results_table.md: the page behind the poster's QR code (tables + figures, rendered by GitHub).
    Images are linked relative to figures/; the poster/ ones are written by poster_figures.py."""
    def fig(title, path, text):
        return f"### {title}\n\n![{title}]({path})\n\n{text}\n"
    return "\n".join([
        "# SPO vs. PPO on MuJoCo: full results",
        "",
        "Reproduction and extension of Xie et al. (ICML 2025), *Simple Policy Optimization*, with the authors' "
        "code. 5 seeds per configuration, 10M environment steps per run. Final return: mean over the last 10% "
        "of training.",
        "",
        "## Learning curves per ε",
        "",
        fig("PPO and SPO separately", "poster/eps_curves_split.png",
            "Average return over training for ε = 0.05, 0.1, 0.2 (darker = larger ε), mean ± 95% CI over 5 seeds. "
            "Each task shares its y-axis across both rows. The pendulum bands are wide because its runs are "
            "bimodal: some seeds solve the task, others do not."),
        fig("PPO and SPO in one tile", "poster/eps_curves.png", "The same mean curves without bands."),
        "## All tasks at ε = 0.2",
        "",
        fig("Return and ratio deviation", "poster/all_tasks_eps0.2.png",
            "Top: average return (mean ± 95% CI). Bottom: largest |r − 1| per update (rolling max over 25 "
            "updates, log scale; band: min–max over seeds); dashed: ε."),
        fig("Effect of ε", "poster/eps_effect.png",
            "Final return (mean ± 95% CI) and max |r − 1| against ε; dashed: |r − 1| = ε."),
        "## SPO vs. PPO per task and ε",
        "",
        "`perm_p_two_sided`: exact two-sided permutation test on the 5 vs. 5 final returns (all 252 splits; "
        "smallest possible p = 2/252 ≈ 0.008). `welch_p_two_sided`: Welch t-test as a cross-check. "
        "No correction for multiple comparisons.",
        "",
        to_markdown(comparison),
        "## All results",
        "",
        "`final_std`: sample std over seeds; `ci95_half`: half-width of the 95% t-interval. "
        "`mean_ratio_dev`: mean |r − 1| over training; `max_ratio_dev`: largest minibatch mean |r − 1| during "
        "training (Xie et al. 2025, Table 1), averaged over seeds; `max_ratio_dev_worst_seed`: the largest of "
        "the 5 seeds. Humanoid ε = 0.3 appears only in the tables.",
        "",
        to_markdown(results),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--band", choices=["ci", "std"], default="ci", help="band of the learning curves")
    parser.add_argument("--smooth", type=int, default=25, help="rolling window in updates (1 = no smoothing)")
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)
    apply_uzh_style()

    runs, skipped = find_runs()
    for path, reason in skipped:
        print(f"  skipped {path}: {reason}")

    groups = defaultdict(list)
    for (env, algo, eps, seed), folder in sorted(runs.items()):
        groups[(env, eps, algo)].append(folder)

    coverage = pd.DataFrame([
        {"env": env, "eps": eps, "algo": algo, "n_seeds": len(folders),
         "seeds": " ".join(sorted(re.search(r"seed_(\d+)$", f).group(1) for f in folders))}
        for (env, eps, algo), folders in sorted(groups.items())
    ])
    coverage.to_csv(os.path.join(OUT, "coverage.csv"), index=False)
    print(f"{len(runs)} complete runs in {len(groups)} env x eps x algo groups")

    # Final return + mean ratio deviation per group
    rows, finals = [], {}
    for (env, eps, algo), folders in sorted(groups.items()):
        values = [final_return(f) for f in folders]
        finals[(env, eps, algo)] = values
        ratio = float(np.mean([ratio_curve(f).mean() for f in folders]))
        maxima = [max_ratio_deviation(f) for f in folders]
        half = ci95_half_width(values)
        rows.append({"env": env, "eps": eps, "algo": LABELS[algo], "n_seeds": len(values),
                     "final_mean": float(np.mean(values)),
                     "final_std": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"),
                     "ci95_half": half, "mean_ratio_dev": ratio,
                     "max_ratio_dev": float(np.mean(maxima)), "max_ratio_dev_worst_seed": float(np.max(maxima))})
    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(OUT, "results_table.csv"), index=False)

    # SPO vs. PPO per env x eps
    comp = []
    for (env, eps) in sorted({(e, x) for (e, x, _) in groups}):
        ppo, spo = finals.get((env, eps, "ppo")), finals.get((env, eps, "spo"))
        if not ppo or not spo:
            continue
        comp.append({"env": env, "eps": eps, "n_ppo": len(ppo), "n_spo": len(spo),
                     "ppo_mean": float(np.mean(ppo)), "spo_mean": float(np.mean(spo)),
                     "spo_minus_ppo": float(np.mean(spo) - np.mean(ppo)),
                     "spo_over_ppo": float(np.mean(spo) / np.mean(ppo)) if np.mean(ppo) else float("nan"),
                     "perm_p_two_sided": permutation_p(spo, ppo),
                     "welch_p_two_sided": welch_p(spo, ppo)})
    comparison = pd.DataFrame(comp)
    comparison.to_csv(os.path.join(OUT, "comparison_table.csv"), index=False)
    with open(os.path.join(OUT, "comparison_table.md"), "w", encoding="utf-8") as f:
        f.write(to_markdown(comparison))
    with open(os.path.join(OUT, "results_table.md"), "w", encoding="utf-8") as f:
        f.write(results_page(results, comparison))

    print(results.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print()
    print(comparison.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # Figures (without the EXCLUDE_FROM_FIGURES groups)
    fig_groups = {k: v for k, v in groups.items() if (k[0], k[1]) not in EXCLUDE_FROM_FIGURES}
    fig_results = results[[(e, x) not in EXCLUDE_FROM_FIGURES for e, x in zip(results["env"], results["eps"])]]
    for eps in sorted(fig_results["eps"].unique()):
        plot_learning_curves(fig_groups, eps, args.smooth, args.band)
        plot_ratio_deviation(fig_groups, eps, args.smooth)
        plot_max_ratio_deviation(fig_groups, eps, args.smooth)
    plot_eps_sweep(fig_results.assign(algo=fig_results["algo"].str.lower()))
    results_overview(fig_results)

    # One separate figure per environment
    global SUFFIX
    for env in sorted({key[0] for key in fig_groups}):
        env_groups = {key: folders for key, folders in fig_groups.items() if key[0] == env}
        SUFFIX = "_" + env
        for eps in sorted({key[1] for key in env_groups}):
            plot_learning_curves(env_groups, eps, args.smooth, args.band)
            plot_ratio_deviation(env_groups, eps, args.smooth)
            plot_max_ratio_deviation(env_groups, eps, args.smooth)
    SUFFIX = ""

    with open(os.path.join(OUT, "captions.md"), "w", encoding="utf-8") as f:
        for name, caption in CAPTIONS.items():
            f.write(f"**{name}**: {caption}\n\n")
    print("  wrote figures/captions.md")


if __name__ == "__main__":
    main()
