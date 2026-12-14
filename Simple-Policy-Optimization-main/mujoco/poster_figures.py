"""Poster figures for the A0 UZH template (3-column grid: column 24.8 cm, two columns 51.6 cm).

Figures are drawn at their printed size with poster-sized fonts, so they can be placed at 100% in PowerPoint:
  figures/poster/objectives.png        one column : PPO vs. SPO objective over the ratio r
  figures/poster/objectives_negative_A.png  one column : the same for a negative advantage (mirrored)
  figures/poster/hero_humanoid.png     two columns: Humanoid, eps 0.2: return and max |r - 1| over training
  figures/poster/eps_effect.png        two columns: final return and max |r - 1| against eps, per task
  figures/poster/all_tasks_eps0.2.png  two columns: all four tasks, eps 0.2: return and max |r - 1| over training
  figures/poster/eps_curves.png        two columns: learning curves per eps, PPO and SPO in one tile per task
  figures/poster/eps_curves_split.png  two columns: the same with PPO and SPO in separate rows (mean +- 95% CI)

Run after plot_results.py (reads figures/results_table.csv and the exported run CSVs):
    python poster_figures.py
"""
import math
import os

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

import plot_results as pr

CM = 1 / 2.54
OUT = os.path.join(pr.OUT, "poster")
EPS_HERO = 0.2
SMOOTH = 25


def poster_style():
    pr.apply_uzh_style()
    plt.rcParams.update({
        "font.size": 22, "axes.labelsize": 22, "axes.titlesize": 26,
        "xtick.labelsize": 20, "ytick.labelsize": 20, "lines.linewidth": 3.5,
        "axes.linewidth": 1.2, "xtick.major.pad": 8, "ytick.major.pad": 8,
    })


def legend(fig, handles, labels, y=-0.01):
    fig.legend(handles, labels, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, y),
               prop={"weight": "bold", "size": 22}, labelcolor="black", handlelength=1.6, columnspacing=2.0)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200)
    plt.close(fig)
    print(f"  wrote figures/poster/{name}")


def log_axis(ax):
    lo, hi = ax.get_ylim()
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1,) if math.log10(hi / lo) > 2.5 else (1, 2, 5)))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(mticker.NullLocator())


def objectives(eps=0.2, sign=1):
    """Per-sample objective for A = +1 (sign=1) or A = -1 (sign=-1).
    A > 0: PPO is flat beyond 1 + eps, SPO peaks at 1 + eps.  A < 0: mirrored around r = 1 (flat below 1 - eps,
    SPO peaks at 1 - eps). The A < 0 picture equals the A > 0 one under r -> 2 - r, objective -> objective - 2."""
    A = float(sign)
    r = np.linspace(0.6, 1.6, 600) if sign > 0 else np.linspace(0.4, 1.4, 600)
    ppo = np.minimum(r * A, np.clip(r, 1 - eps, 1 + eps) * A)
    spo = r * A - abs(A) * (r - 1) ** 2 / (2 * eps)
    m = (lambda x: x) if sign > 0 else (lambda x: 2 - x)        # mirror x positions
    dy = 0 if sign > 0 else -2                                    # shift y positions
    edge = 1 + eps * sign                                         # SPO optimum, PPO's clipped side
    fig, ax = plt.subplots(figsize=(24.8 * CM, 13 * CM))
    ax.axvspan(1 - eps, 1 + eps, color=pr.AXIS_GREY, alpha=0.45, linewidth=0)
    ax.text(1, 0.62 + dy, "trust region", ha="center", va="bottom", color=pr.TEXT_GREY, fontsize=20)
    ax.plot(r, ppo, color=pr.COLORS["ppo"], label="PPO (clip)")
    ax.plot(r, spo, color=pr.COLORS["spo"], label="SPO (penalty)")
    ax.plot([edge], [edge * A - eps / 2], "o", color=pr.COLORS["spo"], markersize=10)
    ax.text(m(1.40), 1.23 + dy, "flat: zero gradient,\nnothing pulls r back", ha="center", va="bottom",
            fontsize=19, color=pr.COLORS["ppo"])
    ax.annotate(f"optimum on the\nboundary 1 {'+' if sign > 0 else '−'} ε", xy=(edge, edge * A - eps / 2),
                xytext=(m(0.62), 1.22 + dy), fontsize=19, ha="left" if sign > 0 else "right",
                color=pr.COLORS["spo"], arrowprops=dict(arrowstyle="-", color=pr.COLORS["spo"], lw=1.2))
    ax.set_xticks([1 - eps, 1, 1 + eps])
    ax.set_xticklabels(["1 − ε", "1", "1 + ε"])
    ax.set_yticks([])
    ax.set_ylim(0.6 + dy, 1.42 + dy)
    ax.set_xlabel("Probability ratio r")
    ax.set_ylabel(f"Objective (A {'>' if sign > 0 else '<'} 0)")
    h, l = ax.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    legend(fig, h, l)
    save(fig, "objectives" if sign > 0 else "objectives_negative_A")


def hero_humanoid(groups):
    env = "Humanoid-v4"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(51.6 * CM, 21 * CM))
    for algo in ("ppo", "spo"):
        folders = groups[(env, EPS_HERO, algo)]
        curves = [pr.return_curve(f).rolling(SMOOTH, min_periods=1).mean() for f in folders]
        mean, lo, hi = pr.band(curves, "ci")
        x = mean.index * pr.BATCH_SIZE / 1e6
        a1.fill_between(x, lo, hi, color=pr.COLORS[algo], alpha=0.15, linewidth=0)
        a1.plot(x, mean, color=pr.COLORS[algo], label=pr.LABELS[algo])

        maxes = pd.concat([pr.ratio_curve(f, "max").rolling(SMOOTH, min_periods=1).max() for f in folders],
                          axis=1).dropna()
        x = maxes.index / 1e6
        a2.fill_between(x, maxes.min(axis=1), maxes.max(axis=1), color=pr.COLORS[algo], alpha=0.15, linewidth=0)
        a2.plot(x, maxes.mean(axis=1), color=pr.COLORS[algo])
    a2.axhline(EPS_HERO, color=pr.UZH_GREY_DARK, linestyle=(0, (4, 3)), linewidth=1.6, label=f"ε = {EPS_HERO:g}")
    a2.set_yscale("log")
    log_axis(a2)
    a1.set_title("Return", loc="left", pad=12)
    a2.set_title("Max |r − 1| per update (log scale)", loc="left", pad=12)
    a1.set_ylabel("Average return")
    for ax in (a1, a2):
        ax.set_xlabel("Environment steps (millions)")
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=4)
    legend(fig, h1 + h2, l1 + l2)
    save(fig, "hero_humanoid")


ALL_TASKS = [("Humanoid-v4", "Humanoid", "paper task"), ("HalfCheetah-v4", "HalfCheetah", "paper task"),
             ("InvertedDoublePendulum-v4", "Inv. Double Pendulum", "new task"),
             ("PointMaze_UMazeDense-v3", "UMazeDense", "new task (PointMaze)")]


def all_tasks(groups, eps=EPS_HERO):
    """Top row: average return over training; bottom row: max |r - 1| per update (log), one column per task."""
    fig, axes = plt.subplots(2, 4, figsize=(51.6 * CM, 25 * CM))
    for j, (env, title, tag) in enumerate(ALL_TASKS):
        top, bot = axes[0, j], axes[1, j]
        for algo in ("ppo", "spo"):
            folders = groups[(env, eps, algo)]
            curves = [pr.return_curve(f).rolling(SMOOTH, min_periods=1).mean() for f in folders]
            mean, lo, hi = pr.band(curves, "ci")
            x = mean.index * pr.BATCH_SIZE / 1e6
            top.fill_between(x, lo, hi, color=pr.COLORS[algo], alpha=0.15, linewidth=0)
            top.plot(x, mean, color=pr.COLORS[algo], label=pr.LABELS[algo], linewidth=3)
            maxes = pd.concat([pr.ratio_curve(f, "max").rolling(SMOOTH, min_periods=1).max() for f in folders],
                              axis=1).dropna()
            xm = maxes.index / 1e6
            bot.fill_between(xm, maxes.min(axis=1), maxes.max(axis=1), color=pr.COLORS[algo], alpha=0.15,
                             linewidth=0)
            bot.plot(xm, maxes.mean(axis=1), color=pr.COLORS[algo], linewidth=3)
        bot.axhline(eps, color=pr.UZH_GREY_DARK, linestyle=(0, (4, 3)), linewidth=1.6, label=f"ε = {eps:g}")
        bot.set_yscale("log")
        log_axis(bot)
        top.set_title(title, loc="left", pad=34)
        top.text(0, 1.04, tag, transform=top.transAxes, fontsize=19, color=pr.TEXT_GREY, va="bottom")
        top.set_xticks([0, 5, 10])
        bot.set_xticks([0, 5, 10])
        bot.set_xlabel("Steps (millions)")
    axes[0, 0].set_ylabel("Average return")
    axes[1, 0].set_ylabel("Max |r − 1| (log)")
    h1, l1 = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=2, h_pad=2.5)
    legend(fig, h1 + h2, l1 + l2)
    save(fig, f"all_tasks_eps{eps:g}")


def eps_effect(results):
    """Top row: final return vs eps; bottom row: max |r - 1| vs eps (dashed: r - 1 = eps)."""
    envs = ["Humanoid-v4", "InvertedDoublePendulum-v4", "PointMaze_UMazeDense-v3"]
    fig, axes = plt.subplots(2, 3, figsize=(51.6 * CM, 23 * CM), sharex=True)
    for j, env in enumerate(envs):
        df = results[(results["env"] == env)
                     & ~results["eps"].apply(lambda x: (env, x) in pr.EXCLUDE_FROM_FIGURES)]
        pos = {v: i for i, v in enumerate(sorted(df["eps"].unique()))}   # evenly spaced eps values
        top, bot = axes[0, j], axes[1, j]
        for algo in ("ppo", "spo"):
            d = df[df["algo"].str.lower() == algo].sort_values("eps")
            top.errorbar(d["eps"].map(pos), d["final_mean"], yerr=d["ci95_half"], color=pr.COLORS[algo], marker="o",
                         markersize=9, capsize=5, elinewidth=1.2, capthick=1.2, label=pr.LABELS[algo])
            bot.plot(d["eps"].map(pos), d["max_ratio_dev"], color=pr.COLORS[algo], marker="o", markersize=9)
        e = np.array(sorted(df["eps"].unique()))
        bot.plot(range(len(e)), e, color=pr.UZH_GREY_DARK, linestyle=(0, (4, 3)), linewidth=1.6, label="|r − 1| = ε")
        bot.set_yscale("log")
        log_axis(bot)
        top.set_title(pr.env_name(env).replace("InvertedDoublePendulum", "Inv. Double Pendulum"), loc="left", pad=12)
        bot.set_xticks(range(len(e)))
        bot.set_xlim(-0.3, len(e) - 0.7)
        bot.set_xticklabels([f"{v:g}" for v in e])
        bot.set_xlabel("ε")
    axes[0, 0].set_ylabel("Final return")
    axes[1, 0].set_ylabel("Max |r − 1|")
    h1, l1 = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=3, h_pad=2)
    legend(fig, h1 + h2, l1 + l2)
    save(fig, "eps_effect")


EPS_TASKS = [("Humanoid-v4", "Humanoid"), ("InvertedDoublePendulum-v4", "Inv. Double Pendulum"),
             ("PointMaze_UMazeDense-v3", "UMazeDense")]
EPS_VALUES = (0.05, 0.1, 0.2)


def shade(color, i, n=len(EPS_VALUES)):
    """i-th of n shades of color, light (small eps) to full (largest eps)."""
    from matplotlib.colors import to_rgb
    t = 0.6 * (n - 1 - i) / (n - 1)                     # share of white: 0.6, 0.3, 0
    return tuple(c + (1 - c) * t for c in to_rgb(color))


def mean_curve(folders):
    curves = [pr.return_curve(f).rolling(SMOOTH, min_periods=1).mean() for f in folders]
    mean, lo, hi = pr.band(curves, "ci")
    return mean.index * pr.BATCH_SIZE / 1e6, mean, lo, hi


def eps_curves(groups):
    """Learning curves per eps. eps_curves: one tile per task, all six PPO/SPO x eps curves (shade = eps).
    eps_curves_split: rows PPO / SPO with a shared y-axis per task, mean +- 95% CI per eps."""
    # 1 x 3: both algorithms in one tile, no bands (six lines)
    fig, axes = plt.subplots(1, 3, figsize=(51.6 * CM, 15 * CM))
    for ax, (env, title) in zip(axes, EPS_TASKS):
        for algo in ("ppo", "spo"):
            for i, eps in enumerate(EPS_VALUES):
                x, mean, _, _ = mean_curve(groups[(env, eps, algo)])
                ax.plot(x, mean, color=shade(pr.COLORS[algo], i), linewidth=3,
                        label=f"{pr.LABELS[algo]}, ε = {eps:g}")
        ax.set_title(title, loc="left", pad=12)
        ax.set_xticks([0, 5, 10])
        ax.set_xlabel("Steps (millions)")
    axes[0].set_ylabel("Average return")
    h, l = axes[0].get_legend_handles_labels()
    order = [0, 3, 1, 4, 2, 5]          # legend fills column-wise: row 1 = PPO, row 2 = SPO
    h, l = [h[i] for i in order], [l[i] for i in order]
    fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=3)
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), prop={"weight": "bold", "size": 20},
               labelcolor="black", handlelength=1.6, columnspacing=2.0)
    save(fig, "eps_curves")

    # 2 x 3: PPO row, SPO row, same y-range within a task
    fig, axes = plt.subplots(2, 3, figsize=(51.6 * CM, 25 * CM), sharex=True, sharey="col")
    for j, (env, title) in enumerate(EPS_TASKS):
        for row, algo in enumerate(("ppo", "spo")):
            ax = axes[row, j]
            for i, eps in enumerate(EPS_VALUES):
                x, mean, lo, hi = mean_curve(groups[(env, eps, algo)])
                c = shade(pr.COLORS[algo], i)
                ax.fill_between(x, lo, hi, color=c, alpha=0.15, linewidth=0)
                ax.plot(x, mean, color=c, linewidth=3, label=f"ε = {eps:g}")
            ax.text(0.02, 0.96, pr.LABELS[algo], transform=ax.transAxes, va="top", fontsize=22, weight="bold",
                    color=pr.COLORS[algo])
            ax.set_xticks([0, 5, 10])
        axes[0, j].set_title(title, loc="left", pad=12)
        axes[1, j].set_xlabel("Steps (millions)")
    for row in range(2):
        axes[row, 0].set_ylabel("Average return")
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=3, h_pad=1.5)
    # legend: eps shades in neutral grey, the row label carries the algorithm
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=shade("#333333", i), linewidth=5) for i in range(len(EPS_VALUES))]
    legend(fig, h, [f"ε = {e:g}" for e in EPS_VALUES])
    save(fig, "eps_curves_split")


def main():
    poster_style()
    runs, _ = pr.find_runs()
    groups = {}
    for (env, algo, eps, seed), folder in sorted(runs.items()):
        groups.setdefault((env, eps, algo), []).append(folder)
    results = pd.read_csv(os.path.join(pr.OUT, "results_table.csv"))
    objectives()
    objectives(sign=-1)
    hero_humanoid(groups)
    all_tasks(groups)
    eps_effect(results)
    eps_curves(groups)


if __name__ == "__main__":
    main()
