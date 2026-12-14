# SPO vs. PPO on MuJoCo

UZH Reinforcement Learning project (HS 2026). We reproduce and extend Xie et al. (ICML 2025),
*Simple Policy Optimization* (SPO), with the authors' CleanRL-based MuJoCo code: SPO and PPO differ only in
the policy loss, everything else (networks, data pipeline, hyperparameters) is identical.

**Full results (tables + figures): [`Simple-Policy-Optimization-main/mujoco/figures/results_table.md`](Simple-Policy-Optimization-main/mujoco/figures/results_table.md)**

## Repository layout

```
README.md                                  this file
Simple-Policy-Optimization-main/
  README.md, *.png                         the original SPO repository's README and figures
  atari/                                   the original Atari code (not used in this project)
  mujoco/
    main.py, agent.py, trainer.py          training (SPO / PPO / TR-PPO), from the SPO repository
    requirements.txt                       pip requirements of the SPO repository
    run_main.ps1                           runs main.py for ε = 0.05 and ε = 0.3, one after the other
    result_analyzer.py                     exports the TensorBoard logs of a run to CSV
    plot_results.py                        result tables + report figures (figures/)
    poster_figures.py                      poster-sized figures (figures/poster/)
    avg_return_ratio_deviation.py          older analysis: final return and ratio deviation per run
    plot_ratio_deviation.py                older analysis: ratio deviation of one run
    figures/                               generated tables and figures
    run_logs/                              console logs of some runs
    <env>/<run folder>/                    TensorBoard logs, one folder per env × algo × ε × seed
```

## Experiments (what is in the repository)

All runs: 10M environment steps, 5 seeds, 3-layer policy network, minibatch size 512, default hyperparameters
of the SPO repository except ε. Run folders are named `[python_]<algo>_<ε>_layers_3_mini_bs_512_seed_<n>`.

| Environment | Role | ε |
| --- | --- | --- |
| Humanoid-v4 | reproduction (paper task) | 0.05, 0.1, 0.2, 0.3 |
| HalfCheetah-v4 | reproduction (paper task) | 0.2 |
| InvertedDoublePendulum-v4 | generalization (new task) | 0.05, 0.1, 0.2 |
| PointMaze_UMazeDense-v3 | generalization (new task, Gymnasium Robotics) | 0.05, 0.1, 0.2 |
| PointMaze_UMaze-v3 (sparse) | run at ε = 0.2, **not reported** | (0.2) |

Notes:
- Humanoid ε = 0.3 appears in the tables only, not in the figures (it is the only task with that ε).
- `Humanoid-v4/` also holds older runs without the `python_` prefix (ε 0.1 and 0.2) and a `jupyter/`
  sub-folder; when both exist, `plot_results.py` uses the `python_` run.
- `PointMaze_UMazeDense-v3/` contains one extra SPO run at ε = 0.3 (seed 1), not reported.
- Swimmer-v4 from the proposal was dropped; there are no Swimmer runs.
- InvertedDoublePendulum has a newer v5 that fixes a bug with `healthy_reward`; we use v4 as in the plan.

## Training (main.py)

`main.py` takes its hyperparameters from the command line (`get_args()`, defaults for all values), e.g.

```bash
cd Simple-Policy-Optimization-main/mujoco
python main.py --epsilon 0.1
```

The environments and seeds are hardcoded:
- `run(algo)` (line 219) loops over the environment list and seeds 1–5 and calls `main(env_id, seed, algo)`.
  **All environments in the list are commented out**; uncomment the ones you want to train.
- `main(env_id, seed, algo)` (line 59) does the whole training and the TensorBoard logging to
  `<env_id>/python_<algo>_<ε>_layers_<n>_mini_bs_<n>_seed_<n>/`.
- At the bottom, `run('spo')` and then `run('ppo')` are called. Valid algorithms: `ppo`, `tr-ppo`, `spo`.

`run_main.ps1` runs `main.py` with `--epsilon 0.05` and then `--epsilon 0.3` (PowerShell).

### Installation (from the SPO repository)

```bash
conda create -n mujoco_py311 python=3.11 --yes
conda activate mujoco_py311
cd Simple-Policy-Optimization-main/mujoco
pip install -r requirements.txt
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121   # pick your CUDA version on pytorch.org
pip install gymnasium[mujoco]
```

PointMaze additionally needs `gymnasium-robotics`.

## Analysis

### 1. Export the runs (result_analyzer.py)

The repository holds only the TensorBoard logs. Export them to CSV first; the CSVs are written into each
run folder:

```bash
cd Simple-Policy-Optimization-main/mujoco
python result_analyzer.py <run folder> [<run folder> ...]
```

### 2. Tables and figures (plot_results.py)

```bash
python plot_results.py                # learning-curve band = 95% CI of the mean over seeds
python plot_results.py --band std     # band = ±1 standard deviation
```

Which runs it uses:
- every folder `<env>/[python_]<algo>_<eps>_layers_3_mini_bs_512_seed_<n>` directly under an env folder
  (sub-folders such as `Humanoid-v4/jupyter/` are ignored);
- only complete runs (≥ 95% of the 4882 updates logged); non-exported or incomplete runs are listed as skipped;
- if the same env/algo/ε/seed exists with and without the `python_` prefix, the `python_` run is used;
- environments in `EXCLUDE_ENVS` are left out (currently `PointMaze_UMaze-v3`);
- (env, ε) groups in `EXCLUDE_FROM_FIGURES` are left out of the figures but stay in the tables (currently
  Humanoid at ε = 0.3).

Output in `mujoco/figures/`:

| File | Content |
| --- | --- |
| `coverage.csv` | which env × ε × algo has which seeds; check this first |
| `results_table.csv` | final return per env × ε × algo: mean, std (ddof=1), 95% CI half-width; `mean_ratio_dev` (mean \|r − 1\| over training), `max_ratio_dev` (largest minibatch mean \|r − 1\| during training, averaged over seeds, the metric of the paper's Table 1) and `max_ratio_dev_worst_seed` |
| `results_table.md` | the results page (linked from the poster's QR code): poster figures, comparison table and full results table |
| `comparison_table.csv/.md` | SPO vs. PPO per env × ε: difference, ratio, exact two-sided permutation-test p-value, Welch t-test p-value |
| `learning_curves_eps<ε>.png/.pdf` | average return over environment steps, one panel per env, PPO vs. SPO |
| `ratio_deviation_eps<ε>.png/.pdf` | mean \|r − 1\| per update over training, dashed line at ε |
| `max_ratio_deviation_eps<ε>.png/.pdf` | largest minibatch mean \|r − 1\| per update (rolling max), mean over seeds, band = min–max over seeds, log scale, dashed line at ε |
| `eps_sweep.png/.pdf` | final return against ε, one panel per env with ≥ 2 ε values |
| `results_overview.png/.pdf/.tex/.csv` | the results table reshaped for the report: one row per env × ε, PPO and SPO column blocks; `.tex` is a booktabs table |

Final return = mean episodic return over the last 10% of training steps. Statistics: exact two-sided
permutation test on the 5 vs. 5 final returns (all 252 splits, smallest possible p = 2/252 ≈ 0.008), Welch
t-test as a cross-check, no correction for multiple comparisons.


### 3. Poster figures (poster_figures.py)

Run after `plot_results.py`. Draws the figures at their printed size on the A0 poster (UZH template, column
width 24.8 cm, two columns 51.6 cm) into `mujoco/figures/poster/`:

| File | Content |
| --- | --- |
| `objectives.png/.pdf` | PPO vs. SPO objective over the ratio r for A > 0 |
| `objectives_negative_A.png/.pdf` | the same for A < 0 |
| `all_tasks_eps0.2.png/.pdf` | all four tasks at ε = 0.2: return and max \|r − 1\| over training |
| `eps_effect.png/.pdf` | final return and max \|r − 1\| against ε (Humanoid, pendulum, UMazeDense) |
| `eps_curves.png/.pdf` | learning curves per ε, PPO and SPO in one tile per task |
| `eps_curves_split.png/.pdf` | learning curves per ε, PPO and SPO in separate rows (mean ± 95% CI) |

## Original plan (from the proposal)

- Base implementation: CleanRL (`ppo_continuous_action`); SPO replaces only the policy loss (Algorithm 1,
  line 14 of the paper). Codebase, networks, data pipeline and hyperparameters identical between runs; only
  ε changes.
- Reproduction (C1, C2): Humanoid-v4, ε = 0.2, PPO vs. SPO, 5 seeds.
- Generalization (C1, C2): InvertedDoublePendulum-v4 and Swimmer-v4, ε = 0.2, PPO vs. SPO, 5 seeds.
- ε sweep (H1, H2): ε ∈ {0.05, 0.1, 0.2, 0.3} on Humanoid-v4, InvertedDoublePendulum-v4 and Swimmer-v4.

What changed: HalfCheetah-v4 was added as a second paper task; Swimmer-v4 was replaced by
PointMaze_UMazeDense-v3; the ε sweep covers 0.05/0.1/0.2 on the new tasks and additionally 0.3 on Humanoid.

## Git LFS

Large files: see [configuring Git LFS](https://docs.github.com/en/repositories/working-with-files/managing-large-files/configuring-git-large-file-storage)
and [installing Git LFS](https://docs.github.com/en/articles/installing-git-large-file-storage).
