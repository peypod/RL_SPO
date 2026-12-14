# SPO vs. PPO on MuJoCo: full results

Reproduction and extension of Xie et al. (ICML 2025), *Simple Policy Optimization*, with the authors' code. 5 seeds per configuration, 10M environment steps per run. Final return: mean over the last 10% of training.

## Learning curves per ε

### PPO and SPO separately

![PPO and SPO separately](poster/eps_curves_split.png)

Average return over training for ε = 0.05, 0.1, 0.2 (darker = larger ε), mean ± 95% CI over 5 seeds. Each task shares its y-axis across both rows. The pendulum bands are wide because its runs are bimodal: some seeds solve the task, others do not.

### PPO and SPO in one tile

![PPO and SPO in one tile](poster/eps_curves.png)

The same mean curves without bands.

## All tasks at ε = 0.2

### Return and ratio deviation

![Return and ratio deviation](poster/all_tasks_eps0.2.png)

Top: average return (mean ± 95% CI). Bottom: largest |r − 1| per update (rolling max over 25 updates, log scale; band: min–max over seeds); dashed: ε.

### Effect of ε

![Effect of ε](poster/eps_effect.png)

Final return (mean ± 95% CI) and max |r − 1| against ε; dashed: |r − 1| = ε.

## SPO vs. PPO per task and ε

`perm_p_two_sided`: exact two-sided permutation test on the 5 vs. 5 final returns (all 252 splits; smallest possible p = 2/252 ≈ 0.008). `welch_p_two_sided`: Welch t-test as a cross-check. No correction for multiple comparisons.

| env | eps | n_ppo | n_spo | ppo_mean | spo_mean | spo_minus_ppo | spo_over_ppo | perm_p_two_sided | welch_p_two_sided |
|---|---|---|---|---|---|---|---|---|---|
| HalfCheetah-v4 | 0.2 | 5 | 5 | 4345 | 4985 | 640.7 | 1.147 | 0.5317 | 0.5783 |
| Humanoid-v4 | 0.05 | 5 | 5 | 1826 | 3513 | 1688 | 1.924 | 0.007937 | 0.000161 |
| Humanoid-v4 | 0.1 | 5 | 5 | 1135 | 3910 | 2775 | 3.444 | 0.007937 | 7.91e-05 |
| Humanoid-v4 | 0.2 | 5 | 5 | 739.1 | 3399 | 2660 | 4.599 | 0.007937 | 0.0007224 |
| Humanoid-v4 | 0.3 | 5 | 5 | 711.1 | 1837 | 1126 | 2.583 | 0.007937 | 0.03397 |
| InvertedDoublePendulum-v4 | 0.05 | 5 | 5 | 4423 | 1826 | -2596 | 0.4129 | 0.2063 | 0.252 |
| InvertedDoublePendulum-v4 | 0.1 | 5 | 5 | 5899 | 1927 | -3972 | 0.3266 | 0.07937 | 0.06487 |
| InvertedDoublePendulum-v4 | 0.2 | 5 | 5 | 3530 | 2112 | -1418 | 0.5982 | 0.7857 | 0.5814 |
| PointMaze_UMazeDense-v3 | 0.05 | 5 | 5 | 192.7 | 196.1 | 3.349 | 1.017 | 0.2857 | 0.2288 |
| PointMaze_UMazeDense-v3 | 0.1 | 5 | 5 | 194.8 | 195.8 | 1.028 | 1.005 | 0.3889 | 0.3806 |
| PointMaze_UMazeDense-v3 | 0.2 | 5 | 5 | 195.4 | 194.1 | -1.26 | 0.9935 | 0.7381 | 0.7321 |

## All results

`final_std`: sample std over seeds; `ci95_half`: half-width of the 95% t-interval. `mean_ratio_dev`: mean |r − 1| over training; `max_ratio_dev`: largest minibatch mean |r − 1| during training (Xie et al. 2025, Table 1), averaged over seeds; `max_ratio_dev_worst_seed`: the largest of the 5 seeds. Humanoid ε = 0.3 appears only in the tables.

| env | eps | algo | n_seeds | final_mean | final_std | ci95_half | mean_ratio_dev | max_ratio_dev | max_ratio_dev_worst_seed |
|---|---|---|---|---|---|---|---|---|---|
| HalfCheetah-v4 | 0.2 | PPO | 5 | 4345 | 2337 | 2902 | 0.1127 | 0.2447 | 0.2585 |
| HalfCheetah-v4 | 0.2 | SPO | 5 | 4985 | 486.2 | 603.7 | 0.04211 | 0.08358 | 0.08637 |
| Humanoid-v4 | 0.05 | PPO | 5 | 1826 | 423.6 | 526 | 0.1965 | 24.96 | 46.02 |
| Humanoid-v4 | 0.05 | SPO | 5 | 3513 | 365.7 | 454.1 | 0.0261 | 0.04621 | 0.04946 |
| Humanoid-v4 | 0.1 | PPO | 5 | 1135 | 258.6 | 321.1 | 0.4477 | 335.9 | 962.7 |
| Humanoid-v4 | 0.1 | SPO | 5 | 3910 | 556.8 | 691.3 | 0.04703 | 0.08872 | 0.09164 |
| Humanoid-v4 | 0.2 | PPO | 5 | 739.1 | 44.57 | 55.35 | 0.9956 | 528.1 | 1097 |
| Humanoid-v4 | 0.2 | SPO | 5 | 3399 | 640.8 | 795.6 | 0.0918 | 0.1766 | 0.1861 |
| Humanoid-v4 | 0.3 | PPO | 5 | 711.1 | 52.47 | 65.15 | 1.454 | 4891 | 1.917e+04 |
| Humanoid-v4 | 0.3 | SPO | 5 | 1837 | 796.4 | 988.9 | 0.1377 | 0.3792 | 0.6397 |
| InvertedDoublePendulum-v4 | 0.05 | PPO | 5 | 4423 | 3685 | 4575 | 0.03518 | 0.2407 | 0.6738 |
| InvertedDoublePendulum-v4 | 0.05 | SPO | 5 | 1826 | 2888 | 3586 | 0.01758 | 0.09079 | 0.1277 |
| InvertedDoublePendulum-v4 | 0.1 | PPO | 5 | 5899 | 3356 | 4167 | 0.04895 | 0.2551 | 0.4763 |
| InvertedDoublePendulum-v4 | 0.1 | SPO | 5 | 1927 | 2298 | 2853 | 0.02747 | 0.1298 | 0.1621 |
| InvertedDoublePendulum-v4 | 0.2 | PPO | 5 | 3530 | 4171 | 5179 | 0.1111 | 0.8271 | 1.166 |
| InvertedDoublePendulum-v4 | 0.2 | SPO | 5 | 2112 | 3608 | 4480 | 0.08094 | 0.6761 | 1.085 |
| PointMaze_UMazeDense-v3 | 0.05 | PPO | 5 | 192.7 | 4.705 | 5.842 | 0.01507 | 0.0418 | 0.04423 |
| PointMaze_UMazeDense-v3 | 0.05 | SPO | 5 | 196.1 | 3.185 | 3.955 | 0.00481 | 0.01402 | 0.01508 |
| PointMaze_UMazeDense-v3 | 0.1 | PPO | 5 | 194.8 | 1.47 | 1.825 | 0.02687 | 0.07559 | 0.07845 |
| PointMaze_UMazeDense-v3 | 0.1 | SPO | 5 | 195.8 | 1.98 | 2.459 | 0.008136 | 0.024 | 0.0258 |
| PointMaze_UMazeDense-v3 | 0.2 | PPO | 5 | 195.4 | 7.031 | 8.731 | 0.05055 | 0.1405 | 0.1425 |
| PointMaze_UMazeDense-v3 | 0.2 | SPO | 5 | 194.1 | 3.482 | 4.323 | 0.01383 | 0.04407 | 0.04639 |
