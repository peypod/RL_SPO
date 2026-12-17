**learning_curves_eps0.05**: Average return over training at ε = 0.05 (Humanoid-v4, InvertedDoublePendulum-v4, PointMaze_UMazeDense-v3). Lines: mean over 5 seeds, smoothed over 25 updates; shaded: 95% confidence interval of the mean.

**ratio_deviation_eps0.05**: Deviation of the probability ratio from 1 at ε = 0.05 (Humanoid-v4, InvertedDoublePendulum-v4, PointMaze_UMazeDense-v3): mean |r − 1| over the minibatches of each update, mean over seeds, smoothed over 25 updates; shaded: ±1 standard deviation; dashed: ε.

**max_ratio_deviation_eps0.05**: Largest deviation of the probability ratio from 1 at ε = 0.05 (Humanoid-v4, InvertedDoublePendulum-v4, PointMaze_UMazeDense-v3): per update, the largest of the 40 minibatch means of |r − 1|; per seed, the maximum over a window of 25 updates; line: mean over seeds, shaded: range over seeds (min to max); dashed: ε; log scale.

**learning_curves_eps0.1**: Average return over training at ε = 0.1 (Humanoid-v4, InvertedDoublePendulum-v4, PointMaze_UMazeDense-v3). Lines: mean over 5 seeds, smoothed over 25 updates; shaded: 95% confidence interval of the mean.

**ratio_deviation_eps0.1**: Deviation of the probability ratio from 1 at ε = 0.1 (Humanoid-v4, InvertedDoublePendulum-v4, PointMaze_UMazeDense-v3): mean |r − 1| over the minibatches of each update, mean over seeds, smoothed over 25 updates; shaded: ±1 standard deviation; dashed: ε.

**max_ratio_deviation_eps0.1**: Largest deviation of the probability ratio from 1 at ε = 0.1 (Humanoid-v4, InvertedDoublePendulum-v4, PointMaze_UMazeDense-v3): per update, the largest of the 40 minibatch means of |r − 1|; per seed, the maximum over a window of 25 updates; line: mean over seeds, shaded: range over seeds (min to max); dashed: ε; log scale.

**learning_curves_eps0.2**: Average return over training at ε = 0.2 (HalfCheetah-v4, Humanoid-v4, InvertedDoublePendulum-v4, PointMaze_UMazeDense-v3). Lines: mean over 5 seeds, smoothed over 25 updates; shaded: 95% confidence interval of the mean.

**ratio_deviation_eps0.2**: Deviation of the probability ratio from 1 at ε = 0.2 (HalfCheetah-v4, Humanoid-v4, InvertedDoublePendulum-v4, PointMaze_UMazeDense-v3): mean |r − 1| over the minibatches of each update, mean over seeds, smoothed over 25 updates; shaded: ±1 standard deviation; dashed: ε.

**max_ratio_deviation_eps0.2**: Largest deviation of the probability ratio from 1 at ε = 0.2 (HalfCheetah-v4, Humanoid-v4, InvertedDoublePendulum-v4, PointMaze_UMazeDense-v3): per update, the largest of the 40 minibatch means of |r − 1|; per seed, the maximum over a window of 25 updates; line: mean over seeds, shaded: range over seeds (min to max); dashed: ε; log scale.

**eps_sweep**: Final return against the trust-region bound ε (Humanoid-v4, InvertedDoublePendulum-v4, PointMaze_UMazeDense-v3). Final return = mean episodic return over the last 10% of training; points: mean over seeds; error bars: 95% confidence interval.

**results_overview**: Final return (mean over the last 10% of training, mean and sample std over 5 seeds) and ratio deviation per environment and ε. Mean |r − 1|: average over training; Max |r − 1|: largest minibatch mean during training (Xie et al. 2025, Table 1), averaged over seeds; worst seed: the largest of the 5 seeds.

**learning_curves_eps0.2_HalfCheetah-v4**: Average return over training at ε = 0.2 (HalfCheetah-v4). Lines: mean over 5 seeds, smoothed over 25 updates; shaded: 95% confidence interval of the mean.

**ratio_deviation_eps0.2_HalfCheetah-v4**: Deviation of the probability ratio from 1 at ε = 0.2 (HalfCheetah-v4): mean |r − 1| over the minibatches of each update, mean over seeds, smoothed over 25 updates; shaded: ±1 standard deviation; dashed: ε.

**max_ratio_deviation_eps0.2_HalfCheetah-v4**: Largest deviation of the probability ratio from 1 at ε = 0.2 (HalfCheetah-v4): per update, the largest of the 40 minibatch means of |r − 1|; per seed, the maximum over a window of 25 updates; line: mean over seeds, shaded: range over seeds (min to max); dashed: ε; log scale.

**learning_curves_eps0.05_Humanoid-v4**: Average return over training at ε = 0.05 (Humanoid-v4). Lines: mean over 5 seeds, smoothed over 25 updates; shaded: 95% confidence interval of the mean.

**ratio_deviation_eps0.05_Humanoid-v4**: Deviation of the probability ratio from 1 at ε = 0.05 (Humanoid-v4): mean |r − 1| over the minibatches of each update, mean over seeds, smoothed over 25 updates; shaded: ±1 standard deviation; dashed: ε.

**max_ratio_deviation_eps0.05_Humanoid-v4**: Largest deviation of the probability ratio from 1 at ε = 0.05 (Humanoid-v4): per update, the largest of the 40 minibatch means of |r − 1|; per seed, the maximum over a window of 25 updates; line: mean over seeds, shaded: range over seeds (min to max); dashed: ε; log scale.

**learning_curves_eps0.1_Humanoid-v4**: Average return over training at ε = 0.1 (Humanoid-v4). Lines: mean over 5 seeds, smoothed over 25 updates; shaded: 95% confidence interval of the mean.

**ratio_deviation_eps0.1_Humanoid-v4**: Deviation of the probability ratio from 1 at ε = 0.1 (Humanoid-v4): mean |r − 1| over the minibatches of each update, mean over seeds, smoothed over 25 updates; shaded: ±1 standard deviation; dashed: ε.

**max_ratio_deviation_eps0.1_Humanoid-v4**: Largest deviation of the probability ratio from 1 at ε = 0.1 (Humanoid-v4): per update, the largest of the 40 minibatch means of |r − 1|; per seed, the maximum over a window of 25 updates; line: mean over seeds, shaded: range over seeds (min to max); dashed: ε; log scale.

**learning_curves_eps0.2_Humanoid-v4**: Average return over training at ε = 0.2 (Humanoid-v4). Lines: mean over 5 seeds, smoothed over 25 updates; shaded: 95% confidence interval of the mean.

**ratio_deviation_eps0.2_Humanoid-v4**: Deviation of the probability ratio from 1 at ε = 0.2 (Humanoid-v4): mean |r − 1| over the minibatches of each update, mean over seeds, smoothed over 25 updates; shaded: ±1 standard deviation; dashed: ε.

**max_ratio_deviation_eps0.2_Humanoid-v4**: Largest deviation of the probability ratio from 1 at ε = 0.2 (Humanoid-v4): per update, the largest of the 40 minibatch means of |r − 1|; per seed, the maximum over a window of 25 updates; line: mean over seeds, shaded: range over seeds (min to max); dashed: ε; log scale.

**learning_curves_eps0.05_InvertedDoublePendulum-v4**: Average return over training at ε = 0.05 (InvertedDoublePendulum-v4). Lines: mean over 5 seeds, smoothed over 25 updates; shaded: 95% confidence interval of the mean.

**ratio_deviation_eps0.05_InvertedDoublePendulum-v4**: Deviation of the probability ratio from 1 at ε = 0.05 (InvertedDoublePendulum-v4): mean |r − 1| over the minibatches of each update, mean over seeds, smoothed over 25 updates; shaded: ±1 standard deviation; dashed: ε.

**max_ratio_deviation_eps0.05_InvertedDoublePendulum-v4**: Largest deviation of the probability ratio from 1 at ε = 0.05 (InvertedDoublePendulum-v4): per update, the largest of the 40 minibatch means of |r − 1|; per seed, the maximum over a window of 25 updates; line: mean over seeds, shaded: range over seeds (min to max); dashed: ε; log scale.

**learning_curves_eps0.1_InvertedDoublePendulum-v4**: Average return over training at ε = 0.1 (InvertedDoublePendulum-v4). Lines: mean over 5 seeds, smoothed over 25 updates; shaded: 95% confidence interval of the mean.

**ratio_deviation_eps0.1_InvertedDoublePendulum-v4**: Deviation of the probability ratio from 1 at ε = 0.1 (InvertedDoublePendulum-v4): mean |r − 1| over the minibatches of each update, mean over seeds, smoothed over 25 updates; shaded: ±1 standard deviation; dashed: ε.

**max_ratio_deviation_eps0.1_InvertedDoublePendulum-v4**: Largest deviation of the probability ratio from 1 at ε = 0.1 (InvertedDoublePendulum-v4): per update, the largest of the 40 minibatch means of |r − 1|; per seed, the maximum over a window of 25 updates; line: mean over seeds, shaded: range over seeds (min to max); dashed: ε; log scale.

**learning_curves_eps0.2_InvertedDoublePendulum-v4**: Average return over training at ε = 0.2 (InvertedDoublePendulum-v4). Lines: mean over 5 seeds, smoothed over 25 updates; shaded: 95% confidence interval of the mean.

**ratio_deviation_eps0.2_InvertedDoublePendulum-v4**: Deviation of the probability ratio from 1 at ε = 0.2 (InvertedDoublePendulum-v4): mean |r − 1| over the minibatches of each update, mean over seeds, smoothed over 25 updates; shaded: ±1 standard deviation; dashed: ε.

**max_ratio_deviation_eps0.2_InvertedDoublePendulum-v4**: Largest deviation of the probability ratio from 1 at ε = 0.2 (InvertedDoublePendulum-v4): per update, the largest of the 40 minibatch means of |r − 1|; per seed, the maximum over a window of 25 updates; line: mean over seeds, shaded: range over seeds (min to max); dashed: ε; log scale.

**learning_curves_eps0.05_PointMaze_UMazeDense-v3**: Average return over training at ε = 0.05 (PointMaze_UMazeDense-v3). Lines: mean over 5 seeds, smoothed over 25 updates; shaded: 95% confidence interval of the mean.

**ratio_deviation_eps0.05_PointMaze_UMazeDense-v3**: Deviation of the probability ratio from 1 at ε = 0.05 (PointMaze_UMazeDense-v3): mean |r − 1| over the minibatches of each update, mean over seeds, smoothed over 25 updates; shaded: ±1 standard deviation; dashed: ε.

**max_ratio_deviation_eps0.05_PointMaze_UMazeDense-v3**: Largest deviation of the probability ratio from 1 at ε = 0.05 (PointMaze_UMazeDense-v3): per update, the largest of the 40 minibatch means of |r − 1|; per seed, the maximum over a window of 25 updates; line: mean over seeds, shaded: range over seeds (min to max); dashed: ε; log scale.

**learning_curves_eps0.1_PointMaze_UMazeDense-v3**: Average return over training at ε = 0.1 (PointMaze_UMazeDense-v3). Lines: mean over 5 seeds, smoothed over 25 updates; shaded: 95% confidence interval of the mean.

**ratio_deviation_eps0.1_PointMaze_UMazeDense-v3**: Deviation of the probability ratio from 1 at ε = 0.1 (PointMaze_UMazeDense-v3): mean |r − 1| over the minibatches of each update, mean over seeds, smoothed over 25 updates; shaded: ±1 standard deviation; dashed: ε.

**max_ratio_deviation_eps0.1_PointMaze_UMazeDense-v3**: Largest deviation of the probability ratio from 1 at ε = 0.1 (PointMaze_UMazeDense-v3): per update, the largest of the 40 minibatch means of |r − 1|; per seed, the maximum over a window of 25 updates; line: mean over seeds, shaded: range over seeds (min to max); dashed: ε; log scale.

**learning_curves_eps0.2_PointMaze_UMazeDense-v3**: Average return over training at ε = 0.2 (PointMaze_UMazeDense-v3). Lines: mean over 5 seeds, smoothed over 25 updates; shaded: 95% confidence interval of the mean.

**ratio_deviation_eps0.2_PointMaze_UMazeDense-v3**: Deviation of the probability ratio from 1 at ε = 0.2 (PointMaze_UMazeDense-v3): mean |r − 1| over the minibatches of each update, mean over seeds, smoothed over 25 updates; shaded: ±1 standard deviation; dashed: ε.

**max_ratio_deviation_eps0.2_PointMaze_UMazeDense-v3**: Largest deviation of the probability ratio from 1 at ε = 0.2 (PointMaze_UMazeDense-v3): per update, the largest of the 40 minibatch means of |r − 1|; per seed, the maximum over a window of 25 updates; line: mean over seeds, shaded: range over seeds (min to max); dashed: ε; log scale.

