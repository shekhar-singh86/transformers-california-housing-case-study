# Recorded California Housing experiment

This report describes a completed new experiment, not a reproduction of the published benchmark table. All twelve model runs were executed on CPU. The dataset contains 20,640 observations and eight numerical predictors. Each of three random partitions used 12,384 training, 4,128 validation, and 4,128 test observations. All four models shared each partition. Hyperparameters were fixed, with no search; validation error selected the transformer checkpoint only.

## Results

| Model | Test RMSE, mean ± SD | Test MAE, mean ± SD | Mean test R² | Mean training time (s) |
|---|---:|---:|---:|---:|
| Mean predictor | 1.1561 ± 0.0120 | 0.9169 ± 0.0126 | -0.0000 | 0.0003 |
| Ridge regression | 0.7306 ± 0.0176 | 0.5304 ± 0.0025 | 0.6002 | 0.0012 |
| Gradient-boosted trees | 0.4477 ± 0.0098 | 0.3017 ± 0.0027 | 0.8498 | 0.4362 |
| Small FT-Transformer | 0.4994 ± 0.0173 | 0.3292 ± 0.0149 | 0.8130 | 109.2346 |

RMSE and MAE use target units of 100,000 US dollars. Means and sample standard deviations summarize three repetitions, using seeds 42, 43, and 44. Each seed controls both the partition and training randomness. These standard deviations are descriptive, not confidence intervals. Test observations can overlap between repetitions.

The gradient-boosted tree model achieved the lowest average error in this experiment. The compact transformer improved on the mean and ridge baselines, but did not match the tree model. These findings apply to the specified configurations and splits. They do not establish the best possible performance of either model family, nor do they imply that transformers are universally preferable for tabular data.

## Model and training details

The original compact FT-style implementation contains 21,889 trainable parameters, with 32-dimensional feature tokens, two blocks, four attention heads, a learned summary token, and ReGLU feed-forward layers. The transformer used AdamW, batch size 256, a maximum of 150 epochs, and validation-based stopping with patience 20. All predictors were standardized using training statistics only. Transformer targets were also standardized using training statistics and converted back before scoring. Detailed configurations and sources are in README.md; executable settings are in run_experiment.py.

Best checkpoint epochs: 87, 134, 103. Total epochs run: 107, 150, 123.

Training times are measured wall-clock times on the recorded CPU environment. Transformer timings include validation passes and checkpoint copying, whereas baseline timings cover model fitting. Data download, preprocessing, final test prediction, and export are excluded. These timings describe the observed run and its procedures; they are not a controlled hardware-efficiency study.

## Verification and limits

Saved partitions were checked for disjoint membership within each repetition. The dataset checksum and training-fitted scaler parameters were verified. All twelve error and R-squared results were recalculated from saved predictions, all three transformer checkpoints reproduced their saved test predictions, and summary means and sample standard deviations were independently recomputed. The repeated seed-42 training reproduced all ten trial validation errors exactly on this machine. Software versions, feature names, dataset checksum, and device information are recorded with the results.

California Housing is a cross-sectional census dataset with a capped target. Random splits can place geographically nearby block groups in different partitions. This experiment does not test forecasting through time or transfer to unseen regions. One dataset, three repetitions, fixed hyperparameters, and different training procedures limit broader comparisons. Published results from Gorishniy et al. (2021) should be discussed separately because the implementation, split protocol, preprocessing, and tuning budget differ.

## Submission use

Use these measured results to revise Section 8. The archive includes code, a notebook, instructions, exact split indices, learning curves, predictions, checkpoints, and verification records. It is ready for author review and public repository preparation. No public repository has yet been created; add its actual URL to the chapter after publication. This report has not been inserted into the manuscript or ALT-TEXT log.
