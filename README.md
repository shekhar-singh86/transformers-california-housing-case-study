# California Housing: a compact transformer benchmark

Reproducible experiment accompanying **Attention and Transformers: Modern Architectures for Sequence and Tabular Data**, by Shekhar Singh.

This is a new, deliberately small benchmark. It is **not a replication of the numerical results or tuning budget of Gorishniy et al. (2021)**. The transformer is an original compact implementation of their numerical feature tokenization, learned summary token, pre-normalization attention, ReGLU feed-forward layers, and summary-token prediction head. It is not their official software implementation or default model size.

## Run

The recorded experiment was run using Python 3.12.14. Compatibility with other Python versions has not been verified. Create a separate virtual environment, then run:

```bash
python -m venv .venv
# macOS or Linux:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_experiment.py --trial --output trial_results
python run_experiment.py --output results
```

The first run downloads the dataset using scikit-learn. Internet access is needed for that download. The trial uses the full training partition but stops after ten epochs and evaluates **validation data only**. Its results must not be reported as final test results. The full run uses three split seeds. No local dataset paths are hard-coded; `--data-home PATH` is optional. CPU execution is used on every system, including computers with a GPU, for a straightforward reference implementation.

## Dataset and target

California Housing contains 20,640 census block groups and eight numerical predictors, derived from the 1990 census. The outcome is block-group median house value in units of **100,000 US dollars**. It is not an individual-property appraisal or a modern housing-price forecast. The outcome has an upper cap in this dataset. Missing values, if introduced in a different dataset, would require an additional training-fitted imputation step; the supplied data are complete.

Data access and description: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html

## Fixed protocol

- Three independent random partitions use seeds 42, 43, and 44. Each partition contains 12,384 training, 4,128 validation, and 4,128 test observations. Within each repetition all four models use exactly the same partitions.
- `StandardScaler` is fitted on training predictors only and applied to all models. Transformer targets are separately standardized using the training target mean and standard deviation, then predictions are converted back to the original target units. No test values are used in preprocessing, fitting, or checkpoint selection.
- Hyperparameters were fixed before inspecting final test results. There is no hyperparameter search. Validation data select only the transformer's stopping checkpoint. Baselines use their fixed configurations without validation-based selection.
- **Mean predictor:** training target mean.
- **Ridge regression:** penalty alpha = 1.
- **Histogram gradient-boosted trees:** 300 iterations, learning rate 0.05, at most 31 leaves, L2 regularization 1, internal early stopping disabled. Other parameters use the recorded scikit-learn version defaults.
- **Small FT-Transformer:** 32-dimensional tokens, two transformer blocks, four attention heads, ReGLU hidden dimension 64, attention/feed-forward/residual dropout 0.1. The first block omits its initial attention normalization, following the architectural convention described by Gorishniy et al. Each feature has its own learned weight vector and bias. A learned [CLS] token summarizes the row. A layer-normalization, ReLU, linear head predicts the standardized target. The eight input columns are all numerical; no categorical-token path is needed.
- **Training:** AdamW, learning rate 0.001, weight decay 0.00001, batch size 256, maximum 150 epochs, patience 20. Validation RMSE must improve by more than 0.000001 to replace the saved checkpoint. No train-plus-validation refit is performed.
- Each split seed also controls initialization and minibatch order. Repetition variability therefore combines variation in partitions and model training. It does not isolate initialization variability on a fixed test set. Test sets across repetitions can overlap; standard deviations are descriptive and are not confidence intervals.
- Metrics are test RMSE, MAE, and R-squared. Lower RMSE and MAE are better. Errors remain in the target's 100,000-dollar units. Summary standard deviations use the sample definition (denominator n-1).
- Timing uses CPU wall-clock elapsed time on the recorded machine. For the transformer it includes the training loop, validation passes, and best-checkpoint copying; for baseline models it covers `fit`. Dataset download, preprocessing, final prediction, and file export are excluded. These differing training procedures and a shared execution environment limit hardware-efficiency comparisons.

## Files produced

`protocol.json` records versions, device, dataset checksum, seeds, and key settings. `splits_seed_*.npz` stores row indices for exact partitions. Scaler parameters, transformer checkpoints, learning curves, per-model predictions, per-run results, and `summary.csv` are also saved. Run `python verify_results.py --results results` to independently check splits, training-only scaling, metrics, summaries, and restored transformer predictions. Row indices refer to the original scikit-learn dataset order. The original dataset is downloaded rather than redistributed.

## Interpretation limits

This compact comparison has one dataset, fixed configurations, and three repetitions. It cannot establish universal model superiority or determine the best achievable performance of any model family. Random geographic splits can place nearby census block groups in different partitions. They assess interpolation under this sampling protocol, not transfer to new geographic regions; spatially grouped evaluation would answer a different question. There is no timestamp-based evaluation because this is a cross-sectional dataset. Fixed configurations and unequal training procedures should not be described as an equal tuning-budget contest.

## References

Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting deep learning models for tabular data. *Advances in Neural Information Processing Systems, 34*, 18932–18943. https://arxiv.org/abs/2106.11959

Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions. *Statistics & Probability Letters, 33*(3), 291–297. https://doi.org/10.1016/S0167-7152(96)00140-X

## Notebook

`California_Housing_Case_Study.ipynb` reads the supplied results by default. Its optional run switches reproduce the trial or full experiment in separate output folders. Open it with Jupyter or a compatible notebook application; install Jupyter separately if needed. The command-line experiment does not require Jupyter.

## About this repository

This repository provides the code, notebook, and recorded results for the California Housing case study accompanying the chapter “Attention and Transformers: Modern Architectures for Sequence and Tabular Data.” Instructions for running the experiment and verifying the results are provided above. The dataset and third-party software remain subject to their respective terms.
