# Circuit follow-up: measured results

Run date: 17 October 2026. Original results are unchanged. New results use seeds 30000–30099.

## Recovery and failure categories

Soft exact means all thresholded truth-table outputs are correct, not zero continuous error.
Soft-only correct is rounding-associated loss; neither-correct includes continuous classification failure but does not rule out additional rounding damage.

| arm                 |   depth | target_family   |   step |   n |   hard_successes |   hard_rate |   wilson_low |   wilson_high |   soft_successes |   mean_soft_balanced_accuracy |   mean_hard_balanced_accuracy |   mean_loss |   both_correct |   soft_only_correct |   hard_only_correct |   neither_correct |
|:--------------------|--------:|:----------------|-------:|----:|-----------------:|------------:|-------------:|--------------:|-----------------:|------------------------------:|------------------------------:|------------:|---------------:|--------------------:|--------------------:|------------------:|
| new_seed_baseline   |       2 | AND             |    600 | 100 |               96 |        0.96 |    0.9016    |       0.9843  |               97 |                        0.985  |                        0.9847 |   0.005785  |             96 |                   1 |                   0 |                 3 |
| new_seed_baseline   |       2 | AND             |   3000 | 100 |               97 |        0.97 |    0.9155    |       0.9897  |               97 |                        0.985  |                        0.985  |   0.004255  |             97 |                   0 |                   0 |                 3 |
| new_seed_baseline   |       2 | OR              |    600 | 100 |               95 |        0.95 |    0.8882    |       0.9785  |               98 |                        0.99   |                        0.989  |   0.005394  |             95 |                   3 |                   0 |                 2 |
| new_seed_baseline   |       2 | OR              |   3000 | 100 |               98 |        0.98 |    0.93      |       0.9945  |               99 |                        0.995  |                        0.9947 |   0.002161  |             98 |                   1 |                   0 |                 1 |
| new_seed_baseline   |       2 | XOR             |    600 | 100 |              100 |        1    |    0.963     |       1       |              100 |                        1      |                        1      |   0.0007123 |            100 |                   0 |                   0 |                 0 |
| new_seed_baseline   |       2 | XOR             |   3000 | 100 |              100 |        1    |    0.963     |       1       |              100 |                        1      |                        1      |   4.169e-05 |            100 |                   0 |                   0 |                 0 |
| new_seed_baseline   |       3 | AND             |    600 | 100 |               39 |        0.39 |    0.3002    |       0.488   |               44 |                        0.72   |                        0.7199 |   0.008803  |             39 |                   5 |                   0 |                56 |
| new_seed_baseline   |       3 | AND             |   3000 | 100 |               49 |        0.49 |    0.3942    |       0.5865  |               50 |                        0.75   |                        0.75   |   0.00726   |             49 |                   1 |                   0 |                50 |
| new_seed_baseline   |       3 | OR              |    600 | 100 |               36 |        0.36 |    0.2727    |       0.4576  |               36 |                        0.68   |                        0.68   |   0.009528  |             36 |                   0 |                   0 |                64 |
| new_seed_baseline   |       3 | OR              |   3000 | 100 |               42 |        0.42 |    0.328     |       0.5179  |               43 |                        0.715  |                        0.715  |   0.008143  |             42 |                   1 |                   0 |                57 |
| new_seed_baseline   |       3 | XOR             |    600 | 100 |               35 |        0.35 |    0.2636    |       0.4475  |               35 |                        0.6748 |                        0.675  |   0.4508    |             35 |                   0 |                   0 |                65 |
| new_seed_baseline   |       3 | XOR             |   3000 | 100 |               42 |        0.42 |    0.328     |       0.5179  |               42 |                        0.7097 |                        0.71   |   0.402     |             42 |                   0 |                   0 |                58 |
| new_seed_small_init |       2 | AND             |    600 | 100 |              100 |        1    |    0.963     |       1       |              100 |                        1      |                        1      |   0.0006077 |            100 |                   0 |                   0 |                 0 |
| new_seed_small_init |       2 | AND             |   3000 | 100 |              100 |        1    |    0.963     |       1       |              100 |                        1      |                        1      |   3.518e-05 |            100 |                   0 |                   0 |                 0 |
| new_seed_small_init |       2 | OR              |    600 | 100 |              100 |        1    |    0.963     |       1       |              100 |                        1      |                        1      |   0.0006078 |            100 |                   0 |                   0 |                 0 |
| new_seed_small_init |       2 | OR              |   3000 | 100 |              100 |        1    |    0.963     |       1       |              100 |                        1      |                        1      |   3.51e-05  |            100 |                   0 |                   0 |                 0 |
| new_seed_small_init |       2 | XOR             |    600 | 100 |              100 |        1    |    0.963     |       1       |              100 |                        1      |                        1      |   0.0007129 |            100 |                   0 |                   0 |                 0 |
| new_seed_small_init |       2 | XOR             |   3000 | 100 |              100 |        1    |    0.963     |       1       |              100 |                        1      |                        1      |   4.191e-05 |            100 |                   0 |                   0 |                 0 |
| new_seed_small_init |       3 | AND             |    600 | 100 |               25 |        0.25 |    0.1755    |       0.343   |               25 |                        0.625  |                        0.625  |   0.01126   |             25 |                   0 |                   0 |                75 |
| new_seed_small_init |       3 | AND             |   3000 | 100 |               25 |        0.25 |    0.1755    |       0.343   |               25 |                        0.625  |                        0.625  |   0.01097   |             25 |                   0 |                   0 |                75 |
| new_seed_small_init |       3 | OR              |    600 | 100 |               23 |        0.23 |    0.1584    |       0.3215  |               23 |                        0.615  |                        0.615  |   0.01163   |             23 |                   0 |                   0 |                77 |
| new_seed_small_init |       3 | OR              |   3000 | 100 |               23 |        0.23 |    0.1584    |       0.3215  |               23 |                        0.615  |                        0.615  |   0.01126   |             23 |                   0 |                   0 |                77 |
| new_seed_small_init |       3 | XOR             |    600 | 100 |                0 |        0    |    3.469e-18 |       0.03699 |                0 |                        0.5002 |                        0.5    |   0.6931    |              0 |                   0 |                   0 |               100 |
| new_seed_small_init |       3 | XOR             |   3000 | 100 |                1 |        0.01 |    0.001767  |       0.05449 |                1 |                        0.5046 |                        0.5025 |   0.6862    |              1 |                   0 |                   0 |                99 |
| old_seed_replay     |       2 | AND             |    600 | 100 |               93 |        0.93 |    0.8625    |       0.9657  |               93 |                        0.965  |                        0.965  |   0.01019   |             93 |                   0 |                   0 |                 7 |
| old_seed_replay     |       2 | OR              |    600 | 100 |               93 |        0.93 |    0.8625    |       0.9657  |               95 |                        0.975  |                        0.9743 |   0.008882  |             93 |                   2 |                   0 |                 5 |
| old_seed_replay     |       2 | XOR             |    600 | 100 |              100 |        1    |    0.963     |       1       |              100 |                        1      |                        1      |   0.0007132 |            100 |                   0 |                   0 |                 0 |
| old_seed_replay     |       3 | AND             |    600 | 100 |               30 |        0.3  |    0.2189    |       0.3958  |               33 |                        0.665  |                        0.6699 |   0.009815  |             30 |                   3 |                   0 |                67 |
| old_seed_replay     |       3 | OR              |    600 | 100 |               38 |        0.38 |    0.291     |       0.4779  |               40 |                        0.7    |                        0.7098 |   0.009086  |             38 |                   2 |                   0 |                60 |
| old_seed_replay     |       3 | XOR             |    600 | 100 |               36 |        0.36 |    0.2727    |       0.4576  |               36 |                        0.6796 |                        0.6799 |   0.4458    |             36 |                   0 |                   0 |                64 |

## Paired budget and initialization comparisons

Rescued/lost are seed-matched discordant outcomes. P-values are exact two-sided binomial values on discordant pairs, unadjusted across exploratory comparisons.

| arm                       |   depth | target_family   | comparison                      |   n |   first_rate |   second_rate |   difference |   rescued |   lost |   unchanged |   exact_two_sided_p |   step |
|:--------------------------|--------:|:----------------|:--------------------------------|----:|-------------:|--------------:|-------------:|----------:|-------:|------------:|--------------------:|-------:|
| new_seed_baseline         |       2 | AND             | 1200 steps minus 600 steps      | 100 |         0.96 |          0.97 |         0.01 |         1 |      0 |          99 |           1         |    nan |
| new_seed_baseline         |       2 | AND             | 3000 steps minus 600 steps      | 100 |         0.96 |          0.97 |         0.01 |         1 |      0 |          99 |           1         |    nan |
| new_seed_baseline         |       2 | OR              | 1200 steps minus 600 steps      | 100 |         0.95 |          0.97 |         0.02 |         2 |      0 |          98 |           0.5       |    nan |
| new_seed_baseline         |       2 | OR              | 3000 steps minus 600 steps      | 100 |         0.95 |          0.98 |         0.03 |         3 |      0 |          97 |           0.25      |    nan |
| new_seed_baseline         |       2 | XOR             | 1200 steps minus 600 steps      | 100 |         1    |          1    |         0    |         0 |      0 |         100 |           1         |    nan |
| new_seed_baseline         |       2 | XOR             | 3000 steps minus 600 steps      | 100 |         1    |          1    |         0    |         0 |      0 |         100 |           1         |    nan |
| new_seed_baseline         |       3 | AND             | 1200 steps minus 600 steps      | 100 |         0.39 |          0.43 |         0.04 |         4 |      0 |          96 |           0.125     |    nan |
| new_seed_baseline         |       3 | AND             | 3000 steps minus 600 steps      | 100 |         0.39 |          0.49 |         0.1  |        10 |      0 |          90 |           0.001953  |    nan |
| new_seed_baseline         |       3 | OR              | 1200 steps minus 600 steps      | 100 |         0.36 |          0.38 |         0.02 |         2 |      0 |          98 |           0.5       |    nan |
| new_seed_baseline         |       3 | OR              | 3000 steps minus 600 steps      | 100 |         0.36 |          0.42 |         0.06 |         6 |      0 |          94 |           0.03125   |    nan |
| new_seed_baseline         |       3 | XOR             | 1200 steps minus 600 steps      | 100 |         0.35 |          0.37 |         0.02 |         2 |      0 |          98 |           0.5       |    nan |
| new_seed_baseline         |       3 | XOR             | 3000 steps minus 600 steps      | 100 |         0.35 |          0.42 |         0.07 |         7 |      0 |          93 |           0.01562   |    nan |
| new_seed_small_init       |       2 | AND             | 1200 steps minus 600 steps      | 100 |         1    |          1    |         0    |         0 |      0 |         100 |           1         |    nan |
| new_seed_small_init       |       2 | AND             | 3000 steps minus 600 steps      | 100 |         1    |          1    |         0    |         0 |      0 |         100 |           1         |    nan |
| new_seed_small_init       |       2 | OR              | 1200 steps minus 600 steps      | 100 |         1    |          1    |         0    |         0 |      0 |         100 |           1         |    nan |
| new_seed_small_init       |       2 | OR              | 3000 steps minus 600 steps      | 100 |         1    |          1    |         0    |         0 |      0 |         100 |           1         |    nan |
| new_seed_small_init       |       2 | XOR             | 1200 steps minus 600 steps      | 100 |         1    |          1    |         0    |         0 |      0 |         100 |           1         |    nan |
| new_seed_small_init       |       2 | XOR             | 3000 steps minus 600 steps      | 100 |         1    |          1    |         0    |         0 |      0 |         100 |           1         |    nan |
| new_seed_small_init       |       3 | AND             | 1200 steps minus 600 steps      | 100 |         0.25 |          0.25 |         0    |         0 |      0 |         100 |           1         |    nan |
| new_seed_small_init       |       3 | AND             | 3000 steps minus 600 steps      | 100 |         0.25 |          0.25 |         0    |         0 |      0 |         100 |           1         |    nan |
| new_seed_small_init       |       3 | OR              | 1200 steps minus 600 steps      | 100 |         0.23 |          0.23 |         0    |         0 |      0 |         100 |           1         |    nan |
| new_seed_small_init       |       3 | OR              | 3000 steps minus 600 steps      | 100 |         0.23 |          0.23 |         0    |         0 |      0 |         100 |           1         |    nan |
| new_seed_small_init       |       3 | XOR             | 1200 steps minus 600 steps      | 100 |         0    |          0    |         0    |         0 |      0 |         100 |           1         |    nan |
| new_seed_small_init       |       3 | XOR             | 3000 steps minus 600 steps      | 100 |         0    |          0.01 |         0.01 |         1 |      0 |          99 |           1         |    nan |
| initialization_comparison |       2 | AND             | init std 0.1 minus init std 1.0 | 100 |         0.96 |          1    |         0.04 |         4 |      0 |          96 |           0.125     |    600 |
| initialization_comparison |       2 | AND             | init std 0.1 minus init std 1.0 | 100 |         0.97 |          1    |         0.03 |         3 |      0 |          97 |           0.25      |   3000 |
| initialization_comparison |       2 | OR              | init std 0.1 minus init std 1.0 | 100 |         0.95 |          1    |         0.05 |         5 |      0 |          95 |           0.0625    |    600 |
| initialization_comparison |       2 | OR              | init std 0.1 minus init std 1.0 | 100 |         0.98 |          1    |         0.02 |         2 |      0 |          98 |           0.5       |   3000 |
| initialization_comparison |       2 | XOR             | init std 0.1 minus init std 1.0 | 100 |         1    |          1    |         0    |         0 |      0 |         100 |           1         |    600 |
| initialization_comparison |       2 | XOR             | init std 0.1 minus init std 1.0 | 100 |         1    |          1    |         0    |         0 |      0 |         100 |           1         |   3000 |
| initialization_comparison |       3 | AND             | init std 0.1 minus init std 1.0 | 100 |         0.39 |          0.25 |        -0.14 |         8 |     22 |          70 |           0.01612   |    600 |
| initialization_comparison |       3 | AND             | init std 0.1 minus init std 1.0 | 100 |         0.49 |          0.25 |        -0.24 |         6 |     30 |          64 |           6.96e-05  |   3000 |
| initialization_comparison |       3 | OR              | init std 0.1 minus init std 1.0 | 100 |         0.36 |          0.23 |        -0.13 |         8 |     21 |          71 |           0.02412   |    600 |
| initialization_comparison |       3 | OR              | init std 0.1 minus init std 1.0 | 100 |         0.42 |          0.23 |        -0.19 |         7 |     26 |          67 |           0.001319  |   3000 |
| initialization_comparison |       3 | XOR             | init std 0.1 minus init std 1.0 | 100 |         0.35 |          0    |        -0.35 |         0 |     35 |          65 |           5.821e-11 |    600 |
| initialization_comparison |       3 | XOR             | init std 0.1 minus init std 1.0 | 100 |         0.42 |          0.01 |        -0.41 |         1 |     42 |          57 |           1e-11     |   3000 |

## Initial gradient discrimination

Rank AUC > 0.5 means larger initial values tend to accompany later success in the same task. These are in-sample descriptive comparisons, not validated predictors or causal effects.

| arm                 |   depth | target_family   |   step | feature            |   n |   successes |   in_sample_auc_larger_predicts_success |
|:--------------------|--------:|:----------------|-------:|:-------------------|----:|------------:|----------------------------------------:|
| new_seed_baseline   |       2 | AND             |   3000 | input_output_ratio | 100 |          97 |                                  0.6632 |
| new_seed_baseline   |       2 | OR              |   3000 | input_output_ratio | 100 |          98 |                                  0.6786 |
| new_seed_baseline   |       2 | XOR             |   3000 | input_output_ratio | 100 |         100 |                                nan      |
| new_seed_baseline   |       3 | AND             |   3000 | input_output_ratio | 100 |          49 |                                  0.4778 |
| new_seed_baseline   |       3 | OR              |   3000 | input_output_ratio | 100 |          42 |                                  0.569  |
| new_seed_baseline   |       3 | XOR             |   3000 | input_output_ratio | 100 |          42 |                                  0.328  |
| new_seed_small_init |       2 | AND             |   3000 | input_output_ratio | 100 |         100 |                                nan      |
| new_seed_small_init |       2 | OR              |   3000 | input_output_ratio | 100 |         100 |                                nan      |
| new_seed_small_init |       2 | XOR             |   3000 | input_output_ratio | 100 |         100 |                                nan      |
| new_seed_small_init |       3 | AND             |   3000 | input_output_ratio | 100 |          25 |                                  0.4517 |
| new_seed_small_init |       3 | OR              |   3000 | input_output_ratio | 100 |          23 |                                  0.4828 |
| new_seed_small_init |       3 | XOR             |   3000 | input_output_ratio | 100 |           1 |                                  0.8687 |

## Reproduction checks

|   depth |   target_code |   runs | passed   |
|--------:|--------------:|-------:|:---------|
|       2 |             6 |    100 | True     |
|       2 |             8 |    100 | True     |
|       2 |            14 |    100 | True     |
|       3 |             6 |    100 | True     |
|       3 |             8 |    100 | True     |
|       3 |            14 |    100 | True     |

## Saved analysis tables

- endpoint_summary.csv: exact recovery, intervals, four failure categories.
- paired_comparisons.csv: matched budget/initialization transitions.
- initial_gradients_by_outcome.csv and initial_gradient_discrimination.csv.
- gate_trajectories_by_final_outcome.csv: gradients, entropy, confidence, gate changes and latest Adam update.
- hybrid_summary.csv: all soft/hard layer masks at frozen trained parameters.
- example_seeds.csv and example_gate_trajectories.csv: first two seeds per outcome category.
- checkpoints/: tensor snapshots enabling independent forward checks.

A hybrid layer intervention changes inference, not the learned parameters. Initialization changes both initial gate probabilities and optimization dynamics. Neither intervention alone proves that small initial gradients cause failure.
