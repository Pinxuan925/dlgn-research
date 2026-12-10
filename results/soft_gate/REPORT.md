# Soft-Input Single-Gate Benchmark

## Result

- Runs: **9600** (3 input distributions x 200 paired seeds x 16 gates).
- Exact final discrete recovery: **100% in every condition**.
- Soft inputs break the binary-corner symmetry in the optimization trajectory even though all runs eventually recover.

## By input distribution

|   beta_alpha |        runs |   success_rate |   median_recovery_step |   mean_initial_gradient_norm |   mean_dense_grid_mse |
|-------------:|------------:|---------------:|-----------------------:|-----------------------------:|----------------------:|
|     0.200000 | 3200.000000 |       1.000000 |              45.000000 |                     0.127146 |              0.000006 |
|     1.000000 | 3200.000000 |       1.000000 |              45.000000 |                     0.082197 |              0.000034 |
|     5.000000 | 3200.000000 |       1.000000 |              46.000000 |                     0.065469 |              0.000144 |

## Fastest and slowest median recovery

| alpha | fastest gate | step | slowest gate | step |
|---:|:---|---:|:---|---:|
| 0.2 | XOR | 40.0 | FALSE | 51.0 |
| 1 | XOR | 37.5 | TRUE | 54.5 |
| 5 | XOR | 29.0 | TRUE | 55.5 |

## Interpretation boundary

These are optimization-speed differences under a specific continuous-input distribution and loss. They do not establish an intrinsic, parameterization-independent ordering of Boolean gates. The result is exploratory until repeated with a non-overlapping confirmatory seed range.
