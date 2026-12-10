# Matched Fixed-Wiring Circuit Benchmark

## Result

- Runs: **900** (3 depths x 3 gate families x 100 paired seeds).
- Every condition uses the complete truth table and an identical balanced binary-tree topology.
- Functional recovery means exact agreement on every truth-table row after discretization.
- Structure recovery requires every internal gate to equal the generating gate and is deliberately reported separately.

|   depth | target_family   |   functional_successes |   runs |   functional_recovery_rate |   functional_wilson_95_low |   functional_wilson_95_high |   structure_recovery_rate |   mean_discrete_accuracy |   mean_discrete_balanced_accuracy |   conditional_median_function_step |
|--------:|:----------------|-----------------------:|-------:|---------------------------:|---------------------------:|----------------------------:|--------------------------:|-------------------------:|----------------------------------:|-----------------------------------:|
|       1 | AND             |                    100 |    100 |                     1.0000 |                     0.9630 |                      1.0000 |                    1.0000 |                   1.0000 |                            1.0000 |                            44.5000 |
|       1 | OR              |                    100 |    100 |                     1.0000 |                     0.9630 |                      1.0000 |                    1.0000 |                   1.0000 |                            1.0000 |                            44.0000 |
|       1 | XOR             |                    100 |    100 |                     1.0000 |                     0.9630 |                      1.0000 |                    1.0000 |                   1.0000 |                            1.0000 |                            46.0000 |
|       2 | AND             |                     93 |    100 |                     0.9300 |                     0.8625 |                      0.9657 |                    0.2400 |                   0.9956 |                            0.9650 |                            73.0000 |
|       2 | OR              |                     93 |    100 |                     0.9300 |                     0.8625 |                      0.9657 |                    0.2500 |                   0.9956 |                            0.9743 |                            71.0000 |
|       2 | XOR             |                    100 |    100 |                     1.0000 |                     0.9630 |                      1.0000 |                    0.2700 |                   1.0000 |                            1.0000 |                            53.0000 |
|       3 | AND             |                     30 |    100 |                     0.3000 |                     0.2189 |                      0.3958 |                    0.0100 |                   0.9972 |                            0.6699 |                           186.0000 |
|       3 | OR              |                     38 |    100 |                     0.3800 |                     0.2910 |                      0.4779 |                    0.0100 |                   0.9974 |                            0.7098 |                           166.5000 |
|       3 | XOR             |                     36 |    100 |                     0.3600 |                     0.2727 |                      0.4576 |                    0.0000 |                   0.6799 |                            0.6799 |                           127.0000 |

## Main observations

1. All depth-1 conditions recover, reproducing the isolated-gate baseline.
2. At depth 2, XOR reaches 100% functional recovery while AND and OR each reach 93%.
3. At depth 3, exact functional recovery falls to 30% for AND, 38% for OR, and 36% for XOR.
4. Structure recovery is much lower than functional recovery, demonstrating non-identifiability: alternative internal gate assignments can implement the same external function.
5. Ordinary depth-3 accuracy is especially misleading for AND and OR because only one of 256 truth-table rows belongs to the minority class. Exact recovery and balanced accuracy must remain primary diagnostics.
6. At initialization, the mean gradient norm at the output-side gate is about 100x larger than at input-side gates for every depth-3 family, consistent with a depth-related gradient-propagation obstruction.

## Depth-3 initial gradient profile

| target_family   |   input_side |     middle |   output_side |   output_to_input_ratio |
|:----------------|-------------:|-----------:|--------------:|------------------------:|
| AND             |  0.00163475  | 0.0168162  |     0.165469  |                 101.22  |
| OR              |  0.00156992  | 0.0165053  |     0.164423  |                 104.733 |
| XOR             |  0.000218177 | 0.00206784 |     0.0239535 |                 109.789 |

## Evidence status

This is an exploratory, reproducible finite experiment. It demonstrates a depth-dependent optimization phenomenon under the frozen protocol; it is not yet a theorem or a parameterization-independent gate ranking. Confirmatory seeds and intervention experiments remain open.
