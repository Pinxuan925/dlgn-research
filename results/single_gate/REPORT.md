# Single-Gate Binary Benchmark Report

## Status

- Total runs: **3200**
- Overall exact discrete recovery: **1.0000**
- Range across the 16 target gates: **1.0000–1.0000**
- Primary endpoint: exact equality of the discretized gate and the target truth table.

## Gate-level results

|   target_code | target_name   |   successes |   runs |   success_rate |   wilson_95_low |   wilson_95_high |   mean_initial_gradient_norm |   median_first_recovery_step |
|--------------:|:--------------|------------:|-------:|---------------:|----------------:|-----------------:|-----------------------------:|-----------------------------:|
|             0 | FALSE         |         200 |    200 |              1 |        0.981155 |                1 |                     0.170588 |                         43   |
|             1 | NOR           |         200 |    200 |              1 |        0.981155 |                1 |                     0.167859 |                         43   |
|             2 | NOT_A_AND_B   |         200 |    200 |              1 |        0.981155 |                1 |                     0.170214 |                         43   |
|             3 | NOT_A         |         200 |    200 |              1 |        0.981155 |                1 |                     0.170961 |                         46   |
|             4 | A_AND_NOT_B   |         200 |    200 |              1 |        0.981155 |                1 |                     0.166663 |                         48   |
|             5 | NOT_B         |         200 |    200 |              1 |        0.981155 |                1 |                     0.169428 |                         43.5 |
|             6 | XOR           |         200 |    200 |              1 |        0.981155 |                1 |                     0.164417 |                         43   |
|             7 | NAND          |         200 |    200 |              1 |        0.981155 |                1 |                     0.169628 |                         43   |
|             8 | AND           |         200 |    200 |              1 |        0.981155 |                1 |                     0.181199 |                         46.5 |
|             9 | XNOR          |         200 |    200 |              1 |        0.981155 |                1 |                     0.178565 |                         45   |
|            10 | B             |         200 |    200 |              1 |        0.981155 |                1 |                     0.174941 |                         46   |
|            11 | A_IMPLIES_B   |         200 |    200 |              1 |        0.981155 |                1 |                     0.177183 |                         43   |
|            12 | A             |         200 |    200 |              1 |        0.981155 |                1 |                     0.17497  |                         43   |
|            13 | B_IMPLIES_A   |         200 |    200 |              1 |        0.981155 |                1 |                     0.174272 |                         47   |
|            14 | OR            |         200 |    200 |              1 |        0.981155 |                1 |                     0.165882 |                         43   |
|            15 | TRUE          |         200 |    200 |              1 |        0.981155 |                1 |                     0.170454 |                         46.5 |

## Interpretation

All runs recovered the correct discrete gate. This is consistent with the symmetry baseline, but it does not establish that deeper networks are equally trainable.

This benchmark uses only binary corner inputs. It is a correctness and symmetry baseline. The next scientific gate is to test soft inputs and controlled multi-gate compositions, where the continuous extensions and gradient paths can differ.
