# Projection-biased initialization control

Configuration fixed before training; 1500 new trajectories and 300 reused standard trajectories.
Every condition uses depth 3, 100 seeds, full truth tables, and unchanged training settings.

## Outcomes

| cohort             | arm              | target_family   |   step |   n |   hard_successes |   hard_rate |   wilson_95_low |   wilson_95_high |   soft_successes |   mean_loss |   mean_soft_balanced_accuracy |   both_correct |   soft_only_correct |   hard_only_correct |   neither_correct |
|:-------------------|:-----------------|:----------------|-------:|----:|-----------------:|------------:|----------------:|-----------------:|-----------------:|------------:|------------------------------:|---------------:|--------------------:|--------------------:|------------------:|
| confirmation_40000 | projection       | AND             |    600 | 100 |               23 |        0.23 |      0.15843    |         0.32154  |               23 |   0.011451  |                       0.615   |             23 |                   0 |                   0 |                77 |
| confirmation_40000 | projection       | AND             |   3000 | 100 |               24 |        0.24 |      0.16691    |         0.33232  |               24 |   0.011116  |                       0.62    |             24 |                   0 |                   0 |                76 |
| confirmation_40000 | projection       | OR              |    600 | 100 |               19 |        0.19 |      0.12515    |         0.27779  |               19 |   0.01206   |                       0.595   |             19 |                   0 |                   0 |                81 |
| confirmation_40000 | projection       | OR              |   3000 | 100 |               19 |        0.19 |      0.12515    |         0.27779  |               19 |   0.011846  |                       0.595   |             19 |                   0 |                   0 |                81 |
| confirmation_40000 | projection       | XOR             |    600 | 100 |                0 |        0    |      3.4694e-18 |         0.036993 |                0 |   0.69315   |                       0.5     |              0 |                   0 |                   0 |               100 |
| confirmation_40000 | projection       | XOR             |   3000 | 100 |                0 |        0    |      3.4694e-18 |         0.036993 |                0 |   0.69315   |                       0.49988 |              0 |                   0 |                   0 |               100 |
| confirmation_40000 | random_gate_bias | AND             |    600 | 100 |               40 |        0.4  |      0.3094     |         0.498    |               39 |   0.0090963 |                       0.695   |             39 |                   0 |                   1 |                60 |
| confirmation_40000 | random_gate_bias | AND             |   3000 | 100 |               65 |        0.65 |      0.55254    |         0.73636  |               65 |   0.0043472 |                       0.825   |             65 |                   0 |                   0 |                35 |
| confirmation_40000 | random_gate_bias | OR              |    600 | 100 |               43 |        0.43 |      0.33733    |         0.52785  |               43 |   0.0082532 |                       0.71998 |             43 |                   0 |                   0 |                57 |
| confirmation_40000 | random_gate_bias | OR              |   3000 | 100 |               56 |        0.56 |      0.46228    |         0.65328  |               57 |   0.0053628 |                       0.78998 |             56 |                   1 |                   0 |                43 |
| confirmation_40000 | random_gate_bias | XOR             |    600 | 100 |               13 |        0.13 |      0.077572   |         0.2098   |               13 |   0.60316   |                       0.56566 |             13 |                   0 |                   0 |                87 |
| confirmation_40000 | random_gate_bias | XOR             |   3000 | 100 |               27 |        0.27 |      0.1927     |         0.36432  |               27 |   0.50601   |                       0.63438 |             27 |                   0 |                   0 |                73 |
| confirmation_40000 | standard         | AND             |    600 | 100 |               37 |        0.37 |      0.28182    |         0.46779  |               43 |   0.0087589 |                       0.715   |             37 |                   6 |                   0 |                57 |
| confirmation_40000 | standard         | AND             |   3000 | 100 |               49 |        0.49 |      0.39422    |         0.58652  |               50 |   0.0069657 |                       0.75    |             49 |                   1 |                   0 |                50 |
| confirmation_40000 | standard         | OR              |    600 | 100 |               29 |        0.29 |      0.21015    |         0.38539  |               32 |   0.010428  |                       0.66    |             28 |                   4 |                   1 |                67 |
| confirmation_40000 | standard         | OR              |   3000 | 100 |               39 |        0.39 |      0.30017    |         0.48797  |               41 |   0.008614  |                       0.705   |             39 |                   2 |                   0 |                59 |
| confirmation_40000 | standard         | XOR             |    600 | 100 |               30 |        0.3  |      0.21895    |         0.39585  |               30 |   0.48539   |                       0.64996 |             30 |                   0 |                   0 |                70 |
| confirmation_40000 | standard         | XOR             |   3000 | 100 |               40 |        0.4  |      0.3094     |         0.498    |               40 |   0.4159    |                       0.69969 |             40 |                   0 |                   0 |                60 |
| paired_30000       | projection       | AND             |    600 | 100 |               15 |        0.15 |      0.09306    |         0.23284  |               15 |   0.012623  |                       0.575   |             15 |                   0 |                   0 |                85 |
| paired_30000       | projection       | AND             |   3000 | 100 |               16 |        0.16 |      0.10095    |         0.2442   |               16 |   0.012284  |                       0.58    |             16 |                   0 |                   0 |                84 |
| paired_30000       | projection       | OR              |    600 | 100 |               25 |        0.25 |      0.17545    |         0.34304  |               25 |   0.011219  |                       0.625   |             25 |                   0 |                   0 |                75 |
| paired_30000       | projection       | OR              |   3000 | 100 |               25 |        0.25 |      0.17545    |         0.34304  |               25 |   0.01097   |                       0.625   |             25 |                   0 |                   0 |                75 |
| paired_30000       | projection       | XOR             |    600 | 100 |                0 |        0    |      3.4694e-18 |         0.036993 |                0 |   0.69315   |                       0.5     |              0 |                   0 |                   0 |               100 |
| paired_30000       | projection       | XOR             |   3000 | 100 |                0 |        0    |      3.4694e-18 |         0.036993 |                0 |   0.69315   |                       0.49988 |              0 |                   0 |                   0 |               100 |
| paired_30000       | random_gate_bias | AND             |    600 | 100 |               50 |        0.5  |      0.40383    |         0.59617  |               49 |   0.0073238 |                       0.745   |             49 |                   0 |                   1 |                50 |
| paired_30000       | random_gate_bias | AND             |   3000 | 100 |               70 |        0.7  |      0.60415    |         0.78105  |               70 |   0.0038868 |                       0.85    |             70 |                   0 |                   0 |                30 |
| paired_30000       | random_gate_bias | OR              |    600 | 100 |               48 |        0.48 |      0.38465    |         0.57683  |               46 |   0.0075331 |                       0.73    |             46 |                   0 |                   2 |                52 |
| paired_30000       | random_gate_bias | OR              |   3000 | 100 |               63 |        0.63 |      0.53221    |         0.71818  |               64 |   0.0046758 |                       0.82    |             63 |                   1 |                   0 |                36 |
| paired_30000       | random_gate_bias | XOR             |    600 | 100 |               17 |        0.17 |      0.10894    |         0.25548  |               17 |   0.57545   |                       0.58508 |             17 |                   0 |                   0 |                83 |
| paired_30000       | random_gate_bias | XOR             |   3000 | 100 |               22 |        0.22 |      0.15001    |         0.3107   |               22 |   0.54067   |                       0.61    |             22 |                   0 |                   0 |                78 |
| paired_30000       | standard         | AND             |    600 | 100 |               39 |        0.39 |      0.30017    |         0.48797  |               44 |   0.0088029 |                       0.72    |             39 |                   5 |                   0 |                56 |
| paired_30000       | standard         | AND             |   3000 | 100 |               49 |        0.49 |      0.39422    |         0.58652  |               50 |   0.0072603 |                       0.75    |             49 |                   1 |                   0 |                50 |
| paired_30000       | standard         | OR              |    600 | 100 |               36 |        0.36 |      0.27271    |         0.45765  |               36 |   0.0095283 |                       0.68    |             36 |                   0 |                   0 |                64 |
| paired_30000       | standard         | OR              |   3000 | 100 |               42 |        0.42 |      0.32798    |         0.51794  |               43 |   0.008143  |                       0.715   |             42 |                   1 |                   0 |                57 |
| paired_30000       | standard         | XOR             |    600 | 100 |               35 |        0.35 |      0.26364    |         0.44746  |               35 |   0.45078   |                       0.6748  |             35 |                   0 |                   0 |                65 |
| paired_30000       | standard         | XOR             |   3000 | 100 |               42 |        0.42 |      0.32798    |         0.51794  |               42 |   0.40204   |                       0.70969 |             42 |                   0 |                   0 |                58 |

## Paired comparisons

Positive difference means projection is better. Rescued/lost use matched seeds.
Holm primary p-values adjust the six family/comparator tests within each cohort at 3000 steps; 600-step values are secondary.

| cohort             | target_family   |   step | comparator       |   n |   projection_successes |   comparator_successes |   difference |   rescued |   lost |   exact_two_sided_p |   holm_primary_p |
|:-------------------|:----------------|-------:|:-----------------|----:|-----------------------:|-----------------------:|-------------:|----------:|-------:|--------------------:|-----------------:|
| confirmation_40000 | AND             |    600 | standard         | 100 |                     23 |                     37 |        -0.14 |        10 |     24 |          0.024307   |     nan          |
| confirmation_40000 | AND             |    600 | random_gate_bias | 100 |                     23 |                     40 |        -0.17 |        14 |     31 |          0.016094   |     nan          |
| confirmation_40000 | AND             |   3000 | standard         | 100 |                     24 |                     49 |        -0.25 |         8 |     33 |          0.00011222 |       0.00022444 |
| confirmation_40000 | AND             |   3000 | random_gate_bias | 100 |                     24 |                     65 |        -0.41 |         7 |     48 |          1.3088e-08 |       6.5438e-08 |
| confirmation_40000 | OR              |    600 | standard         | 100 |                     19 |                     29 |        -0.1  |        11 |     21 |          0.11018    |     nan          |
| confirmation_40000 | OR              |    600 | random_gate_bias | 100 |                     19 |                     43 |        -0.24 |        13 |     37 |          0.00093622 |     nan          |
| confirmation_40000 | OR              |   3000 | standard         | 100 |                     19 |                     39 |        -0.2  |        10 |     30 |          0.0022214  |       0.0022214  |
| confirmation_40000 | OR              |   3000 | random_gate_bias | 100 |                     19 |                     56 |        -0.37 |        12 |     49 |          1.9699e-06 |       5.9096e-06 |
| confirmation_40000 | XOR             |    600 | standard         | 100 |                      0 |                     30 |        -0.3  |         0 |     30 |          1.8626e-09 |     nan          |
| confirmation_40000 | XOR             |    600 | random_gate_bias | 100 |                      0 |                     13 |        -0.13 |         0 |     13 |          0.00024414 |     nan          |
| confirmation_40000 | XOR             |   3000 | standard         | 100 |                      0 |                     40 |        -0.4  |         0 |     40 |          1.819e-12  |       1.0914e-11 |
| confirmation_40000 | XOR             |   3000 | random_gate_bias | 100 |                      0 |                     27 |        -0.27 |         0 |     27 |          1.4901e-08 |       6.5438e-08 |
| paired_30000       | AND             |    600 | standard         | 100 |                     15 |                     39 |        -0.24 |         8 |     32 |          0.00018217 |     nan          |
| paired_30000       | AND             |    600 | random_gate_bias | 100 |                     15 |                     50 |        -0.35 |         8 |     43 |          6.8671e-07 |     nan          |
| paired_30000       | AND             |   3000 | standard         | 100 |                     16 |                     49 |        -0.33 |         7 |     40 |          1.0709e-06 |       2.1418e-06 |
| paired_30000       | AND             |   3000 | random_gate_bias | 100 |                     16 |                     70 |        -0.54 |         5 |     59 |          9.0028e-13 |       4.5014e-12 |
| paired_30000       | OR              |    600 | standard         | 100 |                     25 |                     36 |        -0.11 |        13 |     24 |          0.098872   |     nan          |
| paired_30000       | OR              |    600 | random_gate_bias | 100 |                     25 |                     48 |        -0.23 |        12 |     35 |          0.0010885  |     nan          |
| paired_30000       | OR              |   3000 | standard         | 100 |                     25 |                     42 |        -0.17 |        12 |     29 |          0.011508   |       0.011508   |
| paired_30000       | OR              |   3000 | random_gate_bias | 100 |                     25 |                     63 |        -0.38 |         8 |     46 |          1.3843e-07 |       5.5373e-07 |
| paired_30000       | XOR             |    600 | standard         | 100 |                      0 |                     35 |        -0.35 |         0 |     35 |          5.8208e-11 |     nan          |
| paired_30000       | XOR             |    600 | random_gate_bias | 100 |                      0 |                     17 |        -0.17 |         0 |     17 |          1.5259e-05 |     nan          |
| paired_30000       | XOR             |   3000 | standard         | 100 |                      0 |                     42 |        -0.42 |         0 |     42 |          4.5475e-13 |       2.7285e-12 |
| paired_30000       | XOR             |   3000 | random_gate_bias | 100 |                      0 |                     22 |        -0.22 |         0 |     22 |          4.7684e-07 |       1.4305e-06 |

## Initial activation and confidence measurements

| cohort             | arm              |   layer |   n |   median_activation_variance |   mean_activation_variance |   mean_gate_entropy |   mean_top_probability |
|:-------------------|:-----------------|--------:|----:|-----------------------------:|---------------------------:|--------------------:|-----------------------:|
| confirmation_40000 | projection       |       1 | 100 |                   0.15375    |                 0.15361    |              1.0518 |                0.79716 |
| confirmation_40000 | projection       |       2 | 100 |                   0.095034   |                 0.095264   |              1.0415 |                0.79966 |
| confirmation_40000 | projection       |       3 | 100 |                   0.058232   |                 0.058345   |              1.0572 |                0.79586 |
| confirmation_40000 | random_gate_bias |       1 | 100 |                   0.12009    |                 0.11249    |              1.0518 |                0.79716 |
| confirmation_40000 | random_gate_bias |       2 | 100 |                   0.048677   |                 0.048226   |              1.0415 |                0.79966 |
| confirmation_40000 | random_gate_bias |       3 | 100 |                   0.020397   |                 0.019776   |              1.0572 |                0.79586 |
| confirmation_40000 | standard         |       1 | 100 |                   0.012554   |                 0.014021   |              2.35   |                0.24713 |
| confirmation_40000 | standard         |       2 | 100 |                   0.00045659 |                 0.00064783 |              2.358  |                0.2449  |
| confirmation_40000 | standard         |       3 | 100 |                   6.2342e-06 |                 2.0449e-05 |              2.3554 |                0.23827 |
| paired_30000       | projection       |       1 | 100 |                   0.15461    |                 0.15457    |              1.0431 |                0.79928 |
| paired_30000       | projection       |       2 | 100 |                   0.09508    |                 0.094876   |              1.053  |                0.79686 |
| paired_30000       | projection       |       3 | 100 |                   0.059594   |                 0.059202   |              1.0361 |                0.80104 |
| paired_30000       | random_gate_bias |       1 | 100 |                   0.12068    |                 0.11548    |              1.0431 |                0.79928 |
| paired_30000       | random_gate_bias |       2 | 100 |                   0.050117   |                 0.048842   |              1.053  |                0.79686 |
| paired_30000       | random_gate_bias |       3 | 100 |                   0.022151   |                 0.021001   |              1.0361 |                0.80104 |
| paired_30000       | standard         |       1 | 100 |                   0.012436   |                 0.013243   |              2.3601 |                0.24057 |
| paired_30000       | standard         |       2 | 100 |                   0.00034262 |                 0.00052494 |              2.3637 |                0.24254 |
| paired_30000       | standard         |       3 | 100 |                   6.1199e-06 |                 1.9118e-05 |              2.3698 |                0.24502 |

Variance is a sensitivity diagnostic, not mutual information or target relevance.

## Confidence-matching checks

| cohort             |   gates_checked |   maximum_entropy_difference |   maximum_top_probability_difference | passed   |
|:-------------------|----------------:|-----------------------------:|-------------------------------------:|:---------|
| confirmation_40000 |            2100 |                   6.6613e-16 |                           3.3307e-16 | True     |
| paired_30000       |            2100 |                   6.6613e-16 |                           3.3307e-16 | True     |

Projection transmits a selected input at each node; it does not preserve every original bit.
The intervention changes initial preferred functions and gradients together. It is not an isolated test of gradient magnitude.
