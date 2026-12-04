| Method | phase | MaxVio | drop @1.0 | drop @1.25 | drop @1.5 | LM loss |
|---|---|---|---|---|---|---|
| No balancing | balanced | 2.07 | 40.8% | 32.8% | 26.8% | 4.454 |
| No balancing | math-heavy | 2.21 | 44.7% | 36.5% | 30.1% | 4.926 |
| No balancing | code-heavy | 2.14 | 46.0% | 37.0% | 30.0% | 3.337 |
| Aux loss α=0.01 | balanced | 0.25 | 6.7% | 0.6% | 0.0% | 4.449 |
| Aux loss α=0.01 | math-heavy | 0.95 | 19.8% | 10.6% | 6.1% | 4.927 |
| Aux loss α=0.01 | code-heavy | 1.33 | 30.6% | 22.0% | 14.6% | 3.338 |
| Aux loss α=0.1 | balanced | 0.15 | 3.8% | 0.0% | 0.0% | 4.461 |
| Aux loss α=0.1 | math-heavy | 0.50 | 10.4% | 3.6% | 1.4% | 4.933 |
| Aux loss α=0.1 | code-heavy | 0.64 | 17.1% | 7.9% | 3.1% | 3.347 |
| Aux loss per-seq α=0.01 | balanced | 0.15 | 3.9% | 0.0% | 0.0% | 4.460 |
| Aux loss per-seq α=0.01 | math-heavy | 0.25 | 5.8% | 0.6% | 0.1% | 4.929 |
| Aux loss per-seq α=0.01 | code-heavy | 0.26 | 6.9% | 0.8% | 0.1% | 3.354 |
| Loss-free sign u=0.001 | balanced | 0.23 | 5.8% | 0.4% | 0.0% | 4.459 |
| Loss-free sign u=0.001 | math-heavy | 0.79 | 17.5% | 9.3% | 5.1% | 4.937 |
| Loss-free sign u=0.001 | code-heavy | 1.34 | 31.5% | 22.0% | 14.7% | 3.344 |
| Loss-free prop u=0.001 | balanced | 0.22 | 5.7% | 0.3% | 0.0% | 4.454 |
| Loss-free prop u=0.001 | math-heavy | 0.89 | 18.3% | 10.1% | 5.7% | 4.931 |
| Loss-free prop u=0.001 | code-heavy | 1.32 | 32.5% | 22.7% | 14.5% | 3.340 |
| Loss-free sign + adapting at inference (u=0.01) | balanced | 0.27 | 6.9% | 0.8% | 0.0% | 4.459 |
| Loss-free sign + adapting at inference (u=0.01) | math-heavy | 0.50 | 10.1% | 3.8% | 1.9% | 4.953 |
| Loss-free sign + adapting at inference (u=0.01) | code-heavy | 0.92 | 19.6% | 11.4% | 6.5% | 3.391 |
