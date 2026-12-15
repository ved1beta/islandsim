## Summary

| run | final eval loss | vs first | bits/byte | tokens | sim time (s) | goodput vs first | goodput vs ideal DDP | comm-blocked | bytes sent | dropped | staleness mean/max | crashes | real time (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ddp | - | - | - | 2.988B | 840 | 1.000 | 1.000 | 0.0% | 0.0 GB | 0 | - | 0 | - |
| diloco_ideal | - | - | - | 2.988B | 840 | 1.000 | 1.000 | 0.0% | 811.3 GB | 0 | 0.00/0 | 0 | - |
| diloco_25g | - | - | - | 2.988B | 855 | 0.982 | 0.982 | 1.8% | 67.6 GB | 0 | 0.00/0 | 0 | - |
| streaming_25g | - | - | - | 2.988B | 840 | 1.000 | 1.000 | 0.0% | 67.2 GB | 0 | 1.00/1 | 0 | - |
| streaming_25g_int4 | - | - | - | 2.988B | 840 | 1.000 | 1.000 | 0.0% | 8.7 GB | 0 | 1.00/1 | 0 | - |
| internet_mesh | - | - | - | 2.988B | 1,062 | 0.791 | 0.791 | 20.5% | 39.1 GB | 0 | 0.00/0 | 0 | - |
| internet_star | - | - | - | 2.988B | 1,068 | 0.786 | 0.786 | 21.1% | 39.1 GB | 0 | 0.00/0 | 0 | - |
| internet_ring | - | - | - | 2.988B | 1,321 | 0.636 | 0.636 | 36.2% | 39.1 GB | 0 | 0.00/0 | 0 | - |
| internet_butterfly | - | - | - | 2.988B | 1,006 | 0.835 | 0.835 | 16.0% | 39.1 GB | 0 | 0.00/0 | 0 | - |
| internet_H50_fp32 | - | - | - | 2.988B | 5,498 | 0.153 | 0.153 | 84.7% | 811.3 GB | 0 | 0.00/0 | 0 | - |
| straggler_sync | - | - | - | 2.988B | 2,100 | 0.400 | 0.400 | 45.0% | 811.3 GB | 0 | 0.00/0 | 0 | - |
| straggler_droplate_5s | - | - | - | 2.743B | 1,410 | 0.596 | 0.596 | 30.3% | 743.7 GB | 342 | 0.00/0 | 0 | - |
| straggler_tokw_late | - | - | - | 2.743B | 1,410 | 0.596 | 0.596 | 30.3% | 743.7 GB | 114 | 193.42/1900 | 0 | - |
| churn | - | - | - | 2.842B | 905 | 0.928 | 0.928 | 6.6% | 725.9 GB | 0 | 0.00/0 | 4 | - |

## Eval loss by step

(no training runs)

## Communication

| run | sends | bytes/send | transfer p50 / p95 / max (s) | stalled | busiest link (utilization) | speedup vs DDP over the same WAN |
|---|---|---|---|---|---|---|
| ddp | 0 | 0.0 MB | - / - / - | 0 | - | - |
| diloco_ideal | 456 | 1779.1 MB | 0.000 / 0.000 / 0.000 | 0 | 0>1 (0.0%) | 1.00x |
| diloco_25g | 114 | 593.0 MB | 0.267 / 0.269 / 0.271 | 0 | 0>1 (1.3%) | 2.64x |
| streaming_25g | 454 | 148.0 MB | 0.113 / 0.142 / 0.146 | 0 | 0>1 (1.3%) | 2.69x |
| streaming_25g_int4 | 454 | 19.1 MB | 0.084 / 0.087 / 0.091 | 0 | 0>1 (0.2%) | 2.69x |
| internet_mesh | 44 | 889.6 MB | 7.988 / 20.205 / 34.169 | 1 | 0>3 (20.8%) | 176.36x |
| internet_star | 44 | 889.6 MB | 16.185 / 24.149 / 24.413 | 0 | 0>3 (20.7%) | 175.38x |
| internet_ring | 44 | 889.6 MB | 22.762 / 53.419 / 67.434 | 3 | 3>0 (25.1%) | 141.86x |
| internet_butterfly | 44 | 889.6 MB | 11.135 / 14.236 / 38.747 | 3 | 2>3 (8.7%) | 186.31x |
| internet_H50_fp32 | 456 | 1779.1 MB | 15.895 / 40.277 / 70.534 | 15 | 0>3 (83.2%) | 34.07x |
| straggler_sync | 456 | 1779.1 MB | 0.501 / 0.504 / 0.509 | 0 | 0>1 (2.6%) | 1.81x |
| straggler_droplate_5s | 418 | 1779.1 MB | 0.501 / 0.504 / 0.508 | 0 | 0>1 (3.8%) | 2.70x |
| straggler_tokw_late | 418 | 1779.1 MB | 0.501 / 0.504 / 0.508 | 0 | 0>1 (3.8%) | 2.70x |
| churn | 432 | 1680.3 MB | 0.501 / 0.504 / 0.508 | 0 | 0>1 (6.0%) | 4.20x |

## Faults

| run | island | crash at (s) | down (s) | waiting for donor + state transfer (s) | resumed at step | donor |
|---|---|---|---|---|---|---|
| churn | 3 | 78.1 | 44.2 | 1.99 | 779 | 0 |
| churn | 3 | 316.1 | 44.2 | 1.99 | 2279 | 1 |
| churn | 3 | 554.2 | 44.2 | 1.99 | 3779 | 0 |
| churn | 3 | 792.3 | 44.2 | 2.00 | 5279 | 0 |
