## Summary

| run | final eval loss | vs first | bits/byte | tokens | sim time (s) | goodput vs first | goodput vs ideal DDP | comm-blocked | bytes sent | dropped | staleness mean/max | crashes | real time (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| diloco-bandwidth_gbps25 | - | - | - | 2.988B | 855 | 1.000 | 0.982 | 1.8% | 67.6 GB | 0 | 0.00/0 | 0 | - |
| diloco-bandwidth_gbps10 | - | - | - | 2.988B | 871 | 0.981 | 0.964 | 3.6% | 67.6 GB | 0 | 0.00/0 | 0 | - |
| diloco-bandwidth_gbps2.5 | - | - | - | 2.988B | 953 | 0.898 | 0.882 | 11.8% | 67.6 GB | 0 | 0.00/0 | 0 | - |
| diloco-bandwidth_gbps1 | - | - | - | 2.988B | 1,115 | 0.767 | 0.753 | 24.7% | 67.6 GB | 0 | 0.00/0 | 0 | - |
| diloco-bandwidth_gbps0.25 | - | - | - | 2.988B | 1,926 | 0.444 | 0.436 | 56.4% | 67.6 GB | 0 | 0.00/0 | 0 | - |
| streaming-bandwidth_gbps25 | - | - | - | 2.988B | 840 | 1.018 | 1.000 | 0.0% | 67.2 GB | 0 | 1.00/1 | 0 | - |
| streaming-bandwidth_gbps10 | - | - | - | 2.988B | 851 | 1.005 | 0.987 | 1.3% | 67.2 GB | 0 | 1.00/1 | 0 | - |
| streaming-bandwidth_gbps2.5 | - | - | - | 2.988B | 932 | 0.918 | 0.902 | 9.8% | 67.2 GB | 0 | 1.00/1 | 0 | - |
| streaming-bandwidth_gbps1 | - | - | - | 2.988B | 1,093 | 0.782 | 0.769 | 23.1% | 67.2 GB | 0 | 1.00/1 | 0 | - |
| streaming-bandwidth_gbps0.25 | - | - | - | 2.988B | 1,899 | 0.450 | 0.442 | 55.8% | 67.2 GB | 0 | 1.00/1 | 0 | - |
| streaming_int4-bandwidth_gbps25 | - | - | - | 2.988B | 840 | 1.018 | 1.000 | 0.0% | 8.7 GB | 0 | 1.00/1 | 0 | - |
| streaming_int4-bandwidth_gbps10 | - | - | - | 2.988B | 840 | 1.018 | 1.000 | 0.0% | 8.7 GB | 0 | 1.00/1 | 0 | - |
| streaming_int4-bandwidth_gbps2.5 | - | - | - | 2.988B | 841 | 1.017 | 0.998 | 0.2% | 8.7 GB | 0 | 1.00/1 | 0 | - |
| streaming_int4-bandwidth_gbps1 | - | - | - | 2.988B | 859 | 0.996 | 0.978 | 2.2% | 8.7 GB | 0 | 1.00/1 | 0 | - |
| streaming_int4-bandwidth_gbps0.25 | - | - | - | 2.988B | 963 | 0.888 | 0.873 | 12.7% | 8.7 GB | 0 | 1.00/1 | 0 | - |

## Eval loss by step

(no training runs)

## Communication

| run | sends | bytes/send | transfer p50 / p95 / max (s) | stalled | busiest link (utilization) | speedup vs DDP over the same WAN |
|---|---|---|---|---|---|---|
| diloco-bandwidth_gbps25 | 114 | 593.0 MB | 0.267 / 0.269 / 0.271 | 0 | 0>1 (1.3%) | 2.64x |
| diloco-bandwidth_gbps10 | 114 | 593.0 MB | 0.551 / 0.554 / 0.556 | 0 | 0>1 (3.1%) | 3.53x |
| diloco-bandwidth_gbps2.5 | 114 | 593.0 MB | 1.974 / 1.977 / 1.979 | 0 | 0>1 (11.4%) | 7.48x |
| diloco-bandwidth_gbps1 | 114 | 593.0 MB | 4.821 / 4.824 / 4.826 | 0 | 0>1 (24.3%) | 13.67x |
| diloco-bandwidth_gbps0.25 | 114 | 593.0 MB | 19.054 / 19.057 / 19.059 | 0 | 0>1 (56.2%) | 28.97x |
| streaming-bandwidth_gbps25 | 454 | 148.0 MB | 0.113 / 0.142 / 0.146 | 0 | 0>1 (1.3%) | 2.69x |
| streaming-bandwidth_gbps10 | 454 | 148.0 MB | 0.161 / 0.237 / 0.240 | 0 | 0>1 (3.2%) | 3.61x |
| streaming-bandwidth_gbps2.5 | 454 | 148.0 MB | 0.399 / 0.710 / 0.714 | 0 | 0>1 (11.5%) | 7.65x |
| streaming-bandwidth_gbps1 | 454 | 148.0 MB | 0.874 / 1.658 / 1.662 | 0 | 0>1 (24.6%) | 13.95x |
| streaming-bandwidth_gbps0.25 | 454 | 148.0 MB | 3.253 / 6.396 / 6.400 | 0 | 0>1 (56.6%) | 29.38x |
| streaming_int4-bandwidth_gbps25 | 454 | 19.1 MB | 0.084 / 0.087 / 0.091 | 0 | 0>1 (0.2%) | 2.69x |
| streaming_int4-bandwidth_gbps10 | 454 | 19.1 MB | 0.092 / 0.099 / 0.103 | 0 | 0>1 (0.4%) | 3.66x |
| streaming_int4-bandwidth_gbps2.5 | 454 | 19.1 MB | 0.122 / 0.160 / 0.164 | 0 | 0>1 (1.6%) | 8.47x |
| streaming_int4-bandwidth_gbps1 | 454 | 19.1 MB | 0.184 / 0.282 / 0.286 | 0 | 0>1 (4.0%) | 17.75x |
| streaming_int4-bandwidth_gbps0.25 | 454 | 19.1 MB | 0.490 / 0.893 / 0.897 | 0 | 0>1 (14.4%) | 57.97x |

## Faults

(no faults)
