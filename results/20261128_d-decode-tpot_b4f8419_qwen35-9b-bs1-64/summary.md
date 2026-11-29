
KV capacity 734117 tokens

| context \ batch | 1 | 4 | 16 | 64 |
|---|---|---|---|---|
| 8192 | 9.8 [9.7-9.8] | 10.6 [10.5-10.6] | 13.7 [13.7-13.8] | 24.4 [24.0-25.0] |
| 32768 | 10.2 [10.2-10.3] | 12.4 [12.4-12.4] | 23.8 [23.0-24.5] | does not fit |
| 131072 | 12.1 [12.1-12.2] | 22.7 [22.6-23.0] | does not fit | does not fit |

checks: min_cached_tokens/context = 1.0
min completion tokens: 256 ; ITL samples min: 255
