
#### n = 32768 tokens (128 MiB per layer, K+V)

| layout | method | ms median [min-max] | GB/s | vs contiguous |
|---|---|---|---|---|
| contiguous | contiguous | 2.45 [2.44-2.45] | 54.9 | 1.00 |
| page_first | sglang_jit (block_quota=2) | 2.59 [2.58-2.61] | 51.8 | 0.94 |
| page_first | sglang_jit (block_quota=8) | 2.63 [2.63-2.64] | 51.0 | 0.93 |
| page_first | sglang_jit (block_quota=32) | 2.63 [2.63-2.63] | 51.1 | 0.93 |
| page_first | sglang_jit (block_quota=132) | 2.63 [2.63-2.63] | 51.1 | 0.93 |
| page_first | memcpy_loop (seg=2048B) | 161.72 [161.65-161.82] | 0.8 | 0.02 |
| page_first | memcpy2d (seg=2048B) | 2.42 [2.42-2.43] | 55.4 | 1.01 |
| page_first_direct | sglang_direct | 3.03 [3.02-3.04] | 44.3 | 0.81 |
| page_first_direct | memcpy_loop (seg=131072B) | 4.95 [4.95-4.97] | 27.1 | 0.49 |

#### n = 131072 tokens (512 MiB per layer, K+V)

| layout | method | ms median [min-max] | GB/s | vs contiguous |
|---|---|---|---|---|
| contiguous | contiguous | 9.85 [9.84-9.87] | 54.5 | 1.00 |
| page_first | sglang_jit (block_quota=2) | 10.29 [10.26-10.31] | 52.2 | 0.96 |
| page_first | sglang_jit (block_quota=8) | 10.45 [10.45-10.46] | 51.4 | 0.94 |
| page_first | sglang_jit (block_quota=32) | 10.45 [10.45-10.46] | 51.4 | 0.94 |
| page_first | sglang_jit (block_quota=132) | 10.45 [10.45-10.82] | 51.4 | 0.94 |
| page_first | memcpy_loop (seg=2048B) | 734.55 [733.92-735.04] | 0.7 | 0.01 |
| page_first | memcpy2d (seg=2048B) | 9.60 [9.60-9.60] | 55.9 | 1.03 |
| page_first_direct | sglang_direct | 12.01 [11.50-12.03] | 44.7 | 0.82 |
| page_first_direct | memcpy_loop (seg=131072B) | 19.82 [19.81-19.84] | 27.1 | 0.50 |
