## L = 0.6 (N = 20)

| config | service p50 ms | service p99 ms | queue+service p50 ms | queue+service p99 ms | read GB/s | write GB/s | forced GiB | unflushed-read GiB | DDR peak GiB |
|---|---|---|---|---|---|---|---|---|---|
| a | 326 | 2254 | 326 | 2254 | 0.99 | 0.000 | 0.0 | 0.0 | 0.0 |
| b | 445 | 23134 | 445 | 23134 | 0.66 | 0.085 | 0.0 | 0.0 | 0.0 |
| c2 | 753 | 27083 | 753 | 27083 | 0.67 | 0.098 | 0.0 | 0.0 | 0.0 |
| d0.5 | 328 | 10261 | 328 | 10261 | 0.67 | 0.085 | 0.0 | 19.9 | 10.1 |

- b vs a, service p50: +36%
- b vs a, service p99: +926%
- b vs a, queue+service p99: +926%
- c2 vs b, service p50: +69%
- c2 vs b, service p99: +17%
- c2 vs b, queue+service p99: +17%
- d0.5 vs b, service p50: -26%
- d0.5 vs b, service p99: -56%
- d0.5 vs b, queue+service p99: -56%

