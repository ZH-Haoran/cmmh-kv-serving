Fraction of sampled 4 KiB blocks of the warmed range that hit the device cache

| X GiB | read 0 GiB | read 8 GiB | read 16 GiB | read 32 GiB | read 64 GiB | write 8 GiB | write 16 GiB | write 32 GiB | idle 60 s | idle 300 s | warm GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 1.000 | 0.999 | 0.999 | 0.999 | 0.055 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 2.21 |
| 16 | 0.999 | 0.999 | 0.999 | 0.999 | 0.023 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 2.21 |
| 24 | 1.000 | 1.000 | 1.000 | 0.990 | 0.009 | 0.999 | 0.999 | 0.996 | 0.999 | 0.999 | 2.21 |
| 32 | 0.999 | 1.000 | 0.999 | 0.971 | 0.002 | 0.999 | 0.999 | 0.954 | 0.999 | 0.999 | 2.21 |

Total bytes read after the warm (X + read Y) at which retention drops below 0.5:
- X = 8: kept through Y = 32 GiB (X + Y = 40), lost by Y = 64 GiB
- X = 16: kept through Y = 32 GiB (X + Y = 48), lost by Y = 64 GiB
- X = 24: kept through Y = 32 GiB (X + Y = 56), lost by Y = 64 GiB
- X = 32: kept through Y = 32 GiB (X + Y = 64), lost by Y = 64 GiB

calibration 0: hit p50 0.30 us, miss p50 47.8 us, threshold 3.79 us, cold-region miss fraction 0.739, warm-region hit fraction 0.9996
calibration 1: hit p50 0.30 us, miss p50 47.6 us, threshold 3.76 us, cold-region miss fraction 0.740, warm-region hit fraction 0.9995
