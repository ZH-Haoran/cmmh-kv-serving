outputs identical to the GPU condition: True 
all CMM-H turns fully host hits: True

TTFT ms, median [min-max] over repeats (server-side, streamed first token)

| n | m | gpu | ddr_ref | warm | warm_notouch | cold | cold_notouch | recompute_ref | KV GiB | cold load GB/s (touch / no touch) |
|---|---|---|---|---|---|---|---|---|---|---|
| 32768 | 1024 | 65 [64-66] | 73 [73-75] | 118 [118-125] | 120 [105-127] | 551 [550-556] | 5071 [5053-5079] | 1563 [1558-1574] | 1.00 | 2.01 / 0.21 |
| 131072 | 1024 | 123 [122-123] | 174 [174-177] | 220 [217-226] | 202 [201-202] | 2201 [2160-2225] | 20110 [20085-20116] | 8302 [8286-8302] | 4.00 | 1.99 / 0.21 |
