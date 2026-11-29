# M2 Part 2：最小 M2（CMM-H 读写干扰，trace 驱动）

状态：完成（11-29 06:36）。a（检查）、b、c2、d0.5 各一次，N = 20。

## 背景
- 规范见用户的修订方案（11-29 00:3x）：Part 1 诊断（`../20261129_m2diag_39b1bef_janux-cmmh-node2/`）之后，只跑最小 M2。
- 用户决定（11-29 00:45）：不追期中的 8 GB/s，只要求本次数据自洽。所有配置在同一次填充、同一设备状态下连续运行，只比较配置之间的相对差别；绝对带宽不可与期中比较。
- 机器：janux（gnr3），CMM-H = NUMA node 2（`numactl.txt`）；每个 run 的 host、`git describe --dirty` 和参数在 `meta.json`。

## 做法
### 内存布局（node 2，共 428 GiB，不到容量 880 GiB 的 50%）
| 区域 | 大小 | 用途 |
|---|---|---|
| reset probe 区 | 24 GiB | 24 个 1 GiB slot，每个只读一次（run 前的 reset 校验） |
| drain probe 池 | 150 GiB | drain / write test 的冷 probe，1 GiB 一次，按顺序不重复读（读完会回绕，见偏差） |
| KV arena | 150 GiB | session KV 区（N = 20 时平均 ~79 GiB） |
| stream 区 | 40 GiB | reset 冲刷读 |
| log 区 | 64 GiB | 所有写（KV delta / state / flush），也被 reset 冲刷读 |

### 流程
1. 填充全部区域（NT store）。
2. drain：以填充结束为 t=0，每 20 s 读一个 1 GiB 从未读过的 probe 池区域；无趋势判据（≥ 15 min；最近 3 次相差 ≤ 10%，且与 5 min 前的 3 次均值相差 ≤ 10%）。
3. 32 GiB write test：写入 log 区后同样 probe，直到回到 drain 稳定值 ±10%（同一判据，观察下限 5 min）；恢复时间作为每个 run 的 reset 等待。
4. 每个 run：等待恢复时间 → 冲刷读 stream + log 共 104 GiB → 读一个从未读过的 reset probe slot，须在稳定值 ±10% 内（最多 5 次，失败即停止）→ warm-up（每个槽位至少 resume 一次，上限 5 min）→ 测量 12 min。
5. Session 模型、读写路径、配置定义同 `../20261128_m2v2_39b1bef_janux-cmmh-node2/README.md`（TPOT 20 ms，T_keep 5 s，读池 32 线程，最多 4 个 resume 同时服务，写池 4 线程，d 的 DDR 上限 16 GiB）。

### 负载选择
- B_max = Part 1 中 32 线程的 8 GiB 冷读 = 0.88 GB/s（用户指定：与 M2 读路径同线程数）。
- 按 trace 估算每个 session 的 offered 读负载 ≈ 26.4 MB/s（平均 KV 3.93 GiB / 两次 evict 平均间隔 160 s），N = 0.6 × 0.88 GB/s / 26.4 MB/s ≈ 20。
- 先用 config a、N = 20 跑 5 min 检查 queue_ms ≈ 0，再跑 b、c2、d0.5。

## 结果

### Step 0（`probes.csv`，`meta.json`）
| 项目 | 结果 |
|---|---|
| 填充 428 GiB | 01:17–01:43，0.25–0.32 GB/s（比前几次慢，设备已被反复整机写入） |
| drain | t = 2180 s 进入稳定带，t = 2500 s 满足判据；稳定冷读 **2.05 GB/s**（1 GiB，从未读过） |
| 32 GiB write test | 写入 0.54 GB/s；**2060 s** 后回到 2.05 ± 10%（2400 s 满足判据）→ 每个 run 的 reset 等待 2060 s |
| reset 校验 | 4 个 run 全部通过：2.13 / 2.15 / 2.17 / 2.05 GB/s（c2 第一次 1.68 GB/s 不合格，30 s 后重新冲刷、换新 slot 再测通过） |

### 测量（N = 20，单次，`summary_matrix.md`，`summary.csv`）
| config | resumes | service p50 ms | service p99 ms | queue+service p50 / p99 ms | read GB/s | device write GB/s | 写入 GiB | unflushed-read GiB | DDR 峰值 GiB | 冷 resume 比例* |
|---|---|---|---|---|---|---|---|---|---|---|
| a（检查，5 min） | 49 | 326 | 2254 | 326 / 2254 | 0.99 | 0 | 0 | 0 | 0 | 0.16 |
| b | 107 | 445 | 23134 | 445 / 23134 | 0.66 | 0.085 | 56.9 | 0 | 0 | 0.40 |
| c2 | 106 | 753 | 27083 | 753 / 27083 | 0.67 | 0.098 | 65.8 | 0 | 0 | 0.51 |
| d0.5 | 108 | 328 | 10261 | 328 / 10261 | 0.67 | 0.085（全部为 flush） | 57.0 | 19.9 | 10.1 | 0.32 |

\* 单次 resume 有效读带宽 < 5 GB/s 的比例（其余基本命中设备 DRAM 缓存，~25 GB/s）。

- queue_ms 在所有 run 中都 < 1 ms：C = 4 的服务上限从未成为瓶颈，延迟全部来自读服务本身。
- 写的影响主要在尾部：b 的 service p99 是 23 s。服务期间的写带宽均值：b 0.071、c2 0.078、d0.5 0.001 GB/s（d 的 flush 只在没有 resume 服务时进行）。
- 冷 resume 比例随写入增加（d0.5 0.32 → b 0.40 → c2 0.51）：写入占用设备缓存，把其他 session 的 KV 挤出去，更多 resume 落到 NAND。

### 比较（单次 run，相差 < 10% 视为噪声；期中重复测量的波动约 6%）
| 比较 | service p50 | service p99 | 说明 |
|---|---|---|---|
| c2 vs b（state 写入的代价） | +69% | +17% | state 只多写 16% 的字节（65.8 vs 56.9 GiB），但中位数明显变差；两者都超过 10% |
| d0.5 vs b（延迟到空闲时 flush） | −26% | −56% | 写入总量相同（57.0 vs 56.9 GiB），只改了时机；代价是 DDR 峰值 10.1 GiB、19.9 GiB 读取时尚未 flush |
| b vs a | +36% | +926% | 仅作参考：a 只测 5 min、warm-up 上限 10 min，测量窗口不同，不可严格比较 |

![p99 vs write](m2_p99_vs_write.png)

### 结论（在本次设备状态下）
- 在同样的读负载下，把 GDN state 也写到 CMM-H（c2）比只写 KV delta（b）更差，p50 +69%、p99 +17%：state 写入的代价大于其字节占比，支持"state 不放 CMM-H"。
- 写入总量不变、只把 KV delta 推迟到没有 resume 服务时写（d0.5），resume p99 降低 56%、p50 降低 26%：写入时机本身就很重要。
- 以上均为单次 run；c2 vs b 的 p99（+17%）离 10% 噪声线不远，需重复确认。

## 与规范的偏差
1. 测量时长 12 min（规范 15 min）、warm-up 上限 5 min：Step 0 的 reset 等待达 2060 s，按 15 min 排不进 07:00 之前。
2. drain / write test 的 probe 间隔 20 s（规范 10 s），以便 150 GiB 的从未读过的 probe 池覆盖整个 drain 与 write test。
3. drain 用了 125 个 probe，write test 期间 probe 池回绕（02:34），之后的 write test probe 重读至少 150 GiB 之前读过的区域。Part 1 表明读过的数据可能比从未读过的读得快，所以 write test 后半段的恢复判断可能偏乐观。
4. 0.9 负载的可选 run（b、c2）因时间不够未跑。
5. config a 只作为负载检查跑了 5 min（warm-up 上限 10 min），没有按完整的 12 min 跑，所以 a 和其他配置的比较只能作参考。
6. 所有 run 的 warm-up 都到了上限（还有 5–7 个槽位没 resume 过）：trace 里两次 evict 的间隔是长尾分布，5–10 min 内不是每个 session 都会被 evict。
7. B_max 取 Part 1 的 0.88 GB/s，但本次填充后 drain 测得的稳定冷读（1 GiB，从未读过）是 2.05 GB/s；两者测的都是从未读过的数据，差别来自 chunk 大小（8 GiB vs 1 GiB）或设备状态随时间的变化，未查明。所以 "L = 0.6" 是相对 0.88 GB/s 而言，按 2.05 GB/s 算约为 0.26。
