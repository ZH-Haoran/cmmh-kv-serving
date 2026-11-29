# M2 v2: CMM-H 读写干扰（trace 驱动的 session 模型）

状态：**停在 Step 0 之后，被取代。** 冷读 2.11 GB/s 远低于预期，校准前改为先诊断（`../20261129_m2diag_39b1bef_janux-cmmh-node2/`），之后按用户的修订方案只跑最小 M2（`../20261129_m2min_39b1bef_janux-cmmh-node2/`）。本目录的 Step 1 / Step 2 未执行；第一个校准 run 在 reset 等待中，daemon 被一次误操作的冒烟测试挤占内存后由 OOM 杀掉（推断，无内核日志权限确认），没有产生 run 数据。

## 结果

### Step 0（`probes.csv`，`meta.json`）
| 项目 | 结果 |
|---|---|
| 填充 868 GiB | 23:00–23:37（arena 700 GiB 0.39 GB/s，比上一次 0.59 GB/s 慢，可能是上一次填充后的写回仍在进行） |
| drain | 填充结束时冷读 0.66 GB/s，单调上升；t = 960 s 起进入稳定带，t = 1270 s 满足无趋势判据 |
| 稳定冷读（touch-ahead，32 线程，1 GiB） | **2.11 GB/s** |
| 32 GiB 写测试 | 写入 0.57 GB/s；写完后冷读先降到 ~0.94 GB/s，**1200 s** 后回到 2.11 ± 10%（1290 s 满足判据） |
| 每个 run 的 reset 等待 | 1200 s（取 write test 恢复时间） |

注意：稳定冷读 2.11 GB/s 远低于期中在本机测到的 touch-ahead 8–8.5 GB/s（128 GiB 随机读，16–86 线程）。可能原因：设备在两次大规模填充（共 ~1.7 TiB 写入）后仍处于长期后台整理状态；或本次启动（kernel 6.8，node 2）下设备行为不同。本实验所有比较都以 2.11 GB/s 为基准，未在本次会话中查明原因。


## 机器与代码
- janux（gnr3），Xeon 6787P，node 0 有 86 核 / 512 GB DDR；CMM-H 为无 CPU 的 NUMA node 2（880 GiB），见 `numactl.txt`。
- 程序：`microbench/rw_interference/rw_interference.c`（本目录有副本），启动：`microbench/rw_interference/run_m2.sh`。
- 每个 run 的 host、`git describe --dirty`（本仓库和 sglang 子模块）和全部参数记在 `meta.json` 的 `runs` 里；启动信息在 `meta_launch.json`。
- Trace：TraceLab SyFI v0.0.1 `syfi_coding_trace.jsonl.gz`（sha256 记在 meta），由 `extract_trace.py` 转成 `data/tracelab/sessions.txt` 和 `prefix_tokens.txt`。

## 实际做法

### 内存布局（全部在 node 2，THP，进程启动时一次性用 NT store 填满）
| 区域 | 大小 | 用途 |
|---|---|---|
| probe 区 | 64 GiB | 64 个 1 GiB slot，每个只读一次（reset 校验用）；最先填充，之后除 probe 外从不被访问 |
| KV arena | 700 GiB | session 的 KV 区域（first-fit 分配，2 MiB 粒度） |
| stream 区 | 40 GiB | reset 时的冲刷读 |
| log 区 | 64 GiB | 所有写入（KV delta、state、flush）轮转写入；reset 时也被冲刷读 |

### Step 0：写回排空
- 以填充结束为 t=0，每 10 s 用 touch-ahead 读一个从未访问过的 1 GiB arena 区域（填充后还没有 session）。
- 稳定判据（无趋势）：至少观察 15 min；最近 3 次彼此相差 ≤ 10%；且这 3 次的均值与 5 min 前那 3 次的均值相差 ≤ 10%。最长 3 h，仍不满足就停止，不跑任何 run。
  - 稳定冷读带宽 = 满足判据时最近 3 次的均值；drain 时间 = 最后一段连续落在该均值 ±10% 内的 probe 的起点。
- write test：向 log 区写 32 GiB，然后同样每 10 s probe 一次，判据同上（观察下限 5 min），且均值须在稳定冷读值 ±10% 内；恢复时间 = 最后一段连续落在稳定值 ±10% 内的起点。
- 每个 run 之前的 reset：等待 max(write test 恢复时间, 120 s) → 冲刷读 stream 区 + log 区共 104 GiB（≥ 3 × 32 GiB 设备缓存）→ 读一个从未访问过的 probe slot，必须在稳定冷读值 ±10% 内；否则等 30 s、重新冲刷、换新 slot 重试，最多 5 次。仍失败则停止，后续 run 都不执行（不绕过）。
- 第一次尝试（`attempt1_false_settle/`）作废：原判据"连续 3 次相差 ≤ 10%"在填充刚结束时被 0.70 GB/s 的慢速平台满足（22 s 内即判定稳定），4 min 后未访问过的 probe slot 读到 1.55 GB/s 且仍在上升，reset 校验失败。由于进程已停，内存释放，只能重新填充后按新判据重测。

### Session 模型
- 每个 session 槽位从 trace 随机抽一个 session，逐轮回放；trace 结束后该槽位换一个新的随机 session（N 保持不变）。初始开始时间在前 60 s 内均匀错开。
- 上下文长度 n：从 trace 的 `prefix_tokens` 中抽样，截断到 [32k, 256k]；KV 区大小 = n × 32 KiB，向上取整到 2 MiB，session 存续期间不变（稳态）。不放大 session。
- 每轮：累加器 += 新输入 token + 输出 token；输出用时 = 输出 token × TPOT（20 ms）；之后是工具时间 tool = 该轮所有工具 max(result_at) − min(emitted_at)，无工具为 0。
  - tool < T_keep（5 s）：KV 留在 GPU，无设备 I/O。
  - tool ≥ T_keep：evict。暂停开始时写累加器 × 32 KiB 的 delta（c 配置另写 state），累加器清零；工具结束时 resume 到达，进入 FIFO。
- 读路径（所有配置相同）：全局 32 线程 touch-ahead 池（8 MiB 前瞻，32 MiB 任务）；最多 C = 4 个 resume 同时服务，其余 FIFO 排队；目标是 node 0 上的 DDR 缓冲。分别记录 queue_ms 和 service_ms。
- 写路径：独立 4 线程写池，从 DDR 源缓冲用 NT store 写到 log 区。

### 配置
- a：只读。b：暂停开始时立即写 KV delta。c1 / c2：b + 每次暂停 1 / 2 个 49 MiB state，resume 时读回 1 个。
- d（R = 0.25 / 0.5 GB/s）：state 不碰设备；KV delta 记账缓冲在 DDR（上限 16 GiB），flusher 只在没有 resume 在服务时以 R 限速写出，优先写下次 resume 最晚的 session（oracle，按 trace 前推）；DDR 超过 16 GiB 时无条件以 R 强制写出并记录 forced 字节；resume 时尚未 flush 的部分仍按 CMM-H 读计（保守），另记 unflushed-read 字节。
- 参考点：b 不用 touch-ahead（只在 L = 0.6）。

### Step 1：校准
- config a，N = 160（arena 能容纳的上限附近），时间压缩 4× / 2×，每个测 10 min，warm-up 上限 10 min。按稳定冷读 2.11 GB/s 估算，N = 160 不压缩时 offered ≈ 4.2 GB/s，已超过设备能力，所以去掉了 1× 点以节省时间（每个 run 光 reset 就要 ~22 min）。（因机器只预约到 11-29 07:00，原计划的 N = 40 / 80 / 120 未跑；offered 与 N 成正比，由 N = 160 的实测按比例换算。）
- B_max = 平台读带宽；offered(N) = Σ session KV 字节 / 两次 evict 之间的平均间隔（由 run 内到达的 resume 字节实测）；L = offered / B_max。

## 与规范的偏差
1. reset 的 96 GiB 冲刷读改为 stream 区 40 GiB + log 区 64 GiB = 104 GiB，不单独开 96 GiB 区域，为了给 KV arena 留出容量。probe 区与这两者及 arena 都不重叠。
2. drain 和 write test 的冷 probe 读的是 arena 中从未访问过的 1 GiB 区域（此时还没有 session）；run 前的 reset probe 用单独的 probe 区。
3. 校准时若需要更高负载而 arena 装不下更多 session，用时间压缩（所有时长 ÷ speed，T_keep 仍按原始工具时间判断）代替增加 N。
4. 没有工具的轮次（以文字回复结束）工具时间按 0 处理，不引入人类思考时间。
5. trace session 的最后一轮结束即视为 session 结束，不做 evict；结束时若 d 配置还有未 flush 的数据，转为"孤儿"待 flush 数据，优先写出（保守）。
6. 测量窗口结束时，仍在排队的 resume 丢弃，正在服务的读完后结束；warm-up 上限 1200 s，到上限仍有槽位没 resume 过会在 `runs.csv` 的 `warmup_capped` 里标出。
7. 每个点只跑一次、测 15 min（校准 10 min）；相差 < 10% 的比较在报告中标为噪声范围内。
8. drain 判据在规范的"连续 3 次相差 ≤ 10%"之外加了无趋势条件（至少 15 min，且与 5 min 前的均值相差 ≤ 10%），原因见 Step 0。reset 等待时间取 32 GiB write test 的恢复时间，而不是整机填充后的 drain 时间。
9. drain 若超过约 117 min（700 个 1 GiB arena 区域用完），冷 probe 会回绕，重读至少 700 GiB 之前读过的区域；日志里会标出。
10. 校准只跑 N = 160 的三个时间压缩点（见 Step 1）；Step 2 因时间限制按优先级只跑一部分，其余待确认后补跑（见下）。

## Step 2 运行计划（机器预约到 11-29 07:00）
优先级：① L=0.6：a、b、c2、d0.5；② L=0.9：b、c2、d0.5；③ L=0.6：c1、d0.25；④ L=0.3：b、c2。
其余（L=0.3 / 0.9 的 a、c1、d0.25，以及 L=0.6 的 b_notouch）经同意后再补跑。
