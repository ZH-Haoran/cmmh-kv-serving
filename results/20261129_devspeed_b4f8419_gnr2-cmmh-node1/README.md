# Phase-1 重新验证 Step 0 + Step 1：gnr2 上的 CMM-H 设备速度复测

状态：完成（11-29 15:09–16:35），但有一个问题影响了部分数据：drain 判据给出的"稳定"不是设备的真正稳态。第 1、2 项测量（CPU 冷读）落在设备的慢状态里，需要重测。见"设备状态的变化"。

- 程序：`microbench/cmmh_devspeed/devspeed.py` + `devlib.c`（commit 4909872）；sglang `b4f8419549`。
- 原始数据：`results.csv`（每个测量点）、`probes.csv`（drain / 写恢复的 1 GiB 探测）、`run.log`、`meta.json`（host、kernel、git describe、全部参数、各步骤事件）。
- 环境记录：`numactl.txt`、`cxl.txt`、`nvidia-smi.txt`、`idle_check.txt`。

## Step 0：环境

| 项目 | 结果 |
|---|---|
| 主机 | gnr2，Xeon 6761P（node 0：64 核 / 128 线程，251 GiB DDR），kernel 7.0.0-44 |
| GPU | 1 × H100 PCIe 80 GB，PCIe Gen5 x16，driver 580.167.08 |
| DDR 节点 | node 0 |
| CMM-H 节点 | **node 1**，1024 GiB，无 CPU，与 node 0 的距离为 14。由 `sudo /usr/local/sbin/online_cxl_mem`（insmod `mem_probe`，block 129–640）上线，对应内核参数 `memmap=1024G$0x4080000000` 预留的物理地址段；重启后需要重新上线 |
| CXL 设备 | `77:00.0 CXL [1e98:0ddb]`（+ `77:00.1 [1e98:0ddc]`），`cxl list` 的 memdev `mem0`：ram_size 64 GiB，serial 0，state disabled，没有 region / dax |
| 空闲检查 | 开始前 GPU 没有计算进程；node 1 已用 11 MB（`idle_check.txt`） |

### 是否与 janux 上是同一块 CMM-H 卡
**无法确认。**
- 序列号读不到：sysfs 的 serial 为 0，`cxl list` 的 identify 命令和厂商工具 `umxc` 都需要 root。
- janux 的记录（`../20261129_m2min_39b1bef_janux-cmmh-node2/meta.json`、`numactl.txt`）没有 PCI ID 和序列号，只有 `cxl_memdevs: mem0 ram_size 68719476736`，与这里相同（64 GiB）。
- 容量无法用来比较：janux node 2 是 880 GiB（901143 MB），这里的 1024 GiB 是 `memmap=1024G` 定的，不是设备报告的。
- **风险**：如果这块卡的实际容量和 janux 一样是 880 GiB，那么 node 1 最高的约 144 GiB 可能没有真实介质。页面落在哪个物理地址我们控制不了，需要管理员确认 1024 GiB 是否都有真实介质。
- 设备行为与 janux 相近：稳态下从未读过的 1 GiB 冷读是 1.93 GB/s，janux 是 2.05 GB/s；32 GiB 写恢复是 3300 s，janux 是 2060 s。

## Step 1：做法

在 node 1 上分配 260 GiB（25%，不到容量的 50%），按以下顺序用 NT store 填充（64 线程）：

| 区域 | 大小 | 用途 | 填充速度 |
|---|---|---|---|
| test | 96 GiB | 12 个 8 GiB chunk，每个冷读点用一个从未读过的 chunk | 1.33 GB/s |
| pool | 100 GiB | drain / 写恢复的 1 GiB 从未读过的探测（用了 97 个） | 0.85 GB/s |
| flush | 64 GiB | 第 3 项的冲刷读；第 6 项的 32 GiB 写入 | 0.85 GB/s |

- CPU 读：每个线程按顺序领取 32 MiB 段，以 1 MiB 为单位 memcpy 到 DDR 缓冲区。touch-ahead 先对后面 8 MiB 每 4 KiB 读一个字节，和 janux 上 `rw_interference.c` 的做法相同。线程绑在 node 0，先占满物理核。
- 探测：1 GiB，32 线程，touch-ahead，取自 pool 中从未读过的区域，与 janux 相同。前 10 min 每 30 s 一次，之后每 60 s 一次。
- drain 判据：无趋势判据（至少 15 min；最近 3 次相差在 10% 以内，且与 5 min 前的 3 次均值相差在 10% 以内；最多 2 h）。
- GPU 读：`cudaHostRegister` 一个 8 GiB 的 CMM-H chunk。
  - (i) `cudaMemcpyAsync`，256 MiB 一块，拷到 8 GiB 的 GPU 缓冲区；
  - (ii) sglang `transfer_hicache_one_layer`（kernel 后端，page_first 布局，Qwen3.5-9B KV 几何：8 层 × 4 头 × 256，BF16，262144 token），逐层加载 8 层；
  - (iii) sglang `transfer_kv_per_layer_direct_pf_lf`（direct 后端，page_first_direct 布局，page 64），逐层加载 8 层；
  - (iv) 同 (i)，但同时有 32 个 CPU 线程对 chunk 做 touch-ahead，最多领先 GPU 2 GiB。GPU 只拷贝已经 touch 过的部分。
  - JIT 和 lazy init 先在 DDR 小缓冲区上预热。
- 每个冷读点读一次从未读过的 8 GiB chunk；缓存内读紧接着对同一 chunk 重读 3 次。

## Step 1：结果

GB/s，每个点 8 GiB；冷读点各 1 次，缓存内读为 3 次重读的范围。"状态"一列见下一节：**慢**表示 drain 判为"稳定"之后、设备实际仍处于慢状态时测的，**快**表示设备进入稳态之后测的。

| # | 测量 | 状态 | 本次 | 期中 | janux |
|---|---|---|---|---|---|
| — | drain 稳定值（1 GiB 探测，32 T touch） | 慢 | 0.68（t = 900 s 判为稳定） | — | 2.05（m2min） |
| — | 同上，写恢复结束时 | 快 | **1.93** | — | 2.05 |
| 1 | 冷读，plain memcpy，1 T | 慢 | 0.21 | 原始冷读 2.2–2.4 | — |
| 1 | 冷读，plain memcpy，32 T | 慢 | 0.69 | 2.2–2.4 | — |
| 2 | 冷读，touch-ahead，16 T | 慢 | 0.96 | 8–8.5 | 0.86 |
| 2 | 冷读，touch-ahead，32 T | 慢 | 1.00 | 8–8.5 | 0.88 |
| 2 | 冷读，touch-ahead，64 T | 慢 | 1.16 | 8–8.5 | 0.88 |
| 3 | 从未读过（第一次读），32 T touch | 快 | **2.08** | — | 0.88 |
| 3 | 冲刷读 flush 区 64 GiB（同样从未读过），32 T touch | 快 | 2.11 | — | 3.73 |
| 3 | 读过一次并被挤出缓存后再读，32 T touch | 快 | **2.17**（比第一次 +4%，在噪声内） | — | ~3 × never-read（2.65 vs 0.88） |
| 4 | 缓存内，CPU，16 / 32 / 64 T | — | 24.6–25.0 / 20.5–20.7 / 15.9–16.1 | 17–30 | — |
| 5(i) | GPU copy engine，冷 | 快 | 0.62 | — | — |
| 5(i) | GPU copy engine，缓存内 | — | 28.1–28.4 | ~22 | — |
| 5(ii) | sglang kernel，page_first，冷 | 快 | 0.63 | — | — |
| 5(ii) | sglang kernel，page_first，缓存内 | — | 8.3–8.4 | ~22 | — |
| 5(iii) | sglang direct，page_first_direct，冷 | 快 | 0.23 | — | — |
| 5(iii) | sglang direct，page_first_direct，缓存内 | — | 25.4–25.6 | ~22 | — |
| 5(iv) | GPU copy engine + CPU touch-ahead 32 T，冷 | 快 | **2.19** | — | — |
| 6 | 32 GiB 写入（4 线程） | — | 0.60 | — | 0.54 |
| 6 | 写恢复时间 | — | **约 3300 s**（相对稳态 1.93）；相对 drain 值 0.68，60 min 内未满足判据 | — | 2060 s |

对照用的 DDR 数值（同一程序在 node 0 上的冒烟测试，不在本目录）：copy engine 55 GB/s，kernel page_first 52 GB/s，direct 45–47 GB/s。

## 设备状态的变化（重要）

1 GiB 探测和 8 GiB 冷读在时间上分成三段（`probes.csv`、`results.csv`）：

| 时间 | 事件 | 1 GiB 探测 | 8 GiB 冷读（32 T touch） |
|---|---|---|---|
| 15:14 | 填充 260 GiB 结束 | | |
| 15:14–15:29 | drain：26 次探测完全平稳，t = 900 s 判为"稳定" | 0.66–0.69 | |
| 15:29:50–15:31:10 | 第 1、2 项 | | 1.00（16 T 0.96，64 T 1.16） |
| 15:31:26–15:33:51 | 第 3、5 项 | | 2.08 / 2.17 / 2.19，flush 区 2.11 |
| 15:34:49 | 写入 32 GiB 之后 | 0.92–1.04，持续约 53 min | |
| 16:28–16:30（写后 t = 3180–3300 s） | 回升 | 1.09 → 1.42 → 1.83 → 1.93，之后稳定在 1.92–1.93 | |

我的解释（推测，未验证）：
- 写入之后设备会进入一段读变慢的状态，持续时间很长，期间读速度平稳、没有趋势，结束时读速度一下子跳上去。janux 上 drain 曲线也是在填充后约 19 min 才回升。
- 填充 260 GiB 之后，慢状态大约在 15:31（填充结束后约 17 min）结束。drain 判据的最小时长是 15 min，又只看有没有趋势，所以把平稳的慢状态当成了稳态。
- 32 GiB 写入又让设备回到慢状态，大约 3300 s 后恢复，和 janux 的 2060 s 同一量级。
- 写入后的 1 GiB 探测（0.95）比填充后的（0.68）快，可能是写入量不同（32 GiB vs 260 GiB）。

由此得到的结论：
- **第 1、2 项的结果不可用**：它们在慢状态下测量，不能代表稳态，其中包括 Step 2 要用的 B_max（touch-ahead 32 T）。第 3、5 项是在快状态下测的。
- 在快状态下，从未读过的数据用 32 T touch-ahead 是 2.08 GB/s，读过一次的是 2.17 GB/s，相差 4%，在噪声内。**这里没有复现 janux 上"读过一次比从未读过快约 3 倍"的现象。** janux 上的 0.88 GB/s 可能也是慢状态下的值：janux diag 在填充后约 24 min 测量，当时用来判 drain 的是循环重读的探测，测的是读过的数据，看不出从未读过的数据是否已恢复；而 m2min 用从未读过的探测，到填充后 2180 s 才稳定在 2.05 GB/s。这一点未验证。
- 冷数据的 GPU 读：copy engine 和 sglang kernel 后端（0.62–0.63 GB/s）只有 CPU touch-ahead 的 30% 左右；direct 后端（0.23 GB/s）更慢，它每次只发一个 128 KiB 的段，设备上同时进行的读取很少。copy engine 加上 CPU touch-ahead 32 T 可以达到 2.19 GB/s，与 CPU 自己读相同。所以从 CMM-H 读冷数据，瓶颈在设备一侧能同时进行多少读取，与 GPU 读法无关。
- 缓存内读：CPU 16–25 GB/s、copy engine 28 GB/s、direct 25.5 GB/s，与期中相符。kernel 后端的 page_first 只有 8.4 GB/s（在 DDR 上是 52 GB/s）：每个 token-layer 只有 2 KiB，步长 16 KiB，GPU 线程跨 CXL 做大量小读，效率很低。
- 与期中的差距：冷读 touch-ahead 在快状态下是 2.1–2.2 GB/s，期中是 8–8.5 GB/s，差了约 4 倍。plain 冷读这次只有慢状态下的值，没法与期中比较。

## 与规范的偏差
1. **drain 判据失效**：15 min 时判为稳定，实际慢状态又持续了约 2 min。第 1、2 项需要在设备确认进入快状态后重测。建议在判据中加一条：要求探测值进入快状态的水平（≥ 1.7 GB/s，或在 1.93 的 ±10% 内），或者把最小时长加长到写恢复时间以上。
2. **写恢复的参考值用错了**：程序以 drain 值 0.68 为参考，60 min 内没有满足判据（status `not_settled`，`meta.json`）。上面报告的"约 3300 s"是事后以写恢复结束时的稳态 1.93 GB/s 为参考计算的（第一个在 ±10% 内并保持住的探测在 t = 3300 s），没有用无趋势判据确认，因为只到 60 min 上限。
3. **冷读点只测了 1 次**：规范要求耗时 < 1 min 的点测 3 次，冷读点都在 1 min 以内（4–42 s），但 96 GiB 的 test 区只够 12 个从未读过的 8 GiB chunk。缓存内读测了 3 次。剩下 2 个 chunk 留给了探测溢出，实际没用到。
4. 写恢复的写入用 4 线程（与 janux writetest 相同）；规范没有规定线程数。
5. 第 5(iv) 项 touch-ahead 的领先量（2 GiB）是我选的，规范没有规定。
