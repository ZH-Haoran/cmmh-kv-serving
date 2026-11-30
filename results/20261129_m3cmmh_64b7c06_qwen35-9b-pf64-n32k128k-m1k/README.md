# Phase-2 启动检查：两点 M3（CMM-H，direct 后端）

状态：完成（2026-11-29 18:18–18:52，gnr2）。

- 程序：`scripts/gnr2/m3_cmmh.sh` → `microbench/resume_latency.py`（新增 `cold` 条件）；汇总 `analysis/m3_cmmh.py`。
- sglang `64b7c06252`（`feat/session-warm`，含 touch-ahead 加载路径）。superproject 运行时为 `6b2f1b3-dirty`（本目录用到的脚本改动随后提交）。
- 原始数据：`touch32.csv`、`notouch.csv`、`meta_*.json`、`logs/`、`run.log`；汇总 `summary.md`、`summary.csv`。
- DDR 和重算两列取自 `../20261128_m3-noncmmh-wt_b4f8419_qwen35-9b-pf64-hs64-ms8`（同一组 prompt，prompt 只由 (n, m, repeat) 决定）。

## 做法

- 服务器：Qwen3.5-9B，H100，`--enable-hierarchical-cache --hicache-mem-layout page_first_direct --hicache-io-backend direct --page-size 64 --hicache-size 16 --hicache-mamba-size 8 --hicache-numa-node 1 --hicache-mamba-numa-node 0 --hicache-write-policy write_through --max-total-tokens 140000`。KV host pool 在 CMM-H（node 1），Mamba state 在 DDR（node 0）。
- 两台服务器：`touch32`（`--cmmh-touch-threads 32 --cmmh-touch-cpu-node 0`）和 `notouch`（不开 touch-ahead）。
- 每个点：flush；第 1 轮 n token；139k token 的 filler 把第 1 轮挤出 GPU；然后
  - warm：立刻发第 2 轮（n + m token），KV 从 CMM-H 读回，数据刚写过，在 device cache 里；
  - cold：先由客户端在 node 1 上流式读 96 GiB 无关数据（32 线程 touch，约 3 倍有效 cache），再发第 2 轮。不等设备恢复到快状态。
  - gpu：第 1 轮后直接发第 2 轮。
- n ∈ {32k, 128k}，m = 1k，每点 3 次（另有 1 次预热，不计入），16 个输出 token，greedy。TTFT 为服务器端（首个响应发出 − 请求到达）。

## 结果

TTFT ms，3 次的中位数 [最小–最大]：

| n | GPU | DDR | CMM-H 预热 | CMM-H 预热，无 touch | CMM-H 冷 | CMM-H 冷，无 touch | 重算 | KV |
|---|---|---|---|---|---|---|---|---|
| 32k | 65 [64–66] | 73 [73–75] | 118 [118–125] | 120 [105–127] | 551 [550–556] | 5071 [5053–5079] | 1563 | 1.0 GiB |
| 128k | 123 [122–123] | 174 [174–177] | 220 [217–226] | 202 [201–202] | 2201 [2160–2225] | 20110 [20085–20116] | 8302 | 4.0 GiB |

- 正确性：所有条件的输出与 GPU 条件逐个 token 相同；所有 CMM-H 第 2 轮都是完整的 host 命中（`cached_host = n`）。
- 冷读的有效加载速度（KV 字节 / 加载时间）：有 touch-ahead 2.0 GB/s，无 touch-ahead 0.21 GB/s。与设备复测（`../20261129_devspeed_*`）一致：GPU 自己读冷数据 0.23 GB/s，配合 CPU touch-ahead 2.19 GB/s。
- 128k 冷读：无 touch-ahead 时 20.1 s，比重算（8.3 s）慢 2.4 倍；有 touch-ahead 2.2 s，比重算快 3.8 倍；预热后 0.22 s，再快 10 倍，比 GPU 命中多约 100 ms。
- 预热条件下 touch-ahead 没有可见的额外开销：数据在 cache 里，touch 1 GiB 用 10–22 ms、4 GiB 用 67–76 ms（`CMMH_STATS` 的 touch_busy_s），与逐层加载重叠。冷读时 touch 4 GiB 用 2.10–2.16 s，就是加载时间本身。

## 观察与偏差

1. 预热条件的 TTFT 有波动：每台服务器的第一次（预热轮，不计入）32k 是 75–88 ms，之后是 105–127 ms，但加载时间指标（`load_ms`）始终约 43–48 ms。推测（未验证）：第 2 轮要把 filler 挤出 GPU，必须等 filler 的 write-through 备份写完，而 CMM-H 写速度随设备状态变化；之后的点都在冷读流（96 GiB）之后。开了 DDR write buffer 时备份先写 DDR，应当没有这个等待，评估时需要确认。
2. 冷读之前没有等设备回到快状态（规范如此）。服务器启动时会把 16 GB 的 KV host pool 清零写一遍，客户端又写了 96 GiB 的冷读区域，所以冷读点大概都在写后的慢状态里；有 touch-ahead 仍有 2.0 GB/s，与快状态下的 2.1–2.2 GB/s 接近。
3. superproject 工作区在运行时有未提交的改动（`-dirty`），只涉及新增的脚本和 `resume_latency.py` 的 `cold` 条件，本目录用到的版本随本次提交一起进入仓库。
