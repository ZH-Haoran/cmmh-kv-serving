# Handoff：CS498 CXL-SSD × Qwen3.5 项目（实现阶段）

写于 2026-11-28。读者是接手实现的 agent。第 1 节是背景，只用来理解为什么这样做；第 2–4 节是要做的事和约束，以它们为准。

---

## 0. 一句话

在 SGLang 里实现一套面向 agentic 工作负载、跑 Qwen3.5（hybrid）模型的 KV 分层存储：attention KV 放 CXL-SSD（Samsung CMM-H），GDN recurrent state 放主机 DDR，并利用工具调用的空闲窗口把会话 KV 提前预热进 CMM-H 的设备内 DRAM。所有代码都并入 SGLang fork（不自造 serving 引擎）。

---

## 1. 背景（只读，不是任务）

### 1.1 课程项目与教授反馈
- 课程 CS498 MLsys 的小组项目，5 人。期末报告约 12 月 18 日交。Proposal 和 midterm 在本目录（`MLsys_proposal.pdf`，`midterm_report/main.tex`）。
- 教授在 midterm 后的意见：和 LLM 特性绑得更紧；结合具体场景（如 agentic tool calling）的 KV 访问模式；考虑 linear attention / hybrid 架构的 state；考虑 sparsity；利用设备读快的优势。
- 定下的方向：Qwen3.5 + agentic tool calling。sparsity 只放进 discussion。

### 1.2 核心观点
Qwen3.5 的会话缓存是两种生命周期相反的对象：
- Full-attention KV（8 层）：随长度增长，只追加，写一次、之后每轮都读 → 适合 CMM-H（读多写少）。
- GDN recurrent state（24 层）：每个 checkpoint 固定约 49 MiB，每轮生成新的，写一次、最多读一次 → 放 CMM-H 只会贡献写流量（写会饿死读），所以放 DDR。问题不在容量，在读写比。
- 工具调用间隔是秒级（公开的 coding-agent trace 中，调用间隔中位数约 5 s；工具平均约 18 s，长尾到分钟级），足够在会话恢复前把它的 KV 从 NAND 预热进设备 DRAM。

### 1.3 系统组件（全部在 SGLang fork 里，用默认关闭的开关控制）
1. 分离放置：mamba host pool 绑 DDR NUMA 节点，KV host pool 绑 CMM-H 节点。
2. 写闸门：KV 刷写限速，并尽量放在没有会话即将恢复的"安静期"。
3. 工具窗口预热：客户端按 session 发 hint（session_id + 预计恢复时间），后台 warmer 用 touch-ahead 把该 session 在 CMM-H 上的 KV 预热进设备 cache。调度按预计恢复时间 earliest-deadline-first，总量不超过有效 device cache。
4. 部分预热：只预热前面几层的 KV，后面的层在 GPU 计算时流式读入（依赖 HiCache 已有的按层加载，`layer_first` 布局）。
5. （stretch）checkpoint 策略：决定哪些消息边界上的 mamba checkpoint 值得保留、放哪一层。

### 1.4 评估计划（之后才做）
- trace 回放：TraceLab 的 SyFI coding trace（github.com/uw-syfi/TraceLab）。会话按 Poisson 到达，会话内按 trace 记录的工具时长闭环。
- Baselines：重算；全部放 CMM-H（naive）；分离放置；+按需 touch-ahead；+预热（oracle 时间）；+预测时间；+部分预热；全放 DDR（上界）。
- 指标：恢复 TTFT 的 p50/p99、JCT、等 DRAM 预算下的吞吐、DRAM 和设备字节。每个点至少重复 3 次。

### 1.5 已知事实与数字
**硬件**
- gnr2：Xeon 6761P，H100 PCIe 80 GB；DDR 在 node 0，CXL-DRAM 在 node 1，CMM-H 在 node 2（用 `numactl -H` 确认）。
- gnr3：Xeon 6787P，没有 GPU；CMM-H 在 node 1；有 Samsung 990 EVO Plus NVMe 盘。

**CMM-H（midterm 测得）**
- 设备 DRAM cache：4 KiB 块，8-way，write-back。有效容量：干净时 24–32 GiB，有脏数据时 12–16 GiB。
- cache 内读：CPU 17–30 GB/s，GPU 拷贝 22 GB/s。
- cache 外读：裸读 2.2–2.4 GB/s；用 touch-ahead（16–86 线程）可达 8–8.5 GB/s。在途数据 ≥ 20 GB 时会崩。
- 写对读的影响：0.25 / 0.5 / 1 GB/s 的写，分别让读下降 35% / 68% / 90%。
- 同一份 1.09 GiB KV：刚用过时恢复 45 ms；读完 64 GiB 无关数据后恢复要 3.70 s。

**Qwen3.5-9B**
- 32 层 = 8 × (3 层 GDN + 1 层 gated attention)。
- Attention：16 个 Q head，4 个 KV head，head dim 256 → KV 为 32 KiB/token。
- GDN：16 个 QK head，32 个 V head，dim 128，state 用 fp32 → 每个 checkpoint 约 48 MiB，另有约 1 MiB conv state。

**待核实**
- midterm 写"H100 重算相当于约 16 GB/s"，按 FLOPs 估算不可能（14B 模型 20k token 的 prefill，即使满峰值也要约 1 s）。需要重测，可能整个"读 KV 与重算的打平点"都要重算。

---

## 2. 现状（本机：/Users/zhanghaoran/Documents/Courses/CS498-MLsys/project）

| 路径 | 内容 |
|---|---|
| `sglang-hicache-cmmh/` | 旧 fork。origin 是 github.com/skyp0714/sglang-hicache-cmmh，当前分支 `haoranzhang`。不要在这里开发。 |
| `sglang-zhr-profile/` | 旧 fork 的另一份拷贝，只用于 profiling，可忽略。 |
| `midterm_report/`、`MLsys_proposal.pdf`、`paper_audit_20261021/` | 文档和相关论文（HyMCache、LM-CXD）。 |
| `profile_kv_path.py`、`profile_mx1p_kv.md`、`check_cmmh_capabilities.sh` | 用户自己写的旧 profiling 材料。 |

**旧 fork 的组成**
- 基线：上游 commit `0bcd82237`（`release/v0.5.19` 分支）。
- 唯一改动 SGLang 源码的 commit 是 `1658d46b6`（作者 pseudo-xqr），约 1.1k 行，涉及 `arg_groups/hicache_hook.py`、`environ.py`、`managers/cache_controller.py`、`mem_cache/pool_host/{base,common,group,mha,mla}.py`、`mem_cache/memory_pool_host.py`、`hybrid_cache/hybrid_pool_assembler.py`、`unified_radix_cache.py`（write_back 时预留 host slot 的修复）、`storage/mmap`、`storage/nixl`、`utils/numa_utils.py`、`server_args.py`，以及对应单测。
- 可选：`bab58682a`（nixl GDS 多线程修复）。
- 其余 commit 都只是 `experiments/`、`hicache-bench/` 里的脚本和结果。

**midterm 的 `numa_mem` backend 和 touch-ahead 代码不在本机。** 用户会去向组员要。拿到前先按第 3 节自己实现，拿到后作参考。

**SGLang v0.5.19 里已有、可直接利用的东西**（路径相对 `python/sglang/srt/`）
- 模型：`models/qwen3_5.py`。
- Hybrid 缓存：`mem_cache/unified_radix_cache.py`，MAMBA 组件在 `mem_cache/unified_cache/components/mamba_component.py`。
- Hybrid HiCache：`mem_cache/hybrid_cache/hybrid_cache_controller.py`（有 backup 线程）；`mem_cache/pool_host/mamba.py`（`MambaPoolHost`）。
- NUMA：`mem_cache/pool_host/base.py` 用全局的 `hicache_numa_node()`，所以 KV 和 mamba 两个 host pool 会绑到同一个节点。这是任务 T3 要改的地方。
- Session：`--enable-session-radix-cache`；`mem_cache/unified_cache/session_ref_tracker.py`；HTTP 接口 `/open_session`、`/close_session`。
- 按层加载：`managers/cache_controller.py` 里的 `LayerDoneCounter`。
- 相关开关：`--enable-hierarchical-cache`、`--hicache-size`、`--hicache-numa-node`、`--hicache-write-policy {write_back, write_through, write_through_selective}`、`--hicache-io-backend {direct, kernel, kernel_ascend}`、`--hicache-mem-layout {layer_first, page_first, page_first_direct, page_first_kv_split}`、`--mamba-track-interval`（默认 256）、`--enable-int8-mamba-checkpoint`。

---

## 3. 任务（按顺序做；每项都有验收标准）

### T1. 在用户名下建 SGLang fork
- 把 `sgl-project/sglang` fork 成 `ZH-Haoran/sglang`（public）。
- 从 `0bcd82237` 建 `cmmh/main` 分支（如果找不到这个 commit，改用 `upstream/release/v0.5.19`），cherry-pick `1658d46b6`，然后 push，并设为默认分支。
- Git 身份：`ZH-Haoran <haoranzhang.me@gmail.com>`。
- 验收：`cmmh/main` = 基线 + 1 个 commit；这个 commit 自带的单测（`git show --name-only --format= 1658d46b6 | grep '^test/'`）在 Linux 上能跑通。本机跑不了的话，记下来留到 gnr2 上跑。

### T2. 建实验 repo `ZH-Haoran/cmmh-kv-bench`（private）
- 目录：`third_party/sglang`（submodule，指向 T1 的 fork）、`microbench/`、`traces/`、`replay/`、`analysis/`、`configs/`、`results/`、`scripts/gnr2/`、`docs/`。
- 从旧 fork 拷贝：`experiments/cmmh_validation/` → `microbench/legacy/`；`hicache-bench/` → `replay/legacy/`。在 `docs/PROVENANCE.md` 写明来源是旧 fork 的 commit `c3b557d17`。
- 本文件拷贝一份到 `docs/HANDOFF.md`。
- 验收：clone 时带 `--recursive` 能拉到正确的 sglang commit。

### T3. `feat/per-pool-numa`（在 fork 里）
- 新增 `--hicache-mamba-numa-node`，让 `MambaPoolHost` 绑到和 KV host pool 不同的 NUMA 节点。不设置时行为和现在完全一样。
- 参考 `1658d46b6` 里的 `test_hicache_numa_node.py` 写单测，用 mock，不依赖真实 NUMA。
- 验收：单测通过；在 gnr2 上，`numastat` 显示 mamba pool 在 node 0、KV pool 在 CMM-H 节点。

### T4. `feat/touch-ahead`（在 fork 里）
- 新目录 `python/sglang/srt/mem_cache/cmmh/`：`touch_ahead.cpp` 加 Python 封装，用 `torch.utils.cpp_extension.load` 即时编译，不改 sgl-kernel 的构建。
- 接口：
  - `warm(ptr, nbytes, threads) -> handle`：只 touch 不拷贝。
  - `wait(handle)`：等所有 load 返回才算预热完成。
  - `copy_with_lookahead(src_ptr, dst_tensor, nbytes, window, threads, stream)`：touch 线程领先一个窗口，拷贝按 chunk 跟在后面。
- 实现要点：
  - 每 4 KiB 读 1 字节，用 `volatile` 并累加结果，防止被编译器优化掉。
  - 线程池，线程绑核和 NUMA 节点。
  - 调用时释放 GIL。
  - CMM-H 上的 host pool 用 2 MiB 大页。
  - Linux、CUDA、libnuma 相关代码用 `#ifdef` 或运行时检测隔离，保证本机 macOS 能编译并跑 CPU 单测。
- 先只做库和单测，接入 `cache_controller` 的 load_back 路径放到之后。
- 验收：本机 CPU 单测通过。gnr2 上的性能验收见 T5。

### T5. 设备 microbenchmark（在 bench repo 的 `microbench/`）
- `reset_device.sh`：先等脏数据写回（时长可配置），再顺序读 64–96 GiB 无关区域，把 cache 冲掉。
- `touch_accept`：96 GiB 足迹下冷读带宽对比 touch-ahead 带宽，扫线程数和窗口。目标是复现约 8 GB/s；预热过的区域再读应 ≥ 20 GB/s。
- `retention`：预热 X GiB 后，施加 Y GiB 的其他流量（读、预热、写三种），用计时判断还有多少命中。
- `write_drain`：写入 X GiB 后，持续探测读带宽直到恢复，记录恢复时间。
- `rw_interference`：按实际刷写模式（批量顺序写，限速）测读带宽下降。
- 所有输出都是 csv，写到 `results/<YYYYMMDD>_<实验名>_<sglang 短 sha>_<config>/`，同时记录两个 repo 的 `git describe --dirty`、机器名和重复次数。

### T6. gnr2 脚本（在 `scripts/gnr2/`；本机写好，之后在 gnr2 上通过 remote control 跑）
- `setup_env.sh`：`uv venv --python 3.12`；`SGLANG_BUILD_RUST_EXTS=none uv pip install -e third_party/sglang/python`；打印 torch、CUDA、sglang 版本。
- `smoke_test.sh`：
  - 启动 Qwen/Qwen3.5-9B，参数：`--enable-hierarchical-cache --hicache-size 64 --hicache-numa-node $CMMH --hicache-write-policy write_back --hicache-mem-layout layer_first --enable-session-radix-cache --enable-cache-report --numa-node 0`。
  - 检查一：日志里有 "hierarchical Mamba cache" 的分配信息，`numastat` 显示内存落在 CMM-H 节点。
  - 检查二：`/open_session` 和 `/close_session` 正常返回。
  - 检查三：两轮对话。第 1 轮约 20k token，中间发一个约 40k token 的无关请求把 GPU 上的 KV 挤掉，再发第 2 轮。第 2 轮的 `cached_tokens` 应接近 20k，且发生了 host 加载，输出和关掉 HiCache 时一致。
  - 脚本输出 PASS/FAIL 和完整日志路径。

### T7. Prefill 成本测量（bench repo 的 `microbench/prefill_cost.py`）
- 测 Qwen3.5-9B 在 H100 上，新 token 数 m ∈ {256, 1k, 4k} 和上下文长度 n ∈ {8k, 32k, 64k, 128k} 的 prefill 时间，并尽量按 4 层一组拆开。
- 另外测关闭 prefix cache 时纯 prefill 时间随长度的变化，用来核实 1.5 节"待核实"里的那个数字。

### T8. Trace 管线（bench repo 的 `traces/`）
- 下载 TraceLab 的 SyFI coding trace，转成统一 jsonl。每条记录包含 session_id、turn、cached_input / new_input / output 的 token 数、tool_type、tool_duration、timestamp。
- 输出统计：工具时长分布、每轮新增 token 数、上下文长度分布。

### 之后再做（不在本轮）
`feat/flush-gate`、`feat/session-warm`、`feat/partial-warm`、`feat/ckpt-policy`、带 session 和 hint 的回放客户端、端到端实验。等 T1–T8 完成、第一批测量出来后，再和用户确认设计。

---

## 4. 约束
- **开发在本机（macOS，没有 CUDA，没有 CMM-H）。** 只有测试搬到 gnr2，用户会在 gnr2 上开 remote control。所以代码要能在本机编译、跑 CPU 单测；硬件相关部分要能隔离。
- **代码并入 SGLang fork，不自造 serving 引擎。** 改动都放在默认关闭的开关后面，不改上游的默认行为。每个功能一个 `feat/*` 分支，PR 合入 `cmmh/main`。
- **sglang fork 里不放实验脚本和结果，** 这些都放 `cmmh-kv-bench`。
- **不在旧 fork 上开发，也不改它。**
- **需要人来做的事：** 向组员要 midterm 的 `numa_mem` / touch-ahead 代码；和组里同步分工；问教授是否接受 trace-driven 评估。遇到这些就停下来问用户。
