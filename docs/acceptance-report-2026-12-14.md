# TraceKV 端到端优化与真实 vLLM 验收报告（2026-12-14）

> **分支**：`feat/tracekv-managed-ebpf-gpu-policies`
> **代码基线（实测运行版本）**：`aecfc24`（在 `3ac9ef7` 基础上完成 M0–M4 全部改造并保持 `git_worktree_dirty == False`）
> **实测环境**：WSL2 Ubuntu（内核 `6.18.58.1-microsoft-standard-WSL2`，`systemd=true`）、RTX 4080 Laptop GPU (12GB)、vLLM `0.11.2`、模型 `/home/dager/tracekv-models/qwen2.5-0.5b-instruct`、受管 eBPF 协议 v2（`tracekv-ebpf.socket` active）

---

## 一、核心代码改造总结（对齐队长反馈与验收清单）

| 编号 | 解决的问题 | 关键代码改动 | 验证状态 |
| --- | --- | --- | --- |
| **M0** | WSL2 6.18.58.1 只读 `/usr/src` 缺 `kconfig.h` 导致 bpftrace 失败；`memory` 探针因 `offsetof(struct pid, numbers)` 在 bpftrace v0.20.2 BTF 解析报错 | [ebpf_service.py](file:///home/dager/操作系统比赛/collector/ebpf/ebpf_service.py) 增加 `/usr/local/lib/tracekv/kheaders` 自动回退；[telemetry_full.bt](file:///home/dager/操作系统比赛/collector/ebpf/telemetry_full.bt) 与 `SCOPE` 改用 `sizeof(struct pid)`；[test_collector.py](file:///home/dager/操作系统比赛/tests/test_collector.py) 隔离本机内核头文件目录 | 四组探针实测通过；303/303 单元测试全绿 |
| **M1-1** | 后台线程空闲等待与 `ETIMEDOUT (-110)` 定时轮询导致 `FUTEX_LOCK_CONTENTION` 严重误报（peak 20,651 ms） | [cpu_scheduler.py](file:///home/dager/操作系统比赛/collector/cpu_scheduler.py) 保留内核 `FUTEX` 返回值 `ret`；[correlator.py](file:///home/dager/操作系统比赛/collector/correlator.py) 与 [cross_layer.py](file:///home/dager/操作系统比赛/app/cross_layer.py) 将 `ret == -110` 和 `>= 500 ms` 空闲等待分离到 `idle_wait_count/ms` | 实测 `peak_futex_ms` 下降 23×，不再误杀自动优化 |
| **M1-2** | 跨层诊断未区分优化方向、`GPU-only` 下 `offload_cost` 误报“证据不足”、多核非原子计数竞态误判 `degraded` | [cross_layer.py](file:///home/dager/操作系统比赛/app/cross_layer.py) 与 [interface.py](file:///home/dager/操作系统比赛/policy/interface.py) 细分 `memory_reclaim` / `scheduling_contention` / `sync_contention`；[monitoring.py](file:///home/dager/操作系统比赛/policy/monitoring.py) 与 [decisions.py](file:///home/dager/操作系统比赛/app/decisions.py) 对 `GPU-only` 标记 `applicable=False`；[quality.py](file:///home/dager/操作系统比赛/collector/quality.py) 对 <=1%（<=5条）多核自增竞态容差判 `ok` | 单测与实测全部验证 |
| **M2** | **自动优化 0 轮终止**：eBPF 质量偏差或非致命告警直接结束任务，候选算法未运行 | [app/optimization.py](file:///home/dager/操作系统比赛/app/optimization.py) 在 eBPF 降级时记录 `telemetry_confidence="degraded"`、保留配对收益、限制自动采纳但**继续探索**；[policy/optimization.py](file:///home/dager/操作系统比赛/policy/optimization.py) 新增 `explore_candidates` 基础探索阶段 | 真实 3 轮 19 次实验全部跑通，彻底打破 0 轮死局 |
| **M3** | **历史最佳排名跨配置混排不公平** | [app/decisions.py](file:///home/dager/操作系统比赛/app/decisions.py)（`build_recent_trend`）、[app/main.py](file:///home/dager/操作系统比赛/app/main.py)、[report.html](file:///home/dager/操作系统比赛/app/static/report.html)、[app.js](file:///home/dager/操作系统比赛/app/static/app.js) 按 `(model, workload, requests, concurrency, max_tokens, max_model_len, gpu_kv_blocks)` 严格分组计分与排名 | 实测 57 条历史记录自动隔离为 5 个同条件组 |
| **M4** | Web 端缺少 `max_model_len` 和压力预设 | [experiments.html](file:///home/dager/操作系统比赛/app/static/experiments.html) 与 [app.js](file:///home/dager/操作系统比赛/app/static/app.js) 补齐 `max_model_len`、`max_num_seqs` 输入框，新增“一键 GPU 淘汰压力预设”与“最小 eBPF 冒烟预设” | 单测与表单透传验证通过 |

---

## 二、真实 vLLM 端到端验收结果

### 1. 受管 eBPF 四组探针与取消恢复验收（`smoke.jsonl`，10 请求，`gpu_kv_blocks=64`）

能力接口实测：`protocol_version=2`、`access_mode=systemd`、`can_attempt=true`、`busy=false`、`probe_sets=["full", "light", "memory", "sync"]`、`missing_tracepoints` 全空。

| 探针组合 | 运行编号 (`run_id`) | 请求成功数 | `target_observed` | 目标事件数 | 采集质量 (`quality`) | 跨层对齐窗口 | `offload_cost` 适用性 |
| --- | --- | --- | --- | ---: | --- | ---: | --- |
| `light` | `20261213T164122Z-gpu-only-44c846bb57` | 10/10 | `true` | 8,791 | `degraded` (`cpu_runtime.loss` 137) | — | `applicable=False` |
| `full` | `20261213T164637Z-gpu-only-3292ec4fff` | 10/10 | `true` | 10,423 | `ok` | 9 | `applicable=False` |
| `memory` | `20261213T164621Z-gpu-only-029583a743` | 10/10 | `true` | 119 | `ok` | 9 | `applicable=False` |
| `sync` | `20261213T164214Z-gpu-only-3c29d29be9` | 10/10 | `true` | 10,244 | `ok` | 9 | `applicable=False` |

- **取消与异常回收**：采集中触发 `cancel.flag` 中止后，进程正常退出，`/api/v1/integrations` 立即恢复 `busy=false`、`can_attempt=true`，后续实验无阻碍启动。

---

### 2. GPU 多算法自循环闭环验收（`opt-fd7e68902011458d850a5ddf22652b0b`）

- **配置**：`workloads/kv-reuse-pressure.jsonl`、100 请求、`gpu_kv_blocks=33`、`max_model_len=512`、`max_num_seqs=1`、`trace_profile=ebpf (light)`、`strategy=adaptive_multi`、候选 `[gpu_lru, gpu_lfu, gpu_clock, gpu_slru]`、`max_rounds=3`、`repetitions=3`、`min_gain_pct=5%`。
- **执行结果**：`status=completed`、`stop_reason=round_budget_reached`、**19/19 次实验全部成功**、**100% 配对输出一致**、**打破零轮优化死局**。

| 轮次 | 候选策略（vs 基线 `gpu_lru`） | 遥测置信度 | 基线/候选前缀块命中 | 候选 GPU 淘汰块数 | 配对 TTFT P95 增益 (%) | 控制器决策与理由 |
| --- | --- | --- | --- | ---: | --- | --- |
| Initial | `gpu_lru`（`20261213T164717Z-gpu-only-a070185591`） | `ok` | 255 | 1,858 | — | 基线建立（TTFT P95 `17.34 ms`，E2E P95 `241.69 ms`） |
| Round 1 | `gpu_lfu` | `degraded` | 255 → **388 (+52.2%)** | 1,725 | `[+3.36, -11.76, -2.02]` | `rollback` (`paired_ttft_gain_below_threshold`) |
| Round 2 | `gpu_clock` | `degraded` | 255 → 255 (0%) | 1,858 | `[+0.19, +1.29, -0.22]` | `rollback` (`paired_ttft_gain_below_threshold`) |
| Round 3 | `gpu_slru` | `ok` | 255 → **395 (+54.9%)** | 1,718 | `[-1.56, -1.26, +5.04]` | `rollback` (`paired_ttft_gain_below_threshold`) |

> **关键洞察**：在 33 块紧约束下，`gpu_lfu` 和 `gpu_slru` 稳定将前缀块命中率提升了 **52.2% ~ 54.9%**（三次重复完全一致），证明 GPU 替换策略真实生效；但由于 0.5B 模型单次 prefill 极快（TTFT P95 仅 ~17 ms），3 组配对延迟增益未全部严格超过 5%，控制器严谨执行 `rollback` 避免噪声误采纳。

---

### 3. 固定多次对照：`gpu_only` vs `cpu_lru` 与输出一致性核查（`cmp-20261213T165939-c5b3f1ce`）

- **配置**：`workloads/kv-reuse-pressure.jsonl`、100 请求、`gpu_kv_blocks=64`、`cpu_kv_blocks=72`、`trace_profile=ebpf (full)`、3 轮共 6 次实验。
- **输出一致性**：**6/6 次实验（600/600 请求）`output_digest` 完全一致（`dbffabde71`）**，未复现 CPU 卸载输出不一致问题。
- **跨层对齐与回读观测**：有效实验跨层对齐窗口 **69 ~ 82 个**；`cpu_lru` 三轮分别完成 **69 / 69 / 60 次 CPU→GPU 回读**，回读耗时 P95 为 **5.24 ~ 5.61 ms**。

| 策略/采集 | 轮次 (成功/失败) | TTFT P95 均值 (ms) | E2E P95 均值 (ms) | 输出吞吐均值 (tok/s) | 相对基线变化 |
| --- | --- | ---: | ---: | ---: | --- |
| `gpu_only / ebpf(full)` | 3 / 0 (300/300) | 17.00 | 233.96 | 110.50 | 基线 |
| `cpu_lru / ebpf(full)` | 3 / 0 (300/300) | 41.18 | 261.70 | 102.40 | TTFT `+142.2%` · E2E `+11.9%` · 吞吐 `-7.3%` |

> **结论**：在 0.5B 小模型上，CPU→GPU 搬运与轮询等待代价（单次 ~5.3 ms，叠加调度/同步开销）显著高于直接重算，因此在 0.5B 模型下关闭 CPU 卸载（保留 `gpu_only`）更优。

---

### 4. CPU 缓存算法热切换验收（`opt-ada320e33a46413bb5a985710bb6f8c3`）

- **配置**：`gpu_kv_blocks=33`、`cpu_kv_blocks=72`、`max_model_len=512`、`requests=10`、`--live --strategy adaptive_multi --policies cpu_lru cpu_lfu cpu_sieve`。
- **结果**：全程复用**单一引擎进程（`pid=19108`）**、仅加载 1 次模型；块复用分析器识别 `evicted_without_load` 并自动优先试验 `cpu_sieve`，完成无重启热切换 `lru (v0) → sieve (v1) → lru (v2) → sieve (v3) → rollback lru (v4)`，完整保留 72 块 CPU 占用槽位。

---

### 5. 采集开销基准对照（`workloads/kv-reuse-pressure.jsonl`，100 请求，`gpu_only`，每档 2 轮）

| 采集档位 | 运行编号 (`run_id`) | TTFT P95 均值 (ms) | E2E P95 均值 (ms) | 吞吐均值 (tok/s) | 内核事件数均值 | `quality` | 相对 `off` 开销 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `off` | `ae1616f02a`, `49fa7b6390` | 16.57 | 233.65 | 112.83 | — | — | 基线 |
| `sampling` | `9cf7f2c08f`, `a050fe00f2` | 16.74 | 235.65 | 110.15 | — | — | TTFT `+1.0%` · E2E `+0.9%` · 吞吐 `-2.4%` |
| `ebpf (light)` | `6d287c42ac`, `489a0f4113` | 17.03 | 240.59 | 111.36 | 65,413 | **2/2 `ok`** | TTFT `+2.8%` · E2E `+3.0%` · 吞吐 `-1.3%` |
| `ebpf (full)` | `ee6c4661ee`, `2b242ed711` | 17.29 | 240.67 | 110.37 | 78,136 | **2/2 `ok`** | TTFT `+4.3%` · E2E `+3.0%` · 吞吐 `-2.2%` |

---

## 三、Round 2 自我审计修复与复验结果（基线 `ccd9a40`）

1. **残余 `FUTEX_LOCK_CONTENTION` 彻底清零**：将 [correlator.py](file:///home/dager/操作系统比赛/collector/correlator.py) 的 Futex 判定从多线程求和升级为单次阻塞尾部延迟 `blocked_p95_ms >= 25.0 ms` 后，重跑实测：
   - `ebpf/full`（`20261213T215859Z-gpu-only-d0fb8119b4`）：`quality=ok`（10,538 事件），`primary_bottleneck=NO_RULE_TRIGGERED`（`peak_futex_p95_ms=9.91 ms`），8 个对齐窗口。
   - `ebpf/sync`（`20261213T215922Z-gpu-only-1ed3692f5c`）：`quality=ok`（10,582 事件），`primary_bottleneck=NO_RULE_TRIGGERED`（`peak_futex_p95_ms=11.06 ms`），9 个对齐窗口。
2. **2048 页环缓消除高压丢包，固定对照正式产出 `OBSERVED_REGRESSION` 决策**：将 `BPFTRACE_PERF_RB_PAGES` 提升至 `2048` 后，重跑 `gpu_only` vs `cpu_lru`（`cmp-20261213T215948-5a0fd0c9`，`ebpf/full`，3 轮 6 次 × 100 请求）：
   - **6/6 全部 `quality=ok`（零丢包）**、**6/6 输出完全一致**；
   - 正式结论：**`OBSERVED_REGRESSION`（保留基线 `gpu_only`）**，TTFT P95 `16.75 → 42.09 ms (+151.3%)`，E2E P95 `230.9 → 261.6 ms (+13.3%)`，吞吐 `111.8 → 102.6 tok/s (-8.2%)`。
   - 同时修复了降级场景的对照决策文案（`telemetry_degraded`），并在 [install.sh](file:///home/dager/操作系统比赛/collector/ebpf/install.sh) 自动化 WSL2 缺失 `kheaders` 的同步。
3. **安全边界测试与 Web 8010 活体巡检**：新增 [test_ebpf_security_lifecycle.py](file:///home/dager/操作系统比赛/tests/test_ebpf_security_lifecycle.py) 验证 `BUSY` 并发互斥、非 `launch_vllm.py` 目标拒绝、未注册探针拒绝与断连/退出回收（全量 **308/308 单元测试通过**）；实启 8010 Web 服务对 `/monitor`、`/experiments`、`/runs`、`/report` 及全部 `/api/v1/*` 接口活体巡检 200 OK 通过。

---

## 四、已知限制与后续建议


1. **小模型延迟天花板**：`Qwen2.5-0.5B-Instruct` 在 RTX 4080 上的 prefill 耗时极短（TTFT ~17 ms），因此虽然 `gpu_lfu`/`gpu_slru` 带来了 52%–55% 的真实前缀块命中提升，但在端到端 TTFT 上容易被 HTTP/调度抖动掩盖；后续答辩演示建议在更大模型（如 3B/7B）或更长共享前缀负载上复测，以放大缓存命中带来的 TTFT 收益。
2. **`ebpf/full` 高频事件偶发丢包**：在 100 请求压测中偶发 `cpu_runtime.loss` / `futex.loss`，当前控制器已支持“降级不中断探索、限制自动采纳”，后续可按 [ebpf-collector-plan.md](file:///home/dager/操作系统比赛/docs/ebpf-collector-plan.md) 推进内核侧窗口聚合模式（`aggregate`）以进一步降低高并发下的用户态传输压力。
