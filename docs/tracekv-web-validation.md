# TraceKV 后续任务与 Web 验收流程

**代码基线**　[482749b](https://github.com/visionary10086/tracekv/commit/482749b5d18a06964abaae64b975089b95a27f16) · **当前进度**　新版已提交，尚未部署验收。下文的数值均为建议输入或判定条件，实际结果请填入文末记录表。

先用一次短实验确认能采到目标线程，再比较缓存策略，最后验证自循环的采纳和回退。若目标仅为演示 eBPF，完成第 1 至 3 步即可。设计背景见 [独立特权采集进程完善方案](ebpf-collector-plan.md)。

## 1. 让网页加载新版采集服务

先打开 [实验工作台](http://localhost:8010/experiments) 和 [采集能力接口](http://localhost:8010/api/v1/integrations)。查看返回值中的 `ebpf` 对象。

| 看到的内容 | 下一步 |
| --- | --- |
| `protocol_version=2`、`access_mode=systemd`、`can_attempt=true`、`busy=false` | 在 `probe_sets` 中确认需要的组合，进入第 2 步 |
| 没有版本字段，或版本为 1 | 更新本机采集服务并重新加载 Web。旧版只支持全量组合 |
| `busy=true` | 查看监测主页，等待当前任务结束 |
| `can_attempt=false` 或所需组合缺失 | 先看 `reason` 和 `missing_tracepoints`，记录缺少的工具、权限或内核事件 |

这台机器此前使用 WSL 中的临时用户服务 `tracekv-web-8010`。如需升级，先确认没有运行中的实验、对照或优化任务，在 **WSL Ubuntu 的项目根目录** 执行以下命令。只有安装脚本需要管理员权限。

```bash
sudo sh collector/ebpf/install.sh
systemctl --user restart tracekv-web-8010.service
```

如果临时服务已随 WSL 重启消失，且 8010 端口空闲，直接用普通账号启动。原先在终端前台运行的 Web 可先用 Ctrl+C 退出。

```bash
/opt/tracekv/venv/bin/python -m tools.cli serve --port 8010
```

浏览器按 Ctrl+F5 刷新。此时页面显示“eBPF 入口就绪”，能力接口中的 `attachment_verified=false` 仍属正常。挂载和目标事件要在选定实验后确认。

## 2. 在网页上跑一次最小检查

进入 [实验工作台](http://localhost:8010/experiments)，选顶部 **单次优化**，在“核心实验参数设置”填写下表。该预设用于验证流程，不能据此选定最佳算法。

| 表单字段 | 第一次建议值 |
| --- | --- |
| 推理模型路径 | 从候选中选本机已有的 Qwen2.5-0.5B-Instruct，常用路径为 `/opt/tracekv/models/qwen2.5-0.5b-instruct` |
| 测试负载文件 | `workloads/smoke.jsonl` |
| GPU 淘汰算法 / CPU 卸载策略 | GPU-LRU / GPU-only |
| GPU KV Blocks / CPU KV Blocks | 64 / 0。GPU-only 下 CPU 输入框禁用是预期行为 |
| Trace 采集规格 / eBPF 探针组合 | `ebpf` / `light`。若只有旧版入口可选 `full`，验收新版前先完成升级 |
| 请求总数 / 并发数 / 最大生成 Token | 10 / 1 / 32 |
| 预热请求数 / 采样间隔 / 随机种子 | 1 / 250 ms / 42 |
| 确定性推理 / 三项 SLO | 本次可先不勾选，SLO 留空。正式对照时在工具链可用的前提下，两边统一启用确定性推理 |

1. 点击 **立即运行单次实验**，记下页面返回的 `run_id`。保存预设只会保存配置。
2. 点击 **返回监测主页**，或另开 [实时监测](http://localhost:8010/monitor)。顶部选择“自动追踪最新实时流”或本次 `run_id`。不要再次点击“启动优化”。
3. 展开 **实时主机资源与 KV Cache 采样波形**，查看“KV Cache 使用率与抢占趋势”旁的 eBPF 状态。预期经历等待模型、挂载中、等待目标事件、采集中、已完成。短任务可能跳过部分画面。
4. 如需中止，单次任务可在原工作台点 **停止当前实验**，也可以在监测主页点 **停止任务**。

## 3. 核实采到了谁、数据能否用于决策

进入 [运行记录](http://localhost:8010/runs)，按 `run_id` 选中本次任务。展开 **遥测统计与原始产物文件**，点文件名查看或下载。先检查前三项，再看诊断。

| 文件 | 要核对的内容 | 通过条件 |
| --- | --- | --- |
| `request_summary.json` | 成功数和失败数 | 10 条正式请求全部成功，预热单独统计 |
| `manifest.json` | `sources.sched` 中的采集方式、阶段、组合、目标和事件数 | `systemd`、`completed`、`light`，`target_observed=true` 且 `event_count>0` |
| `sched_summary.json` | `quality.status`、`quality.probes` 和 `quality.issues` | 质量为 `ok`，启用组计数可核对，未启用组标为 `disabled` |
| `sched_events.jsonl` | `tid`、`is_target`、`timestamp_ns`、`metric` | 有归属于目标会话且落在正式测量窗口内的事件 |
| `bottleneck_diagnosis.json` | `cross_layer.status`、`aligned_windows`、`missing`、`findings` | 有目标内核、KV 和首 Token 等待窗口交叠，保留可追溯的时间与请求记录 |

**判读要点**　采集流计数包含测量前后的事件，不能直接与正式窗口事件数相减推算丢失。单个内存探针没有事件可能是当前负载没有触发回收。若整个内存组合没有目标事件，用 `full` 复核。采集成功且没有异常发现是允许的，时间重叠也不能单独证明因果关系。

如采集质量为 `degraded`，先查缺失计数、解析错误和丢失差额。若任务失败，保留 `manifest.json` 中的 `error`、`logs/runner.log` 和 `logs/server-launcher.log`。先解决失败原因，再推进对照。

## 4. 分别验证四组探针与异常回收

保持模型、请求、并发和缓存配置不变，每次只切换一个组合。记录每次运行的编号。

| 组合 | 主要观察项 | 待记录 |
| --- | --- | --- |
| `light` | 调度等待、抢占等待、CPU 运行时间 | 运行编号、目标事件数 |
| `full` | 六类探针及 KV、请求时间线 | 运行编号、对齐窗口、各组计数 |
| `memory` | 缺页、直接回收和内存规整 | 运行编号、是否有目标内存活动 |
| `sync` | 调度、CPU 与 Futex 等待 | 运行编号、阻塞时段 |

另安排一次可取消的任务，在“采集中”点 **停止任务**。确认任务结束、采集入口恢复空闲、下一次可以启动。后续在隔离环境分别验证客户端断连、目标进程退出、重复启动和心跳超时，记录退出原因与资源释放情况。关闭浏览器标签页只会结束页面订阅。

## 5. 固定对照，定位 CPU 卸载的实际代价

在工作台切换到 **固定多次对照**。负载改为 `workloads/kv-reuse-pressure.jsonl`，正式请求改为 100，GPU-LRU、GPU 块数 64、并发 1、生成 24 Token、预热 1、采样 250 ms、种子 42。其余条件保持一致。

| 下方“对照轮次与多轮自动优化设置” | 填写值 |
| --- | --- |
| 对照策略列表 | `gpu_only,cpu_lru` |
| Trace 规格列表 | `ebpf`。默认的 `off,sampling` 不会挂载内核探针 |
| eBPF 探针组合 | `full` |
| 重复轮次 / 对照 CPU Blocks 预算 | 3 / 72 |

点击 **立即启动批次对照**，记下 `comparison_id`。上述组合会安排 2 种策略 × 1 种采集规格 × 3 轮，共 6 次实验。进入 [趋势与报告](http://localhost:8010/report)，切换 **对照批次** 查看。

先检查配对输出是否一致、请求是否全部成功、采集质量和实验身份是否可比。再比较 E2E P95、TTFT P95、吞吐、命中率和 CPU 回读耗时。若 CPU LRU 更慢，按慢请求的时间查看调度等待、回收和同步事件。输出不一致时保存对应请求、模型版本、参数与输出摘要，暂停收益判断。

若要单独测采集开销，把策略列表改成 `gpu_only`，Trace 列表改成 `off,sampling,ebpf`。保持同一负载重复 3 轮，共 9 次。记录增加采集后延迟、吞吐与主机资源的变化。

## 6. 验证自循环控制器

工作台选择 **长时间自动优化**，沿用压力负载和每次 100 条正式请求。第一次建议只比较 GPU 算法。选择 GPU-LRU、GPU-only、重复 3 轮、闭环最大轮次 3、显著收益阈值 5%，再点击下方 **立即启动闭环**。记下 `optimization_id`。

| 自动搜索策略 | 适用场景 | 需要留意 |
| --- | --- | --- |
| 只比较 GPU 算法 | 验证按访问特征选择 GPU 淘汰算法 | 候选范围填 `gpu_lru,gpu_lfu,gpu_clock,gpu_slru`，保持 GPU 容量固定 |
| 按监测结果选择 GPU / CPU 算法 | 验证试算和闭环使用同一套规则 | 初次可用 60 秒、2 轮、CPU 预算 72。按证据挑选候选，可能提前停止 |
| CPU 算法热切换 | 验证模型常驻期间切换 CPU 淘汰策略 | 先将 CPU 卸载改为 CPU LRU，CPU 块数填 72。只允许切换 CPU 算法 |

**先确认触发了淘汰。** 查看 `analysis.json` 中的 `gpu_cache.evicted_blocks` 和 `gpu_policy`。如果两边都没有淘汰，无法展示淘汰算法差异。仓库的 [GPU 压力配置](../configs/gpu-optimization.json) 同时使用 33 个 GPU 块和 512 的模型长度。在实验页使用 GPU 压力预设，核对模型长度为 512、GPU 块数为 33。

监测主页可 **暂停闭环**、**继续上次闭环** 或 **停止任务**。暂停在当前子实验结束后保存检查点。查看 [优化任务列表](http://localhost:8010/api/v1/optimizations)，按任务编号找到结果目录中的 `.optimizations/<optimization_id>/history.json`。

- 在「策略预评估与推荐配置试算」选择已完成的基线。点击「将本次窗口和预算用于自动优化」后确认模型、负载、基线和候选范围，再启动闭环。新测窗口与历史数据可能不同。
- 查看报告中的「监测选型依据」或 `rounds[].selection`。使用同一 `source_run_id` 和回看时长重新试算，核对 `preview`、`selected` 和 `skipped`。若没有可执行的候选，查看 `last_window`。
- 查看 `pairs`、`paired_ttft_p95_gain_pct` 和 `outcome`。默认评价器要求至少 3 组有效配对，每组 TTFT P95 改善都要严格超过设定阈值，还要满足输出一致、身份、内存和已启用的 SLO 约束。
- 查看 `best_config` 和 `stop_reason`。只有 `accept` 更新最佳配置。`rollback` 保留原配置，`inconclusive` 说明证据不足。初始采集证据不足时也可能直接结束，轮数为零。
- 固定对照的主要观察量是 E2E P95，自循环的采纳依据是配对 TTFT P95。报告中应分别标明。

## 7. 后续开发与验收清单

| 优先级 | 待完成任务 | 验收证据 |
| --- | --- | --- |
| P0 | 升级受管服务，核实普通用户权限、WSL 线程归属和异常回收 | 能力接口、四组运行编号、取消与再次启动记录 |
| P0 | 完成真实推理、KV 与内核事件关联 | 同一测量窗口内的请求编号、KV 观测、内核时间戳和目标线程 |
| P0 | 排查 CPU 卸载输出一致性 | 配对请求摘要、失败样本及复现配置 |
| P0 | 复核 GPU 淘汰、CPU 热切换与自动回退 | 实际算法、淘汰数、引擎进程记录、候选理由和最佳配置 |
| P0 | 细分跨层诊断的优化方向 | 能区分调度争用、同步等待和内存回收，并提出单变量验证方案 |
| P1 | 核对模型长度和压力负载预设 | 网页参数与仓库压力配置一致 |
| P1 | 量化采集开销，增加聚合模式及按轮次选探针 | 同一负载下的开销对照、切换原因和缺失指标说明 |
| P1 | 整理演示材料与可复现报告 | 配置、运行编号、图表、限制说明和可下载报告 |

### 每轮记录模板

| 日期 / 代码版本 | 任务或运行编号 | 负载及缓存配置 | 探针与质量 | 请求成功数 / 输出一致性 | TTFT P95 / E2E P95 / 吞吐 | 结论与下一步 |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-14 / `ccd9a40` | `20261213T215859Z-gpu-only-d0fb8119b4` | `smoke.jsonl` · 10req · GPU-LRU/64 | `ebpf/full` · `ok` (10,538 ev) | 10/10 · 单次 | 正常 / `NO_RULE_TRIGGERED` (`futex P95=9.91 ms`) | 零误报通过，8 个对齐窗口 |
| 2026-12-14 / `ccd9a40` | `20261213T215922Z-gpu-only-1ed3692f5c` | `smoke.jsonl` · 10req · GPU-LRU/64 | `ebpf/sync` · `ok` (10,582 ev) | 10/10 · 单次 | 正常 / `NO_RULE_TRIGGERED` (`futex P95=11.06 ms`) | 零误报通过，9 个对齐窗口 |
| 2026-12-14 / `aecfc24` | `20261213T164621Z-gpu-only-029583a743` | `smoke.jsonl` · 10req · GPU-LRU/64 | `ebpf/memory` · `ok` (119 ev) | 10/10 · 单次 | 正常 / `NO_RULE_TRIGGERED` | BTF 修复验证通过，9 个对齐窗口 |
| 2026-12-14 / `aecfc24` | `opt-fd7e68902011458d850a5ddf22652b0b` | `kv-reuse-pressure` · 100req · GPU=33, len=512 | `ebpf/light` · 3 轮 19 次 | 1900/1900 · 100% 一致 | 基线 `17.34 / 241.69 ms` · LFU/SLRU 命中 +52~55% | 打破 0 轮死局；TTFT 增益未超 5% 严谨回退 |
| 2026-12-14 / `ccd9a40` | `cmp-20261213T215948-5a0fd0c9` | `kv-reuse-pressure` · 100req · `gpu_only` vs `cpu_lru(72)` | `ebpf/full` (2048p) · **6/6 `ok`** | 600/600 · **6/6 一致** | `16.75→42.09 ms` / `230.9→261.6 ms` / `111.8→102.6 tok/s` | 正式判定 `OBSERVED_REGRESSION`，保留 `gpu_only` |
| 2026-12-14 / `aecfc24` | `opt-ada320e33a46413bb5a985710bb6f8c3` | `live-cpu` · 10req · GPU=33, CPU=72 | `sampling` · 单进程 `pid=19108` | 70/70 · 一致 | 识别 `evicted_without_load`，热切 `lru↔sieve(v0..v4)` | 单次加载热切换与安全回退验证通过 |
| 2026-12-14 / `aecfc24` | 开销对照（8 次 100req，详见验收报告） | `kv-reuse-pressure` · 100req · GPU-LRU/64 | `off / sampling / light / full` | 800/800 · 一致 | `full` 相对 `off`：TTFT `+4.3%` / E2E `+3.0%` / 吞吐 `-2.2%` | 全量 eBPF 端到端开销低且 `2/2 ok` |
