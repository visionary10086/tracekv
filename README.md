# TraceKV · 大模型 KV 缓存性能追踪与策略优化平台

TraceKV 在 Linux 上关联请求延迟、KV 缓存事件和内核指标，提出候选策略，再用配对实验决定是否采纳。可从 Web 工作台或命令行运行。

| 查阅内容 | 入口 |
| --- | --- |
| 工程与环境 | [安装、运行与复现](docs/submission.md) · [基础依赖](requirements-mvp.in) · [推理环境锁定版本](requirements-linux.lock) |
| 设计与验证 | [模块设计、实现重点与同类项目对比](docs/submission.md#设计与实现) · [早期设计文档](docs/KVCache性能追踪与策略优化平台_设计文档.md) · [功能与性能测试](docs/submission.md#功能与性能测试) |
| 开发过程 | [阶段记录与对应提交](docs/submission.md#开发过程) · [协作计划](docs/两周完整Demo计划与Git协作_2026-11-12.md) · [GitLab 提交历史](https://gitlab.eduxiji.net/T2026102699912710/project3331747-415419/-/commits/main) |

仅复核实测数据时，在仓库根目录运行 `python evidence/20261216-handbook/verify.py`。只用 Python 标准库，无需模型或 GPU。脚本会校验 9 组对照的 1,800 条请求，重新计算首 token 延迟、端到端延迟和输出吞吐量。

## 系统性能与收益复核

在仓库根目录执行 `python -m tools.validation_workloads`，刷新实验工作台即可选择下列负载。生成文件已加入忽略列表，实验仍记录负载 SHA-256。每份按顺序运行 100 条，固定模型、思考开关、并发、容量和预热。建议 Qwen3 关闭思考，上下文 512、GPU 33 块、并发 1。每个场景单独跑至少三对，保留失败和无改善结果。

| 文件 | 检验内容 | 建议 max_tokens |
| --- | --- | ---: |
| verify-distinct.jsonl | 100 个不同前缀，检查没有热点时的开销 | 16 |
| verify-hot.jsonl | 两个热点占 80%，其余输入分散 | 16 |
| verify-shift.jsonl | 第 51 条起改用另一组热点 | 16 |
| verify-decode.jsonl | 输出 80 个连续整数，检查长回答完整性和首段之后的耗时 | 384 |

正式自动采纳要求同并发，每对 TTFT P95 改善均超过设定门槛。任何一对 E2E P95 上升超过 5%、请求或输出吞吐下降超过 5%，均保留基线。固定多次对照仍以 E2E P95 为主，同时检查 TTFT 和吞吐。停止原因必须为 `stop`，输出非空且逐请求一致。负载可提供 `expected_output` 做逐字校验，该字段不会传给模型。没有标准答案时不能据此证明语义正确。

调度器在分配或重新使用块时记录在用峰值，定时采样仍用于观察趋势。前缀指纹取聊天模板编码后的前 128 个 token，短输入取全文，重复次数不能代替命中率。内核等待须与至少两个慢请求的首段等待在至少两个窗口中重叠，才触发并发诊断。降低并发的结果只用于诊断。报告按输入长度列出首段等待总和与首段之后的时间，后者仍含网络及收尾。历史手册负载只输出两个 token，结果限于该场景。

## 自优化演示

打开 [离线实测回放](app/static/demo.html)，或在服务主页点「实测回放」进入 `/demo`。可自动播放，也可用左右方向键分步讲解。页面内含数据，无需联网或启动 GPU。

1. **监测与选型**。第一组 GPU 基线窗口有 86 次用例重访，本地命中率 9.2%。当时按用例编号统计，首选 CPU LRU。回放保留历史选型，不能用作现行验收依据。
2. **对照与评估**。切换吞吐量和首 token P95。三组共 600 个请求成功，300 对短输出一致。吞吐都提高了，首 token P95 却分别增加 11.63%、13.59%、29.04%。采纳要求每组首 token P95 改善率都严格超过 5%，本例保留 GPU LRU。
3. **现场验证**。在实验工作台选 Qwen3-8B-AWQ，点「加载 Qwen3 8GB 自动优化预设」，核对并启动。预设使用 `kv-reuse-strict.jsonl`，关闭思考，要求按逗号分隔输出 1 到 12。默认上下文 512、GPU 33 块、CPU 候选预算 72 块、并发 1、每次 100 个请求、最多生成 64 token。加载预设不会修改已保存的主页配置。现场选型会随监测变化。

自定义 Qwen3 实验可单独勾选关闭思考，预热和正式请求使用相同设置。并发容量提示按最长输入和输出上限估算，未扣除共享前缀，超出建议仍可做压力测试。新旧负载和不同思考设置应分开对照。历史回放使用原始短输出数据。

回放将 2026-12-14 的六次独立运行按相邻时间配对，用当前窗口试算及成对评估函数复盘。它没有在后台执行新的闭环，也不能推断长输出一致性。保留本机原始归档时，可以在项目根目录用 TraceKV 的 Linux 环境重新导出。

```bash
python -m tools.export_demo work/offload-check-1214/after app/static/demo.html
```

## 早期小模型基线（2026-11-01）

- 环境：WSL 2 Ubuntu 24.04、RTX 5070 Laptop GPU、vLLM 0.11.2、PyTorch 2.9.0+cu128。
- 模型：Qwen2.5-0.5B-Instruct，修订 `7ae557604adf67be50417f59c2c2f167def9a775`；模型权重不包含在仓库中。
- 并发 1、2、4 各三轮，每轮 30 次正式请求，共 270/270 成功。原始结果见 `results/20261101-wsl-02/`，解释和限制见 [阶段测试报告](docs/队长阶段测试报告_2026-11-01.md)。
- 这些是短提示小模型基线，缓存状态未重置；没有验证 eBPF 开销、真实 KV 迁移或长上下文性能。

## 在工作台切换本地模型

打开 [实验工作台](http://127.0.0.1:8010/experiments)，在「推理模型」选择 Qwen 或 Gemma 4 E4B。工作台会扫描模型根目录（默认 `/opt/tracekv/models`，可设置 `TRACEKV_MODEL_ROOT`）中的 Hugging Face 模型目录，以及根目录和一级子目录中的 GGUF 文件。切换模型不会覆盖主页预设，点击「保存为主页启动预设」才会保存。

Gemma 4 E4B GGUF 使用本地 llama.cpp b12359。若安装位置不同，将 `TRACEKV_LLAMA_SERVER` 指向可执行的 `llama-server`。选择 GGUF 后默认使用短负载和普通采样。每个并发槽的上下文长度决定缓存预算，仅支持单次实验。vLLM 专用的淘汰策略、CPU 卸载、块预算和多轮优化仍需选择目录模型。未采集到的 KV 占用率和前缀命中率保留为空。

### Qwen3-8B-AWQ 在 8 GB 显卡上的自动对照

把 [Qwen3-8B-AWQ](https://huggingface.co/Qwen/Qwen3-8B-AWQ/tree/4da05a8edb55c6046cce958586c33b61da07bb79) 的完整目录放在 `/opt/tracekv/models/Qwen3-8B-AWQ`。工作台选择该模型，点击「加载 Qwen3 8GB 自动优化预设」，再启动对照。预设使用单并发、512 上下文、每次 100 个正式请求、关闭思考、最多生成 64 token。命令行示例和热切换配置也使用 64 token，负载为 `kv-reuse-pressure.jsonl`。原有主页预设需主动保存才会更改。

正式多策略任务从当前基线开始。控制器读取最近 60 秒的连续采样，优先选择监测推荐的策略。有效窗口没有推荐或候选不足时，从允许列表中补选，参考同配置、同实验身份的历史正式收益排序。窗口无效时先补采，仍无效就停止。内存余量、输出一致性、实验身份、策略生效和采集质量检查仍然有效。

每轮默认最多试跑两个候选。每个候选与基线在原负载开头各跑 30 条。通过输出与性能保护检查后，首段 P95 改善最大的候选进入全新三组正式对照。短样本不计入正式评估。只有正式通过才更新任务里的最佳配置。快速探索仍只更新暂优配置。热切换保持原 CPU 块数。

工作台默认最多 12 次子实验。首次基线占 1 次，正式三对预留 6 次。总次数为 7、9、11 时，分别允许额外试跑 0、1、2 个候选。重建、补采也消耗次数。预算不足时报告剩余次数和缺口。时间上限可能在运行中途终止实验，未完成的轮次不作为回退。CLI 可用 `--screen-candidates 0` 关闭主动试跑，`--max-runs` 与 `--max-seconds` 限制总次数和时间。

非热切换任务的初始回答出现长度截断或思考未闭合时，控制器在可用的本地分词器与上下文容量允许范围内重建基线。必要时关闭 Qwen3 思考，按 32、64、128 等档位逐步增加生成上限。默认最多自动扩至 128，可用 `--auto-token-limit 0` 关闭。新基线和正式对照固定相同生成参数，原始失败记录保留。示例命令如下。

```bash
/opt/tracekv/venv/bin/python -m tools.optimize --config configs/qwen3-8b-awq.json \
  --strategy adaptive_multi --window-seconds 60 --gpu-policies gpu_lru gpu_lfu gpu_clock gpu_slru \
  --policies cpu_lru cpu_fifo cpu_lfu cpu_clock cpu_sieve cpu_random cpu_lru2 \
  --cpu-budgets 72 --max-rounds 2 --repetitions 3 --max-seconds 2400 \
  --screen-candidates 2 --max-runs 12 --auto-token-limit 128
```

单 GPU 下，这个模型的 FP16 KV 每块占 2.25 MiB，33 块包含一个保留块，可容纳 512 个 token。启动器显式设置 KV 字节数，另需为权重和运行时留出显存。其他模型沿用原启动参数。工作区有未提交改动、同一请求的输出不一致或样本不够时，优化器不会采纳候选。只想验证 CPU 热切换时可用 `configs/qwen3-8b-awq-live.json` 配合 `--strategy adaptive_multi --live`。

试算后可将窗口和 CPU 预算带入自动优化，模型、负载和基线仍取自当前表单。启动后重新测量，采纳后分析胜出的候选，回退后分析本轮最后一组基线。普通多策略模式使用采样或 eBPF，缺少连续有效采样时停止。查看报告的「监测选型依据」可核对首选、实际候选及跳过原因。单个回载耗时告警不能证明关闭卸载更快，控制器还会核对总命中率和块复用。热切换固定 CPU 容量，跳过需要重启的建议，内存充足时可继续验证有证据的 CPU 替代算法。

## Linux 可视化监测平台

首次演示、采集验收、策略对照和后续开发任务见 [TraceKV 后续任务与 Web 验收流程](docs/tracekv-web-validation.md)。

在 Linux 仓库根目录运行：

    /opt/tracekv/venv/bin/python -m tools.serve_platform

从项目父目录用 PowerShell 启动时，可显式指定仓库路径。在另一个 PowerShell 窗口打开页面，退出服务时回到启动窗口按 Ctrl+C。

```powershell
$repo = (Resolve-Path '.\project3331747-415419').Path
wsl.exe --cd "$repo" --exec /opt/tracekv/venv/bin/python -m tools.serve_platform --port 8010
```

```powershell
Start-Process 'http://127.0.0.1:8010/monitor'
```

如果 8010 已由 TraceKV 使用，可直接打开页面。打开 http://127.0.0.1:8010/monitor ，查看 GPU / CPU / PSI / I/O / KV 实时指标与曲线，启动与停止真实推理实验，
检查逐请求记录、原始采样及报告。页面离线可用，无需 Node 构建。
本版提供 eBPF 接入、可选受管采集与自动重复对照；真实内核挂载取决于本机工具和权限，具体范围见 [平台使用说明](docs/Linux监测平台_使用与验收.md)。

### 普通用户使用 eBPF

在启用 systemd 的 Ubuntu 或 WSL 中，用运行 Web 的账号进入仓库根目录，首次执行以下安装命令。

```sh
sudo apt-get install bpftrace
sudo sh collector/ebpf/install.sh
```

之后用普通用户运行 `/opt/tracekv/venv/bin/python -m tools.cli serve --port 8010`。在实验工作台选择 `ebpf`，预热完成后才会启动内核采集。`GET /api/v1/integrations` 中的 `ebpf.access_mode=systemd` 和 `can_attempt=true` 表示入口就绪，实际挂载结果见本次实验的 `manifest.json`。

本机套接字只对安装时指定的账号开放。受管服务只执行安装到 `/usr/local/lib/tracekv` 的固定探针，采集范围限于该账号启动的推理会话。更新探针或受管服务后，重新执行安装脚本。停用入口可执行 `sudo systemctl disable --now tracekv-ebpf.socket`。

新版服务支持 `full`（全量）、`light`（调度与 CPU）、`memory`（缺页、回收与规整）和 `sync`（调度、CPU 与 Futex）。可在实验工作台选择，或在 JSON 配置中加入 `"trace_profile": "ebpf", "ebpf": {"probe_set": "light"}`。不指定组合时默认使用 `full`。

升级旧版时，在没有运行中采集任务的情况下重新执行 `sudo sh collector/ebpf/install.sh`，然后重启普通用户 Web 服务。旧版入口仅支持 `full`。新版的 `GET /api/v1/integrations` 返回 `ebpf.protocol_version=2` 及当前内核可用的 `probe_sets`。采集阶段、目标事件和计数核对结果见 `manifest.json` 的 `sources.sched` 与 `sched_summary.json`。设计与验收清单见 [独立特权采集进程完善方案](docs/ebpf-collector-plan.md)。

## 统一实验命令

页面与命令行共用同一套配置校验、run_id 和目录创建逻辑。在 Linux 仓库根目录：

    /opt/tracekv/venv/bin/python -m tools.run_experiment --config configs/smoke-gpu-only.json
    /opt/tracekv/venv/bin/python -m tools.run_experiment --config configs/smoke-cpu-lru.json

在实验配置中设置 `"trace_profile": "ebpf"`，受管实验会在预热后启动 `telemetry_full.bt`，同时采集 CPU 调度与运行时间、缺页、直接回收、内存规整和 Futex 等待事件。原始事件只保存目标推理线程的数据，汇总写入 `sched_summary.json`，并进入时间对齐、瓶颈诊断和决策记录。`manifest.json` 的 `sources.sched` 记录探针集合、事件数和失败原因；此档位需要 Linux 上的 `bpftrace` 及挂载权限。

启动时打印 run_id 与结果目录；可用 --results-dir 指定结果根目录。示例使用本机默认模型路径，其他机器需在 JSON 中设置 model_path。失败与停止也保留清单和报告。

结果包含 manifest.json、summary.json、逐请求与原始采样、aligned_snapshots.jsonl、bottleneck_diagnosis.json 和 report.md。调查提示为可解释的静态阈值，尚未校准分类准确率，不能当作因果证明或策略收益结论。

## 跨层诊断、自动优化与离线报告

在 Linux 项目根目录可先用短配置验证入口：

    python -m tools.optimize --config configs/smoke-gpu-only.json --max-rounds 1
    python -m tools.report results/<run_id>
    python -m tools.report results/.optimizations/<optimization_id>

### 固定容量热切换

    python -m tools.cli optimize --config configs/live-cpu.json --live --strategy adaptive_multi --policies cpu_lru2 cpu_lfu cpu_sieve

`adaptive_multi` 会在允许的 CPU 算法中决定先试哪一个。正式测量期间，`kv_block_events.jsonl` 按块记录写入、回读、淘汰和每次前缀查询的首个未命中块。可以在 `analysis.json` 的 `block_reuse` 中核对计数和排序理由。

| 实际观察到的现象 | 优先试验 |
| --- | --- |
| 窗口前后两半都是同一小批块贡献了至少一半的回读 | LFU |
| 至少一半的块只回读一次，同时有反复回读的块刚被淘汰又被需要 | LRU-2 |
| 大部分重复回读间隔很短 | LRU。如果准备写入的 CPU 时间达到窗口时长的 2%，先试 CLOCK |
| 回读集中在新写入的块上，且未观察到淘汰后的再次未命中 | FIFO |
| 至少观察到 8 个完整的块驻留周期，其中至少 75% 的块从写入到淘汰都没被回读 | SIEVE |
| 样本足够，但没有出现上述规律 | Random，作为对照 |

单项监测规则的建议保留在原始报告中。多策略控制器结合窗口内总命中率和回载成本决定是否对照 GPU-only。热切换无法执行 GPU-only 且没有其他安全可用的候选时，停止原因为 `gpu_only_comparison_requires_restart`。主机内存不足会阻止新的 CPU 候选，严重跨层干扰会暂停选型。候选仍需通过重复对照才能成为最佳配置。

也可在实验工作台选 CPU 缓存策略和正数块预算，再选“CPU 算法热切换”。每次连续运行只加载一次模型。初始策略为基线，控制器在请求窗口之间等待迁移结束，切换淘汰算法并核对引擎返回的版本。LRU-2 优先淘汰未被重复加载的块，其余按倒数第二次加载的先后排序。

此模式固定启动时的 CPU、GPU 块数，忽略候选容量列表。窗口共享缓存，回退只恢复算法，不能找回已淘汰的块。暂停或结束会释放服务，恢复任务时重新加载。示例每窗口 10 条请求用于检查流程，正式收益验证仍需独立冷启动对照。

优化器运行一次基线后，从实测规则结果选择候选。用 `--cpu-budgets 72 96` 限定 CPU 块预算，用 `--max-rounds` 限定候选次数。每次对同一负载随机安排基线和候选顺序，以各轮 TTFT P95 评价。正式评价请在配置中设定至少 100 个请求，可配置 SLO。默认至少三组成对实验，每组改善均超过 5%，且请求输出、模型、工作负载、代码版本、主机内存和 SLO 检查通过，才接受候选。小样本用于验证流程。每个任务的 `history.json` 保存最佳配置、每次选择的理由、运行 ID 和配置差异。

正式测量窗口内，跨层诊断按采样间隔对齐目标线程等待、KV 占用或已完成的 CPU 回读，以及请求等待首 token 的区间。记录见 `bottleneck_diagnosis.json` 的 `cross_layer` 字段。时间重叠用于提出下一次受控实验；整机范围、缺失数据和可用的丢失计数分别保留。受管采集需使用 `trace_profile: ebpf` 并具备 bpftrace 与内核权限，也可通过现有 API 导入真实批次后重算。

单次实验、多轮对照和优化任务均生成 `report.md` 和可离线查看的 `report.html`。可以用 `python -m tools.report <结果目录>` 从保存的数据重新生成两种报告。手工对照支持在 `PUT /api/v1/comparisons/{comparison_id}/decisions/{profile}` 提交 `{"outcome":"rollback","reason":"保留基线的原因"}`，也支持 `accept`。相同请求可重试。用同一路径的 GET 可读取当时的完整记录。

### 优化任务控制与恢复

在 WSL 中使用项目默认的 `results`，或用 `TRACEKV_RESULTS_DIR` 指定持久化目录。CLI 的 `--results-dir` 优先。需要长期保留的实验请放在持久化目录，WSL 清理临时文件后，旧的 `/tmp` 路径可能失效。

    python -m tools.cli optimize --config configs/smoke-gpu-only.json --max-rounds 2 --max-runs 13 --max-seconds 3600
    python -m tools.cli optimize --list
    python -m tools.cli optimize --status latest
    python -m tools.cli optimize --pause <任务ID>
    python -m tools.cli optimize --resume <任务ID>
    python -m tools.cli optimize --cancel <任务ID>
    python -m tools.cli report --optimization-id latest --include-runs

在另一个终端控制运行中的任务。暂停会等当前实验完成，取消会请求当前进程退出。恢复会验证已记录的实验身份和文件摘要，沿用已保存的重复顺序，跳过已完成的有效实验。已取消和已完成任务为终态。旧版历史支持查看和重建报告，恢复需要第 2 版检查点。`latest` 取最近写入的历史文件。指定 ID 时只查找该任务。

Web 与 CLI 共用结果目录。用 `POST /api/v1/optimizations` 启动，正文示例为 `{"config":{"requests":3},"options":{"max_runs":1}}`。用 `GET /api/v1/optimizations` 列出任务，`GET /api/v1/optimizations/{id}` 读取详情。对该地址追加 `/pause`、`/resume` 或 `/cancel` 并发送 POST 可控制任务。

扩展接口位于 `policy/optimization.py`。在运行控制器的 Python 进程中用 `register_monitor(name, analyze)` 注册监测函数，它接收分析记录，返回可序列化的字典。用 `register_strategy(name, propose, evaluate)` 注册策略。候选函数接收当前配置、含 `monitor_results` 的分析记录和 CPU 块预算列表，返回缓存配置变更与理由。评价函数接收成对实验及收益门槛，返回决定、理由和各轮改善百分比。决定支持 `accept`、`rollback`、`inconclusive` 和 `stop`。选择算法使用 `--strategy` 和 `--monitors`，恢复进程须注册同名实现。新替换算法还需匹配推理后端支持的配置。

## MVP v0.1 联调接口

已提供统一快照、Linux `/proc` 可用内存采样、vLLM `/metrics` 的 KV 窗口指标适配、演示规则和 FastAPI 两个接口。当前可运行接口见 [MVP v0.1 接口文档](docs/interfaces.md)；下一轮三人联调的数据、目录、时间和验收约定见 [联调接口规范 v0.2](docs/联调接口规范_v0.2.md)（实施协议，部分接口尚未实现）。[模拟快照](contracts/sample_snapshot.json)只用于接口测试。

```bash
python -m pip install -r requirements-mvp.in
python -m collector.demo
python -m policy.demo < contracts/sample_snapshot.json
python -m uvicorn app.main:app --host 127.0.0.1 --port 8010
```

打开 `http://127.0.0.1:8010/docs` 测试 `GET /api/v1/snapshot` 和 `POST /api/v1/policy/evaluate`。若本地 vLLM 服务正在运行，启动 API 前设置 `TRACEKV_VLLM_METRICS_URL=http://127.0.0.1:8000/metrics`。未采到的指标明确为 `null`，不会冒充真实 KV 或 GPU 数据。

## 目录

| 路径 | 内容 |
| --- | --- |
| `tools/` | 环境检查、vLLM 启动、流式基线客户端、WSL 测试批次 |
| `app/`、`collector/`、`engine/`、`policy/`、`contracts/` | Web 工作台与 API、采集、推理适配、优化策略与数据契约 |
| `workloads/` | 短提示、重复访问、共享前缀与压力负载 |
| `tests/` | 采集、策略、平台、报告和前端回归测试 |
| `results/` | 成功批次的逐请求记录、指标、服务日志和 GPU 采样 |
| `evidence/` | CUDA、环境和模型文件校验记录 |
| `docs/` | 设计、分工与阶段测试报告 |

## 本机复现

在 Ubuntu 24.04 WSL 中准备 NVIDIA GPU 可用的 Python 3.12 环境，安装 `requirements-linux.lock` 中的固定包版本，并取得上述模型修订。具体依赖以 `results/20261101-wsl-02/server/requirements_actual.txt` 为准。不要在 WSL 中另装 Linux 显示驱动。

```bash
python -m unittest discover -s tests -v
python tools/preflight.py --out /tmp/tracekv-environment.json
python tools/run_wsl_baselines.py \
  --model /path/to/Qwen2.5-0.5B-Instruct \
  --version 0.11.2 \
  --out results/<new-run-id>
```

测试入口仅监听本机 `127.0.0.1`，执行 1 次冒烟和 9 轮基线，最后关闭其启动的服务。输出目录必须是新目录。GPU 采样来自整卡 `nvidia-smi`，包含其他进程占用；客户端 TTFT 包含网络和客户端开销。详见阶段报告。

## CPU LRU 对照

在同一 Linux 环境下准备上述本地模型。脚本分别冷启动 GPU-only 和 CPU LRU 两组服务，两组使用相同的 33 个 GPU KV 块预算。CPU LRU 组通过 vLLM 0.11.2 的 `OffloadingConnector` 启用原生 LRU，默认使用 72 个 CPU KV 块。两组都先填入较早的前缀，再执行种子请求、两条不同前缀的压力请求和种子重访。

```bash
python tools/run_kv_lru.py \
  --model /path/to/Qwen2.5-0.5B-Instruct \
  --out results/<new-run-id>
```

`comparison.json` 中的验收条件包括观察到 CPU 淘汰、重访时 CPU 外部前缀命中、重访前完成的 GPU→CPU 作业、重访期间完成的 CPU→GPU 作业和两组输出一致。命中与查询以 token 计数增量记录。迁移次数按方向统计完成的作业，耗时为 worker 提交到观察到完成的间隔，包含等待和轮询。CPU 占用是已占用块位，包含写入中的预留。GPU 占用是在用比例的采样峰值。每组目录保存逐请求记录、原始指标快照和服务配置，CPU LRU 组另存迁移与占用事件。该对照验证 CPU 层是否改变真实请求的缓存行为。评估淘汰算法差异时需要固定 CPU 容量。

WSL 上的 RTX 4060 实测中，两组各完成 5 次请求，输出一致。CPU LRU 组在目标重访中命中 240 个外部前缀 token，完成 15 个 GPU KV 块的回读。逐请求、迁移和占用事件见 [实测证据](evidence/20261109-cpu-lru-02.json)。

## 缓存算法与监测规则

缓存替换已提供 FIFO、LRU、LFU、CLOCK、SIEVE 和 Random；时序检测提供 SMA、EWMA、MAD、CUSUM 和 M-of-N。配置、工业实践来源与对照入口见 [算法说明](docs/cache-and-detection-algorithms.md)。

KV 监测支持五项独立规则、AND / OR 组合与自定义条件，自动写入报告并导出下一轮检测配置。使用方式与论文依据见 [KV 监测说明](docs/kv-monitoring.md)，组合样例见 [监测配置](configs/kv-monitoring.json)。

共享前缀实测数据与复核脚本见 [12 月 16 日实验归档](evidence/20261216-handbook/)。

## 参考

- [vLLM 0.11.2 GPU 安装文档](https://docs.vllm.ai/en/v0.11.2/getting_started/installation/gpu/)
- [Qwen2.5-0.5B-Instruct 模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) 

## 页面与模块接口

- 实时监测：http://localhost:8010/monitor
- 实验工作台：http://localhost:8010/experiments
- 运行记录：http://localhost:8010/runs
- 缓存策略与 eBPF 明确接口：[接口文档](docs/interfaces.md)、[机器可读契约](contracts/platform-interface-v1.json)。
- 在线交互文档：http://localhost:8010/docs；接口版本 1.0。

三块内容是独立页面。eBPF 接收与报告接口已提供，本机内核采集器仍需独立准备；收到数据不代表当前正在实时采集。

## 实验闭环更新

共享实验上下文、采集档位、SLO、时间线、多轮对照与建议追溯见 [实验平台闭环](docs/platform-workflow.md)。

本轮真实验收：12/12 实验、36/36 请求成功；仍属短负载功能测试。见 [平台闭环验收](docs/平台闭环验收_2026-11-21.md)。
