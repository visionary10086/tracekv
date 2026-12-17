# TraceKV 工程设计与验收

**啊对对队 · 操作系统应用开发 · 2026 年 12 月 18 日**

TraceKV 要回答一个具体问题：改变 KV 缓存策略后，用户能否更早看到第一个 token？工程从 Linux 调度测量和推理基线起步，逐步加入缓存块事件、跨层诊断和重复对照。命中次数用来解释性能变化，实际采纳取决于成对测量。下文区分已实现功能、历史实验和待验证条件。

## 安装与运行

从仓库根目录运行。后端是 Python，前端直接加载静态文件，无需打包。Linux 或 WSL 2 下可用 Python 3.12 建立基础环境。前端测试另需 Node.js，提交前使用 Node.js 24。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-mvp.in
python -m unittest discover -s tests -q
node --test tests/test_frontend.cjs
python evidence/20261216-handbook/verify.py
python -m tools.serve_platform --port 8010
```

打开 [实验工作台](http://127.0.0.1:8010/experiments)。只看离线演示可直接用浏览器打开 [demo.html](../app/static/demo.html)，其中回放的是 12 月 14 日的 CPU 卸载实验。下文的 12 月 16 日 GPU 策略对照另有独立归档。

实机推理需要可用的 NVIDIA GPU 和驱动。请在独立 Python 3.12 环境中用 `python -m pip install -r requirements-linux.lock` 安装推理依赖，参考 [版本约束](../requirements.in) 与 [环境检查脚本](../tools/preflight.py)。模型权重需单独准备。默认模型根目录是 `/opt/tracekv/models`，可通过 `TRACEKV_MODEL_ROOT` 调整。受管 eBPF 另需 systemd、bpftrace 和相应内核支持，安装与停用步骤见 [平台说明](../README.md#普通用户使用-ebpf)。普通采样实验不依赖受管探针。

## 设计与实现

```text
工作台 / CLI → 配置校验与调度 → 推理服务 ← 流式请求
                     ↓             ↓
                   运行清单     请求、KV 块、内核事件
                     ↓             ↓
                   报告 ← 配对评估 ← 窗口分析与候选选择
                             ↓
                     采纳、回退或证据不足
```

| 模块 | 关键设计与实现 |
| --- | --- |
| 工作负载与测量 | [benchmark.py](../tools/benchmark.py) 解析流式响应，以首个非空内容块计时。保留请求编号、用例编号、完成原因和输出，避免把网络分块当作 token。 |
| 推理与缓存 | [engine](../engine/) 适配 vLLM 和 llama.cpp。GPU 淘汰和 CPU 卸载实验使用 vLLM。[GPU 索引](../policy/gpu.py) 将 SLRU 划分为试用区和保护区，命中过的块在释放时进入保护区，减少一次性扫描对热点前缀的挤出。 |
| 操作系统采集 | [collector](../collector/) 采集系统和 GPU 指标。[受管服务](../collector/ebpf/ebpf_service.py) 将特权探针与普通用户 Web 服务分开，按会话采集。[质量检查](../collector/quality.py) 标记丢失和观测不足。 |
| 诊断与候选 | [跨层分析](../app/cross_layer.py) 对齐请求、缓存和内核观测。[窗口规则](../policy/window_advice.py) 根据复用、压力与迁移成本选候选。窗口内共现只能提供诊断线索，无法单独证明某次调度导致某条请求变慢。 |
| 对照与决策 | [任务控制器](../app/optimization.py) 保存进度和每轮配置。[正式配对评估](../policy/optimization.py) 核对实验身份、成功请求、输出摘要及策略生效情况。快速探索与正式采纳分开，避免把单次波动当作可靠改善。 |
| 展示与追溯 | [Web API](../app/main.py) 和 [CLI](../tools/cli.py) 共享实验目录。[报告](../tools/report.py) 保留基线、候选、评估理由与运行编号。任务决策和单次建议分开展示，便于重查。 |

### 与同类项目的对比

[原设计第 8 节](KVCache性能追踪与策略优化平台_设计文档.md) 列出了参考项目与资料。这里按工程任务比较能力范围，未在相同硬件上对第三方项目做速度排名。

| 对照对象 | 适合回答的问题 | TraceKV 在本项目中采取的做法 |
| --- | --- | --- |
| PyTorch Profiler / Kineto | CPU 与 GPU 上哪些算子耗时较多 | 用请求时间线、缓存块和调度事件定位可疑窗口。需要定位具体算子时仍需算子级分析工具。 |
| LMCache | 如何复用或分层管理 KV 数据 | 固定模型、负载与块预算，比较替换和卸载策略。实测对照基线为同一 vLLM 环境的 GPU LRU。 |
| Holistic Trace Analysis | 已有轨迹中存在哪些性能差异 | 将观测结果用于提出下一组候选，并把正式尝试的采纳或回退理由与运行编号一起保存。 |

## 功能与性能测试

提交前从 `29abe98` 的干净副本运行 Python 单元测试，WSL 下 420 项通过。Windows 上运行前端测试，13 项通过。覆盖配置校验、采集生命周期、缓存替换、异常恢复、优化判定与界面状态等。以下 GPU 和 eBPF 数值取自归档，提交时只复核数据，未重新运行硬件压测。

### 何时回退

[12 月 14 日验收报告](acceptance-report-2026-12-14.md) 记录了四组探针和取消恢复测试。四组均观察到目标事件，其中一次 light 采集出现事件丢失。Qwen2.5-0.5B 的 GPU 对照中，SLRU 前缀块命中从 255 增至 395，三组首 token 延迟改善率分别为 −1.56%、−1.26%、+5.04%。只有一组超过 5%，控制器保留了 LRU。

### 何时采纳

12 月 16 日的代码版本为 `70d0e1c`，环境为 WSL 2、Python 3.12.3、vLLM 0.11.2、Qwen3-8B-AWQ。[共享手册负载](../workloads/kv-handbook-wide.jsonl) 含 80 个用例，每次按顺序循环发出 100 个正式请求，另预热 1 次。并发为 1，GPU 65 块，CPU 0 块，上下文 1,024，输出上限 16，关闭思考，采样间隔 250 ms。

三次任务各先测一次初始基线，再做三组 LRU 与 SLRU 对照。下表只统计九组配对，共 18 次运行、1,800 条成功请求，排除初始基线和预热。每对只改变 GPU 淘汰策略。

| 指标 | LRU 中位数 | SLRU 中位数 | 配对改善率中位数 |
| --- | ---: | ---: | ---: |
| 首 token 延迟 P95 | 503.25 ms | 137.21 ms | 降低 72.07% |
| 端到端延迟 P95 | 529.86 ms | 172.26 ms | 降低 67.96% |
| 成功输出吞吐 | 10.08 token/s | 14.12 token/s | 提高 41.72% |
| 每次运行的前缀块命中数 | 50 | 628 | — |
| 每次运行的淘汰块数 | 1,459 | 879 | — |

先在每次运行内计算 P95，再取各策略九次运行的中位数。改善率按每对分别计算后取中位数，延迟用 `(基线 − 候选) / 基线`，吞吐用 `(候选 − 基线) / 基线`。九组首 token 延迟改善率在 70.60% 至 80.80% 之间，三次任务均采纳 SLRU。

**适用范围**　900 对请求均输出 `OK` 并正常停止，每条输出 2 token。该负载刻意重复长前缀，结果只说明这种短输出、单并发条件下的表现。用例编号重复也不能直接当作物理块命中。长回答质量、多用户并发和其他模型仍需独立验证。两次验收的机型、模型、负载与采集模式不同，不能跨表计算加速比。

### 如何核对

[实验目录](../evidence/20261216-handbook/) 保存任务请求体、决策与运行清单的关键字段、逐请求数据和配对汇总。离线脚本从请求重新计算延迟分位数和吞吐，核对负载摘要、配对输入、输出、块计数和采纳阈值。块计数来自运行清单，不从请求推算。保留原始负载文件换行格式，避免改变 SHA-256。

在已准备好模型的推理环境启动上述 Web 服务后，可从仓库根目录发送同一份 [请求体](../evidence/20261216-handbook/experiment.json)。如安装路径不同，先把 JSON 复制到仓库外修改模型路径，并让服务的模型根目录与之对应。保持代码工作区干净。

```bash
curl -fsS -H 'Content-Type: application/json' \
  --data-binary @evidence/20261216-handbook/experiment.json \
  http://127.0.0.1:8010/api/v1/optimizations
```

每次提交创建一个任务。完成后在「趋势与报告」按返回的任务编号查看每轮候选、配对结果和结论。重现实验时顺序执行三次，保留每次结果。候选由当次观测决定，可能与归档不同。

## 开发过程

| 阶段 | 变更与证据 | 历史提交 |
| --- | --- | --- |
| 11 月 1 日 | [项目分工](项目初步计划与三人分工.md)、[小模型基线](队长阶段测试报告_2026-11-01.md) | `d5bb750`、`ad0dc2c` |
| 11 月 4 至 9 日 | [调度延迟和开销](调度延迟实验与开销评估报告_2026-11-04.md)、[CPU LRU 真实迁移](../evidence/20261109-cpu-lru-02.json) | `a5055f5`、`796f644` |
| 11 月 12 至 21 日 | [协作计划](两周完整Demo计划与Git协作_2026-11-12.md)、[平台闭环验收](平台闭环验收_2026-11-21.md) | `f722cb5`、`b0f5ad5` |
| 12 月 4 至 6 日 | [监测规则](kv-monitoring.md)、[缓存算法](cache-and-detection-algorithms.md)、[对照记录](../evidence/20261206-algorithms.json) | `28718e9`、`d5ae751`、`993b6d0` |
| 12 月中旬 | [受管采集设计](ebpf-collector-plan.md)、[真实推理验收](acceptance-report-2026-12-14.md)与回归修复 | `482749b`、`aecfc24`、`e44bbac` |
| 12 月 16 至 17 日 | [共享前缀配对](../evidence/20261216-handbook/paired.csv)、[任务角色展示测试](../tests/test_trend_roles.py) | `70d0e1c`、`29abe98` |

本次首次导入保留了源版本可达的 98 条 Git 提交及其原作者和时间，随后补充数据归档和交付文档。可在 [GitLab 提交历史](https://gitlab.eduxiji.net/T2026102699912710/project3331747-415419/-/commits/main) 按提交号查询，也可执行 `git log --graph --oneline main`。历史提交时间反映开发过程，首次推送时间由 GitLab 单独记录。
