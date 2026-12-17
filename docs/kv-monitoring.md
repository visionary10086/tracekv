# KV Cache 监测策略与下一轮检测

监测方案随实验配置保存。实验结束或重算报告时，每条规则输出触发、未触发或证据不足，并保留指标值、有效观测数、阈值和论文来源。

## 论文与实现

| 论文 | 采用的思路 | 当前实现 |
| --- | --- | --- |
| PagedAttention，SOSP 2023，§4.5、§7.3 | 物理 KV 块不足时会涉及抢占、交换或重新计算，需要比较恢复代价 | 监测连续高占用、等待和抢占计数，提出固定 GPU 预算的下一轮对照 |
| SGLang / RadixAttention，2024，§3、§6.3 | 前缀复用、LRU 和请求顺序共同影响缓存命中 | 以 token 增量计算复用率，联合检查 CPU 块位占用、淘汰与低命中 |
| CacheGen，SIGCOMM 2024，§3、§5.3 | 复用缓存的加载成本会影响长上下文延迟 | 记录 CPU→GPU 完成任务的耗时 P95，提出卸载开启/关闭对照 |

上述对应关系是监测设计。CacheGen 原文讨论网络传输与压缩，本项目把加载成本检查迁移到 CPU/GPU 搬运。默认阈值由工程经验设定，尚需按工作负载校准。该模块实现监测、组合和检测计划生成。

参考正文为 [PagedAttention](https://arxiv.org/html/2309.06180v1)、[SGLang](https://arxiv.org/html/2312.07104v2) 和 [CacheGen](https://arxiv.org/html/2310.07240v6)。检索日期为 2026-12-04，检索词包括 KV cache memory management、RadixAttention cache thrashing、CacheGen context loading。选择能够对应现有块预算、前缀计数和搬运事件的原始论文；阈值与实验收益以本项目后续实测为准。本说明由 AI 辅助检索与核对源码生成。

## 五项独立规则

- `capacity_pressure` 监测连续高 GPU KV 在用比例，默认连续两次达到 85%。
- `prefix_reuse` 在有效查询增量至少 128 token 时检查本地前缀命中率是否低于或等于 20%。
- `offload_cost` 在至少三次完成回读有时长记录时，检查提交至观察完成的 P95 是否达到 20 ms。
- `cache_churn` 联合检查 CPU 块位占用达到 90%、发生淘汰和足够查询下的低总命中。总命中率将 GPU 本地与外部缓存命中增量相加，在计数一致的区间除以查询 token 增量。结果提示进一步调查热点与访问顺序。
- `host_memory` 检查整机可用内存是否低于或等于 1024 MB，并在 CPU 卸载实验中提出关闭卸载的对照。

GPU 在用比例不能表达全部保留前缀的占用。CPU 块位包含写入预留。迁移时长含排队与完成轮询。整机内存指标需要结合其他进程活动解释。

## 分开、组合与自定义

`configs/kv-monitoring.json` 提供全部规则、自定义条件和 AND / OR 组合的可运行样例。将其内容放入实验配置的 `monitoring_profile` 字段，或粘贴到实验工作台的监测 JSON 编辑框。仅检测前缀复用时可以使用以下配置。

```json
{
  "enabled": ["prefix_reuse"],
  "thresholds": {"prefix_hit_ratio_low": 0.15, "min_query_tokens": 1024}
}
```

`custom_rules` 允许选择白名单指标、`ge/gt/le/lt` 比较符、阈值和 `min_observations`。`combinations` 用 `all` 或 `any` 引用已启用的基础规则与自定义规则。组合限一层，重复 ID、循环、未知字段、无穷值和 NaN 在入口被拒绝。样例中的 `waiting_requests_peak` 是窗口峰值条件，其最少观测数表示覆盖要求。

组合保留三态逻辑。AND 中任一条件未触发，组合即未触发；其余条件触发但存在缺失时，结果为证据不足。OR 中任一条件触发，组合即触发；其余条件未触发且存在缺失时，结果为证据不足。时序检测器也可以作为组合成员，参见 [缓存与检测算法](cache-and-detection-algorithms.md)。

组合表达同一次正式测量窗口内的联合线索，同时性需要进一步对齐事件确认。

下一轮动作支持 `observe`、`compare_cpu_lru`、`compare_gpu_only`。出现相互冲突的动作时，优先提出关闭 CPU 卸载的对照。启用卸载还要求正式测量期间整机可用内存最低值达到配置的余量阈值，默认 4096 MB。GPU 块预算随源配置保留。

## 报告和重算

新实验自动在现有 `report.md`、`analysis.json` 和 `summary.json` 中加入监测结果，并生成 `kv_monitoring.json` 与 `next_detection.json`。后者可作为现有实验入口的配置。报告中的重复次数与样本量建议需要在多轮对照工作台执行。

```bash
python -m tools.run_experiment --run-dir results/<run-id> --analyze-only \
  --monitoring-profile configs/kv-monitoring.json
python -m tools.run_experiment --config results/<run-id>/next_detection.json
```

平台通过 `GET /api/v1/monitoring/strategies` 发布规则、论文、指标和配置 schema。`POST /api/v1/runs/{run_id}/analyze` 可在请求体直接提交监测配置。重算配置单独保存在 `monitoring_profile.json`，后续重算沿用它，原始实验 manifest 仍可核查。运行中的任务须先结束才能重算。

工作台选择已结束实验后，点击“根据所选实验生成检测计划”，查看规则结果，再点击“填入下一轮检测配置”。点击启动后才创建下一轮实验。

## 数据口径

正式测量窗口之外的预热和初始化记录被排除。计数器的有效相邻增量先求和再计算命中率。计数器重置、标签变化、采样中断与多引擎歧义区间被排除，未知值保留。短历史实验可能只有一个有效样本，此时复用和持续压力判断会返回证据不足。

当前监测读取本实验的 `snapshots.jsonl`、`kv_transfers.jsonl`、`kv_cpu_occupancy.jsonl`、`requests.jsonl` 和 `manifest.json`。外部批次仍由现有 `telemetry_summary.json` 按采集器与范围汇总。完整输入文件名、监测配置及其 SHA-256 保存在监测结果中，可用于回放。

## 本轮验收

2026-12-04 在本地 WSL、RTX 4060、vLLM 0.11.2 和 Qwen2.5-0.5B 上完成 30/30 次真实请求。正式窗口内的有效 token 增量给出本地命中率约 10.46%、计入外部恢复后的总命中率约 51.97%。完成回读 24 次，提交至观察完成的回读 P95 为 23.64 ms。CPU 块位达到容量，并记录 214 块淘汰。默认规则提示检查本地复用与回读成本，缓存抖动规则未触发。

这是一轮功能验收。候选 GPU-only 配置已通过原有配置校验和浏览器填入流程，性能判断仍需重复对照。包含回放输入、原始文件校验和和规则结果的记录见 [验收证据](../evidence/20261204-kv-monitoring.json)。测试 `tests/test_kv_monitoring.py` 会重放该证据并核对结果。
