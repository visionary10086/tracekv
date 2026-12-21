# 缓存替换与时序检测算法

本版缓存路径支持 FIFO、LRU、LRU-2、LFU、CLOCK、SIEVE 和固定种子 Random。检测支持 SMA、EWMA、MAD、CUSUM 和 M-of-N。缓存算法通过真实 vLLM 0.11.2 CPU 卸载执行，时序检测复用实验快照、请求和搬运事件。

## GPU 前缀缓存与热点迁移

GPU LFU 和 SLRU 在一次命中后开始统计连续零命中的请求。连续 4 条零命中且所有可分配块已释放时，按原生空闲队列顺序重建淘汰索引，清除历史频次和保护等级，保留 KV 内容与命中、分配、淘汰计数。中途发生命中会取消累计。未观察到复用、仍有块占用或只发生了抢占时不会触发重排。LRU 和 CLOCK 的淘汰规则保持原样。重排事件见运行清单的 `gpu_cache.priority_rebuilds`。

独立启动 vLLM 时，每条预热请求使用不同的缓存盐，测量请求不传盐。预热块仍可能占位，但相同输入无法直接命中预热块。常驻模式保留共享缓存语义。比较收益应统一预热方式。

正式多策略试跑按请求序号检查完整基线的前缀指纹。相邻两个 20 条窗口中，若两侧各有至少 60% 的请求使用在本侧重复、在另一侧消失的前缀，则选取变化最强的一处分段。检测到迁移时连续试跑全程，核对两侧首 Token 延迟 P95，缺少可比证据时不采纳。未检出变化时仍取前 30 条。缺少指纹时不能确定切换位置。

通过质量检查且综合得分为正的候选才参加试跑排名。首选回退后，在基线、版本、负载、分段方式一致且满足当前规则和剩余预算时，可用下一名 GPU 策略重新做独立正式对照。正式对照交替执行顺序，试跑测量不会计入正式结果。4 条和 60% 都是经验参数，短暂冷流量也可能引发重排，持续并发占满时也可能一直等不到空闲边界。

### 正式多策略综合评分

新建的正式多策略任务使用 `balanced_v1`。每对实验中，首 Token P95 降幅、端到端 P95 降幅、吞吐增幅各占三分之一。吞吐增幅取输出 Token 与请求吞吐增幅的平均值。识别到热点切换时，首 Token 分量取全程及两个阶段降幅中的最小值。显存、命中、淘汰和功耗仅作诊断，避免把命中增多直接当作应用加速。

至少三对正式测量，每对每侧至少 100 条成功请求。各对综合得分中位数须超过任务门槛（默认 5%），且至少三分之二的对照得分为正。回答质量、输出一致性、可比性、内存安全和已配置的服务目标仍是必要条件。综合得分允许某项指标下降，若业务有严格延迟上限应明确设置服务目标。旧历史按启动时的规则解释，固定对照、快速探索和单独 LRU 搜索沿用原规则。

## CPU 缓存算法

| 配置 policy | 算法 | 语义 |
| --- | --- | --- |
| cpu_fifo | FIFO | 按进入 CPU 缓存的顺序选择可淘汰块 |
| cpu_lru | LRU | 保留原生 vLLM LRU 语义，作为既有基线 |
| cpu_lru2 | LRU-2 | 优先淘汰回读不足两次的块，再按倒数第二次、最近一次访问顺序淘汰 |
| cpu_lfu | LFU | 按完成 CPU 回读次数排序，同频按最近回读时间排序 |
| cpu_clock | CLOCK | 环形槽位与访问位，插入置位，扫描时给一次机会 |
| cpu_sieve | SIEVE | FIFO 队列与访问标记，插入未访问，命中只置位，淘汰时清位并扫描 |
| cpu_random | Random | 在合法候选中均匀随机选择，种子沿用实验 seed |

所有策略都跳过写入未完成或引用计数非零的块。候选不足时返回等待，保留现有缓存。块分配、读写引用保护和传输仍由原生管理器执行，写入失败后清理新增策略元数据。淘汰日志保存算法、淘汰数量及缓存键哈希。

vLLM 0.11.2 的前向计算和 GPU → CPU 复制使用不同的 CUDA 流。TraceKV 在每次卸载前让复制流等待当前计算流已提交的写入完成，避免把尚未写完的 KV 块存入 CPU。回载沿用 vLLM 的完成事件。验收时应检查 `kv_transfers.jsonl` 中有成功的 `cpu_to_gpu` 记录，并按请求编号和用例逐条比较纯 GPU 与卸载后的输出。升级后须重新启动推理进程，丢弃旧进程中可能受影响的缓存。

LFU、CLOCK 和 SIEVE 的访问事件在完成 CPU 回读时更新。框架的 touch 会在查询和写入准备时重复出现，因此独立计数以完成回读为准。原生 LRU 沿用其原有 touch 和前缀保护顺序。比较结果需要结合这项访问定义解释。

Random 的实现与 Redis 随机淘汰采用相同的均匀选择思路。本项目 LFU 使用精确计数，Redis 则使用采样、概率计数和衰减。两者的参数与性能须分别评估。[Redis 官方淘汰策略](https://redis.io/docs/latest/develop/reference/eviction/)

SIEVE 采用论文的访问标记、延迟提升与快速淘汰思路。论文对象是 Web 缓存，本项目将其用于 CPU KV 块，需要在长前缀、热点变化和扫描负载下验证收益。[NSDI 2024 论文与实现](https://www.usenix.org/conference/nsdi24/presentation/zhang-yazhuo)

当前 Python 实现优先保证逻辑可核查。部分候选扫描、排序及队列删除为 O(n) 或 O(n log n)，大容量高并发场景需单独测量管理开销。

## 检测算法

| algorithm | 计算方式 | 主要参数与阈值单位 |
| --- | --- | --- |
| sma | 最近 window 个值的均值，样本数达到 warmup 后检测 | threshold 为原指标单位 |
| ewma | 首样本初始化，alpha × 当前值 + (1-alpha) × 上次平滑值 | alpha、warmup，threshold 为原指标单位 |
| mad | 使用之前窗口的中位数与 MAD，计算单侧稳健分数 | threshold 为分数，min_scale 是原指标单位的尺度下限 |
| cusum | 用 warmup 个样本固定均值，累积 max(0, 上次累计值 + 单侧偏差 - drift) | drift、threshold 均为原指标单位 |
| m_of_n | 最近 N=window 个有效值中，达到阈值的值至少 M=breaches 个 | threshold 为原指标单位，须完整 N 个样本 |

SMA、EWMA 用于平滑后阈值检测，MAD 用于突变线索，CUSUM 用于持续均值变化。direction 支持 high / low。MAD 的尺度使用 max(min_scale, 1.4826×MAD)，恒定基线也能处理。CUSUM 在预热阶段不产生变化结论，随后保持基线，直到数据中断或范围变化触发重置。

实现依据见 [NIST 移动均值](https://itl.nist.gov/div898/software/dataplot/refman1/auxillar/movecont.htm)、[NIST EWMA](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc314.htm)、[NIST 异常值检测](https://www.itl.nist.gov/div898/handbook/eda/section3/eda35h.htm) 和 [NIST CUSUM](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc313.htm)。

M-of-N 是本版补充的工业告警方法，CloudWatch 用 DatapointsToAlarm 与 EvaluationPeriods 配置它。本实现采用完整有效窗口，缺失时重新预热。[CloudWatch M-of-N 说明](https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/alarm-evaluation.html)

## 配置和组合

实验 monitoring_profile.detectors 可以单独配置任意检测器，并在 combinations 中引用其 id，继续使用 all / any。每个检测器支持独立窗口、阈值、预热、方向和下一轮动作。

```json
{
  "detectors": [
    {"id": "usage_ewma", "name": "占用平滑", "algorithm": "ewma", "series": "kv_usage", "threshold": 0.85, "window": 8, "warmup": 4, "alpha": 0.3}
  ]
}
```

series 可选 kv_usage、prefix_hit_ratio、waiting_requests、host_available_mb、ttft_ms、reload_ms。前三项取自单标签 vLLM 快照，内存为整机指标。TTFT 按请求结束时间排序，回读按完成观察时间排序，属于事件序列。采样序列默认超过三倍采样间隔则重置，事件序列可用 max_gap_ms 指定间断上限。

缺失、NaN、标签变化和采样中断都会重新预热。正式测量外与显式 synthetic 数据被排除。结果保存窗口内触发次数、最后状态和最近 200 个点，完整输入仍在原始文件中。报告中的 status 表示本窗口是否出现过触发，final_status 表示末尾是否仍触发或缺少证据。组合表达同一测量窗口的联合线索。

Web 工作台可以选择各 CPU 缓存算法，并多选自动对照的算法；检测器通过监测 JSON 配置。CLI 使用相同的契约、分析入口和统一决策记录。

## 运行对照

[configs/algorithm-comparison.json](../configs/algorithm-comparison.json) 包含 GPU-only、六种 CPU 缓存算法、五种检测器和两个组合。将 model_path 改为本地模型路径后运行。

```bash
python -m tools.cli compare --config configs/algorithm-comparison.json --json
```

推理默认绑定 127.0.0.1。如 WSL 的该地址受主机转发影响，可设置 `TRACEKV_LOOPBACK_HOST=127.0.0.2`；仅接受 IPv4 回环地址，启动、请求、指标采集会使用同一地址，并保存在 manifest 的 loopback_host 中。缓存键哈希默认含 vLLM 的随机根，只适合追踪单轮淘汰；跨轮应比较命中、淘汰数量和回读事件。

默认每组一轮、每轮 10 次请求，用于验证请求、淘汰、回读与报告链路。性能评估应将 repetitions 设为至少 3、requests 设为至少 100，固定模型、GPU/CPU 块预算、工作负载和采样周期。小样本规则触发本身不能证明性能收益。

## 2026-12-06 真实请求验证

代码版本 `57140c1`，vLLM 0.11.2，Qwen2.5-0.5B-Instruct，RTX 4060 Laptop。GPU 预算 33 块，各 CPU 策略预算 72 块，seed=42。主批次 `cmp-20261206T043125-e2789246` 的七组共 70 次请求全部完成，模型、工作负载和干净代码版本身份检查一致。

| 策略 | 外部命中 token | CPU 淘汰块 | 回读任务 | 回读耗时 P95（ms） | 输出与 GPU 基线一致 |
| --- | ---: | ---: | ---: | ---: | --- |
| GPU-only | 0 | 不适用 | 不适用 | 不适用 | 基线 |
| FIFO | 1072 | 28 | 1 | 24.16 | 是 |
| LRU | 1040 | 29 | 3 | 24.56 | 否，1 个请求不同 |
| LFU | 960 | 30 | 2 | 35.63 | 是 |
| CLOCK | 960 | 29 | 1 | 16.77 | 是 |
| SIEVE | 960 | 35 | 2 | 19.84 | 是 |
| Random | 192 | 15 | 1 | 10.20 | 是 |

表中命中是有效采样区间的计数器增量，迁移与淘汰是正式测量窗口内的事件，不能当作未经区间过滤的全程总数。原始搬运事件、淘汰键、占用峰值、输入文件 SHA256 和 35 组检测器输入保存在 [实验依据](../evidence/20261206-algorithms.json)。所有 CPU 策略的占用峰值均未超过 72 块。记录显示这些策略已进入真实 CPU KV 缓存路径，存在命中、淘汰和回读行为差异；一次小样本不能把差异全部归因于算法，也不能据此排名性能。

原生 LRU 的第 6 个请求（request_id=5，older-prefix）输出与基线不同。在独立批次 `cmp-20261206T044208-653d1f64` 再运行 LRU 与 GPU-only 各 10 次后，同一请求再次出现相同差异。报告保留 `output_mismatch`，决策为拒绝候选并执行 `inspect_mismatch`，下一轮配置使用 GPU-only。根因仍未定位；不能将原生 LRU 基线视为已通过正确性验证，也不能将问题直接归因于 vLLM 或本项目的日志封装。首轮失败和复核均保留，没有用复核结果覆盖首轮记录。

同一份 FIFO 实测占用序列中，EWMA 阈值从 0.85 改为 0.5 后，检测结果由 clear 变为 triggered，证明自定义阈值确实影响报告。该变化用于验证配置，不表示已确认故障。部分 CUSUM 回读序列未达到预热要求，GPU-only 没有回读序列，均保留 insufficient_data。缓存与检测算法的已知序列、持续偏移、缺失重置、受保护块及写入失败回滚由单元测试覆盖。

## 本次变更文件

- 缓存策略与真实执行：`contracts/cache.py`、`policy/replacement.py`、`tools/tracekv_offload.py`、`tools/launch_vllm.py`、`tools/run_experiment.py`。
- 检测、组合及建议：`contracts/monitoring.py`、`policy/detectors.py`、`policy/monitoring.py`、`policy/interface.py`。
- 统一接口与工作台：`contracts/platform.py`、`contracts/platform-interface-v1.json`、`app/comparisons.py`、`app/decisions.py`、`app/static/app.js`。
- 配置与验证：`configs/algorithm-comparison.json`、`tests/test_algorithms.py`、`evidence/20261206-algorithms.json`。
- 文档：`README.md`、`docs/interfaces.md`、`docs/kv-monitoring.md`、本文。
