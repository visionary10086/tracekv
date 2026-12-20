"""Preflight the local Qwen chat workload before reserving the GPU."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from tools.benchmark import load_cases


@lru_cache(maxsize=8)
def _longest(model, workload, case_count, versions, disable_thinking=False):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    kwargs = {}
    if disable_thinking:
        if "enable_thinking" not in (tokenizer.get_chat_template() or ""):
            raise ValueError("当前聊天模板不支持 enable_thinking。")
        kwargs["enable_thinking"] = False
    cases = load_cases(workload)[:case_count]
    profiles = []
    for case in cases:
        ids = tokenizer.apply_chat_template(case["messages"], tokenize=True,
                                            add_generation_prompt=True, **kwargs)
        # Eight 16-token blocks for long prompts. Short prompts use their entire input.
        # The preflight runs outside the timed path and never exports raw token IDs.
        key = hashlib.sha256(json.dumps(ids[:128]).encode()).hexdigest()
        profiles.append((len(ids), case["id"], key))
    return max((n, name) for n, name, _ in profiles), [key for _, _, key in profiles]


def check_capacity(cfg, *, prefixes=None):
    if cfg.get("backend") == "llama_cpp":
        return
    model = Path(cfg["model_path"])
    meta = model / "config.json"
    disable = cfg.get("disable_thinking", False)
    if disable and (not meta.is_file() or not (model / "tokenizer_config.json").is_file()):
        raise ValueError("关闭思考需要本地 Qwen3 模型与分词器配置。")
    if not meta.is_file():
        return
    config = json.loads(meta.read_text(encoding="utf-8"))
    if disable and config.get("model_type") != "qwen3":
        raise ValueError("关闭思考仅适用于 Qwen3 的 vLLM 模型。")
    if config.get("model_type") not in ("qwen2", "qwen3"):
        return
    blocks, context = cfg["gpu_kv_blocks"], cfg["max_model_len"]
    # The AWQ launcher explicitly reserves the entire configured context.
    from tools.launch_vllm import qwen3_awq_cache_args
    try:
        qwen3_awq_cache_args(model, blocks, context)
    except ValueError as exc:
        raise ValueError(f"当前 GPU KV 只有 {blocks} 块，{context} token 上下文至少需要 "
                         f"{(context+15)//16+1} 块（含保留块）。8 GB 演示可用 512 上下文、33 块。") from exc
    if not (model / "tokenizer_config.json").is_file():
        return
    workload = Path(cfg["workload_path"])
    files = [meta, workload, model / "tokenizer_config.json", model / "tokenizer.json", model / "chat_template.jinja"]
    versions = tuple(p.stat().st_mtime_ns if p.exists() else None for p in files)
    try:
        (tokens, case), keys = _longest(model, workload, max(cfg["warmup"], cfg["requests"]), versions, disable)
        if prefixes is not None:
            prefixes.extend(keys)
    except (ImportError, OSError, ValueError, TypeError) as exc:
        raise ValueError(f"无法用本地分词器检查工作负载，请检查模型与聊天模板。{exc}") from exc
    total = tokens + cfg["max_tokens"]
    required = (total + 15) // 16 + 1
    if total > context or blocks < required:
        raise ValueError(f"用例 {case} 输入 {tokens} token，加上最多生成 {cfg['max_tokens']}，"
                         f"单个请求需要上下文至少 {total}、GPU KV 至少 {required} 块（含保留块）。"
                         f"当前为 {context}、{blocks} 块。请减少生成长度或增加容量。")
    # Conservative, without shared prefixes. A pressure test may intentionally exceed this.
    parallel = min(cfg.get("concurrency", 1), cfg.get("max_num_seqs", 1), cfg["requests"])
    safe = (blocks - 1) // (required - 1)
    needed = 1 + parallel * (required - 1)
    warning = ""
    if needed > blocks:
        warning = (f"按最长输入 {tokens} 和最多输出 {cfg['max_tokens']} token 估算，"
                   f"{parallel} 路同时生成最多需 {needed} 块，当前 {blocks} 块。"
                   f"建议并发不超过 {safe}，或缩短输出。压力测试可继续。")
    elif cfg.get("concurrency", 1) > cfg.get("max_num_seqs", 1):
        warning = f"最大并行序列为 {cfg['max_num_seqs']}，超出的请求会排队。"
    return dict(longest_prompt_tokens=tokens, parallel=parallel, estimated_blocks=needed,
                sequences_without_sharing=safe, warning=warning)
