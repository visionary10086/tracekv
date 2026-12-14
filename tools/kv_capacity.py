"""Preflight the local Qwen chat workload before reserving the GPU."""
from functools import lru_cache
import json
from pathlib import Path

from tools.benchmark import load_cases


@lru_cache(maxsize=8)
def _longest(model, workload, case_count, versions):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    cases = load_cases(workload)[:case_count]
    return max((len(tokenizer.apply_chat_template(case["messages"], tokenize=True,
                                                   add_generation_prompt=True)), case["id"])
               for case in cases)


def check_capacity(cfg):
    if cfg.get("backend") == "llama_cpp":
        return
    model = Path(cfg["model_path"])
    meta = model / "config.json"
    if not meta.is_file():
        return
    config = json.loads(meta.read_text(encoding="utf-8"))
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
        tokens, case = _longest(model, workload, max(cfg["warmup"], cfg["requests"]), versions)
    except (ImportError, OSError, ValueError, TypeError) as exc:
        raise ValueError(f"无法用本地分词器检查工作负载，请检查模型与聊天模板。{exc}") from exc
    total = tokens + cfg["max_tokens"]
    required = (total + 15) // 16 + 1
    if total > context or blocks < required:
        raise ValueError(f"用例 {case} 输入 {tokens} token，加上最多生成 {cfg['max_tokens']}，"
                         f"单个请求需要上下文至少 {total}、GPU KV 至少 {required} 块（含保留块）。"
                         f"当前为 {context}、{blocks} 块。请减少生成长度或增加容量。")
