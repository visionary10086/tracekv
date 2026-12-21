"""Guards shared by automatic selection, fixed comparisons and manual acceptance."""
from math import isfinite


# A larger target improvement must never relax a regression limit.
MAX_REGRESSION = 0.05
GUARD_REASONS = {
    "phase_ttft_regression": "热点切换前或切换后的首 Token 延迟 P95 恶化超过 5%，保留基线",
    "phase_evidence_missing": "分阶段延迟缺失或输入顺序不一致，无法验证",
    "screen_no_gain": "初筛首 Token 延迟 P95 没有改善，保留基线",
    "output_evidence_missing": "回答记录缺失或数量不符，无法采纳",
    "output_incomplete_or_truncated": "回答不完整、被截断或缺少正常停止证据，无法采纳",
    "incorrect_output": "回答未通过标准答案校验，无法采纳",
    "load_change_diagnostic_only": "并发变化仅作负载诊断，保留原配置",
    "performance_evidence_missing": "缺少有效延迟或吞吐量，无法采纳",
    "candidate_failed_slo": "候选未满足服务目标，保留基线",
    "ttft_regression": "首段延迟 P95 恶化超过 5%，保留基线",
    "e2e_regression": "总耗时 P95 恶化超过 5%，保留基线",
    "request_throughput_regression": "请求吞吐量下降超过 5%，保留基线",
    "token_throughput_regression": "输出吞吐量下降超过 5%，保留基线",
}


def output_problem(stats, expected):
    if not isinstance(stats, dict) or stats.get("total") != expected or stats.get("successful") != expected:
        return "output_evidence_missing"
    if stats.get("all_complete") is not True or stats.get("incomplete"):
        return "output_incomplete_or_truncated"
    if stats.get("incorrect"):
        return "incorrect_output"
    return None


def performance_problem(before, after, *, fixed=False, evidence_only=False):
    if (before.get("slo") or {}).get("configured"):
        slo = after.get("slo") or {}
        if not slo.get("configured") or slo.get("unknown", True) or slo.get("violation", True):
            return "candidate_failed_slo"
    checks = [
        ("client_e2e_ms_p95", "e2e_regression", False),
        ("successful_requests_per_second", "request_throughput_regression", True),
        ("successful_output_tokens_per_second", "token_throughput_regression", True),
    ]
    if fixed:
        checks.append(("client_ttft_ms_p95", "ttft_regression", False))
    for key, reason, higher_is_better in checks:
        a, b = before.get(key), after.get(key)
        if not all(type(v) in (int, float) and isfinite(v) and v > 0 for v in (a, b)):
            return "performance_evidence_missing"
        if evidence_only:
            continue
        if higher_is_better and b < a * (1 - MAX_REGRESSION):
            return reason
        if not higher_is_better and b > a * (1 + MAX_REGRESSION):
            return reason
    return None
