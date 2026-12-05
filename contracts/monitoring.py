"""Declarative KV monitoring profiles shared by the runner, API and UI."""
from typing import Annotated, Literal

from pydantic import Field, StrictInt, StrictStr, model_validator

from contracts.platform import Contract


BUILTINS = ("capacity_pressure", "prefix_reuse", "offload_cost", "cache_churn", "host_memory")
METRICS = (
    "kv_usage_peak", "kv_high_usage_streak", "waiting_requests_peak", "preemptions",
    "prefix_queries", "prefix_hits", "prefix_hit_ratio", "total_hit_ratio", "external_hits",
    "reload_jobs", "reload_ms_p95", "store_jobs", "store_ms_p95",
    "cpu_occupancy_peak", "cpu_evicted_blocks", "host_available_mb_min", "ttft_ms_p95",
)
Metric = Literal[
    "kv_usage_peak", "kv_high_usage_streak", "waiting_requests_peak", "preemptions",
    "prefix_queries", "prefix_hits", "prefix_hit_ratio", "total_hit_ratio", "external_hits",
    "reload_jobs", "reload_ms_p95", "store_jobs", "store_ms_p95",
    "cpu_occupancy_peak", "cpu_evicted_blocks", "host_available_mb_min", "ttft_ms_p95",
]
RuleId = Annotated[StrictStr, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
Finite = Annotated[float, Field(strict=True, ge=0)]
Ratio = Annotated[float, Field(strict=True, ge=0, le=1)]
Action = Literal["observe", "compare_cpu_lru", "compare_gpu_only"]


class Thresholds(Contract):
    gpu_pressure_ratio: Ratio = .85
    pressure_consecutive_samples: Annotated[StrictInt, Field(ge=1, le=100)] = 2
    prefix_hit_ratio_low: Ratio = .2
    min_query_tokens: Annotated[StrictInt, Field(ge=1)] = 128
    reload_ms_p95_high: Finite = 20
    min_transfer_jobs: Annotated[StrictInt, Field(ge=1)] = 3
    cpu_occupancy_high: Ratio = .9
    host_available_mb_low: Finite = 1024
    host_available_mb_for_offload: Finite = 4096

    @model_validator(mode="after")
    def memory_order(self):
        if self.host_available_mb_for_offload <= self.host_available_mb_low:
            raise ValueError("Offload memory threshold must exceed the low-memory threshold")
        return self


class Condition(Contract):
    metric: Metric
    op: Literal["ge", "gt", "le", "lt"]
    threshold: Finite
    min_observations: Annotated[StrictInt, Field(ge=1, le=10000)] = 1


class CustomRule(Contract):
    id: RuleId
    name: Annotated[StrictStr, Field(min_length=1, max_length=120)]
    mode: Literal["all", "any"] = "all"
    conditions: Annotated[list[Condition], Field(min_length=1, max_length=12)]
    next_action: Action = "observe"


class Combination(Contract):
    id: RuleId
    name: Annotated[StrictStr, Field(min_length=1, max_length=120)]
    mode: Literal["all", "any"] = "all"
    rules: Annotated[list[RuleId], Field(min_length=2, max_length=12)]
    next_action: Action = "observe"


class MonitoringProfile(Contract):
    version: Literal["1.0"] = "1.0"
    enabled: list[Literal["capacity_pressure", "prefix_reuse", "offload_cost", "cache_churn", "host_memory"]] = Field(
        default_factory=lambda: list(BUILTINS)
    )
    thresholds: Thresholds = Field(default_factory=Thresholds)
    custom_rules: Annotated[list[CustomRule], Field(max_length=20)] = Field(default_factory=list)
    combinations: Annotated[list[Combination], Field(max_length=20)] = Field(default_factory=list)
    candidate_cpu_kv_blocks: Annotated[StrictInt, Field(ge=1, le=100000)] = 72

    @model_validator(mode="after")
    def references(self):
        ids = list(BUILTINS) + [rule.id for rule in self.custom_rules + self.combinations]
        if len(ids) != len(set(ids)) or len(self.enabled) != len(set(self.enabled)):
            raise ValueError("Rule IDs and enabled rules must be unique")
        available = set(self.enabled) | {rule.id for rule in self.custom_rules}
        for combo in self.combinations:
            if len(combo.rules) != len(set(combo.rules)) or set(combo.rules) - available:
                raise ValueError("Combinations require unique enabled base/custom rules; nesting is unsupported")
        return self
