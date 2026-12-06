"""Cache policy identifiers shared by experiment, API and worker entry points."""
from typing import Literal


CachePolicy = Literal["gpu_only", "cpu_lru", "cpu_fifo", "cpu_lfu", "cpu_clock", "cpu_sieve", "cpu_random"]
CPU_POLICIES = {
    "cpu_lru": "lru", "cpu_fifo": "fifo", "cpu_lfu": "lfu",
    "cpu_clock": "clock", "cpu_sieve": "sieve",
    "cpu_random": "random",
}
