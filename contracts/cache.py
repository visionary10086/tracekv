"""Cache policy identifiers shared by experiment, API and worker entry points."""
from typing import Literal, get_args


CachePolicy = Literal["gpu_only", "cpu_lru", "cpu_fifo", "cpu_lfu", "cpu_clock", "cpu_sieve", "cpu_random", "cpu_lru2"]
GpuPolicy = Literal["gpu_lru", "gpu_lfu", "gpu_clock", "gpu_slru"]
GPU_POLICIES = get_args(GpuPolicy)
CPU_POLICIES = {
    "cpu_lru": "lru", "cpu_fifo": "fifo", "cpu_lfu": "lfu",
    "cpu_clock": "clock", "cpu_sieve": "sieve",
    "cpu_random": "random", "cpu_lru2": "lru2",
}
