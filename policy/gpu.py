"""Replacement indexes for the vLLM V1 GPU prefix cache."""
import atexit
from collections import OrderedDict
import heapq
import json
from pathlib import Path
from struct import Struct
import threading
from time import monotonic_ns
import weakref

from contracts.cache import GPU_POLICIES


COUNTERS = Struct("<QQQ")
PEAK = Struct("<Q")


def _encode_block_hash(value):
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).hex()
    return str(value)


class LineAppender:
    """Line-buffered JSONL append writer avoiding per-event open/close syscalls."""

    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._stream = None
        ref = weakref.ref(self)
        atexit.register(self._atexit_close, ref)

    @staticmethod
    def _atexit_close(ref):
        inst = ref()
        if inst is not None:
            inst.close()

    def _ensure_open(self):
        if self._stream is None or self._stream.closed:
            self._stream = self.path.open("a", encoding="utf-8", buffering=1)
        return self._stream

    def write_event(self, event):
        line = json.dumps(event, separators=(",", ":")) + "\n"
        with self._lock:
            self._ensure_open().write(line)

    def write_events(self, events):
        if not events:
            return
        chunk = "".join(json.dumps(event, separators=(",", ":")) + "\n" for event in events)
        with self._lock:
            self._ensure_open().write(chunk)

    def flush(self):
        with self._lock:
            if self._stream is not None and not self._stream.closed:
                self._stream.flush()

    def close(self):
        with self._lock:
            if self._stream is not None and not self._stream.closed:
                try:
                    self._stream.close()
                except OSError:
                    pass
                self._stream = None

    def __del__(self):
        self.close()


def record_active_peak(buffer, capacity, free):
    """Count in-use pages only, excluding vLLM's reserved null page and free cached pages."""
    used = capacity - free
    if 0 <= used <= capacity and used > PEAK.unpack_from(buffer)[0]:
        PEAK.pack_into(buffer, 0, used)


def reset_peak(folder):
    # The runner and scheduler share this page. Reset only between requests after warmup.
    path = folder / "gpu_peak.bin"
    if path.is_file():
        with path.open("r+b") as stream:
            stream.write(PEAK.pack(0))


def read_peak(folder):
    path = folder / "gpu_peak.bin"
    return PEAK.unpack(path.read_bytes())[0] if path.is_file() else None


def read_counters(folder):
    values = COUNTERS.unpack((folder / "gpu_counters.bin").read_bytes())
    return dict(zip(("prefix_block_hits", "allocated_blocks", "evicted_blocks"), values))


class LFU:
    def __init__(self, capacity):
        self.capacity = capacity
        self.frequency = {}
        self.available = {}
        self.heap = []
        self.sequence = 0

    def hit(self, key):
        self.frequency[key] = self.frequency.get(key, 0) + 1

    def pin(self, key):
        del self.available[key]

    def release(self, key):
        self.sequence += 1
        entry = (self.frequency.get(key, 0), self.sequence, key)
        self.available[key] = entry
        heapq.heappush(self.heap, entry)
        if len(self.heap) > 2 * self.capacity:
            self.heap = list(self.available.values())
            heapq.heapify(self.heap)

    def victim(self):
        while self.heap:
            entry = heapq.heappop(self.heap)
            key = entry[2]
            if self.available.get(key) == entry:
                del self.available[key]
                self.frequency.pop(key, None)
                return key
        raise RuntimeError("No evictable LFU block")


class Clock:
    def __init__(self, capacity):
        self.ring = OrderedDict()
        self.pinned = set()

    def hit(self, key):
        self.ring[key] = True
        self.pinned.add(key)

    def pin(self, key):
        self.pinned.add(key)

    def release(self, key):
        self.ring.setdefault(key, True)
        self.pinned.discard(key)

    def victim(self):
        for _ in range(2 * len(self.ring)):
            key, visited = self.ring.popitem(last=False)
            if key in self.pinned:
                self.ring[key] = visited
            elif visited:
                self.ring[key] = False
            else:
                return key
        raise RuntimeError("No evictable CLOCK block")


class SegmentedLRU:
    def __init__(self, capacity):
        self.limit = max(1, capacity * 4 // 5)
        self.probation = OrderedDict()
        self.protected = OrderedDict()
        self.promote = set()

    def hit(self, key):
        self.promote.add(key)

    def pin(self, key):
        if key in self.protected:
            del self.protected[key]
        else:
            del self.probation[key]

    def release(self, key):
        if key not in self.promote:
            self.probation[key] = None
            return
        self.promote.remove(key)
        self.protected[key] = None
        if len(self.protected) > self.limit:
            oldest, _ = self.protected.popitem(last=False)
            self.probation[oldest] = None

    def victim(self):
        key, _ = (self.probation or self.protected).popitem(last=False)
        return key


INDEXES = {"gpu_lfu": LFU, "gpu_clock": Clock, "gpu_slru": SegmentedLRU}
# Short cold-scan bursts (4-6 misses) must not wipe LFU frequencies / SLRU protected
# segments; a genuine hotspot shift still rebuilds after 8 misses at an idle boundary.
MISS_LIMIT = 8


class GPUFreeQueue:
    """Keep vLLM's free list authoritative and select only unreferenced blocks."""

    def __init__(self, native, policy, capacity, publish, *, event_sink=None, reset_cache_fn=None):
        if policy not in GPU_POLICIES:
            raise ValueError(f"Unsupported GPU cache policy: {policy}")
        self.native = native
        self.policy = policy
        self.capacity = capacity
        self.publish = publish
        self._event_sink = event_sink
        self._reset_cache_fn = reset_cache_fn
        self.lock = threading.RLock()
        self.version = 0
        self.hits = self.allocations = self.evictions = 0
        self.reset()

    def reset(self):
        with self.lock:
            self.reuse_observed = False
            self.zero_hit_streak = 0
            self.index = None if self.policy == "gpu_lru" else INDEXES[self.policy](self.capacity)
            self.empty = OrderedDict()
            self.cached = {}
            if self.index:
                self._track(self.native.get_all_free_blocks())

    def switch_policy(self, new_policy, *, reset_cache=True):
        if new_policy not in GPU_POLICIES:
            raise ValueError(f"Unsupported GPU cache policy: {new_policy}")
        with self.lock:
            if self.num_free_blocks != self.capacity:
                raise BlockingIOError("GPU KV blocks in use")
            previous = self.policy
            if reset_cache:
                if self._reset_cache_fn is not None:
                    if not self._reset_cache_fn():
                        raise BlockingIOError("GPU KV blocks in use")
                else:
                    for block in self.native.get_all_free_blocks():
                        if block.is_null or block.block_hash is None:
                            continue
                        if hasattr(block, "reset_hash") and callable(block.reset_hash):
                            block.reset_hash()
                        else:
                            block.block_hash = None
            self.policy = new_policy
            self.reset()
            self.version += 1
            return {
                "previous": previous,
                "gpu_policy": self.policy,
                "version": self.version,
                "cache_reset": bool(reset_cache),
            }

    def snapshot_counters(self):
        with self.lock:
            return {
                "prefix_block_hits": self.hits,
                "allocated_blocks": self.allocations,
                "evicted_blocks": self.evictions,
            }

    def reset_stats(self):
        with self.lock:
            self.hits = 0
            self.allocations = 0
            self.evictions = 0
            self.publish(self.hits, self.allocations, self.evictions)

    def request_finished(self, cached_tokens):
        """Forget stale priorities only at an idle boundary, never invalidate KV."""
        with self.lock:
            if self.policy not in ("gpu_lfu", "gpu_slru") or cached_tokens < 0:
                return False
            if cached_tokens:
                self.reuse_observed = True
                self.zero_hit_streak = 0
            elif self.reuse_observed:
                self.zero_hit_streak += 1
                if self.zero_hit_streak >= MISS_LIMIT and self.num_free_blocks == self.capacity:
                    self.reset()
                    return True
            return False

    @property
    def num_free_blocks(self):
        with self.lock:
            return self.native.num_free_blocks

    def get_all_free_blocks(self):
        with self.lock:
            return self.native.get_all_free_blocks()

    def _track(self, blocks):
        for block in blocks:
            key = block.block_id
            if block.block_hash is None:
                self.empty[key] = block
            else:
                self.cached[key] = block
                self.index.release(key)

    def append_n(self, blocks):
        events = None
        with self.lock:
            block_list = list(blocks)
            self.native.append_n(block_list)
            if self.index:
                self._track(block_list)
            if self._event_sink is not None:
                ts = monotonic_ns()
                events = [
                    {
                        "monotonic_ns": ts,
                        "operation": "release",
                        "block_hash": _encode_block_hash(block.block_hash),
                        "block_id": block.block_id,
                    }
                    for block in block_list
                    if not block.is_null and block.block_hash is not None
                ]
        if events:
            self._event_sink(events)

    def append(self, block):
        self.append_n([block])

    def remove(self, block):
        with self.lock:
            self.native.remove(block)
            if self.index:
                key = block.block_id
                if key in self.cached:
                    del self.cached[key]
                    self.index.pin(key)
                else:
                    del self.empty[key]

    def record_hits(self, groups):
        events = None
        with self.lock:
            ts = monotonic_ns() if self._event_sink is not None else 0
            if self._event_sink is not None:
                events = []
            for group in groups:
                for block in group:
                    if not block.is_null and block.block_hash is not None:
                        self.hits += 1
                        if self.index:
                            self.index.hit(block.block_id)
                        if events is not None:
                            events.append({
                                "monotonic_ns": ts,
                                "operation": "hit",
                                "block_hash": _encode_block_hash(block.block_hash),
                                "block_id": block.block_id,
                            })
            self.publish(self.hits, self.allocations, self.evictions)
        if events:
            self._event_sink(events)

    def _take_free(self):
        if self.empty:
            _, block = self.empty.popitem(last=False)
        else:
            block = self.cached.pop(self.index.victim())
        if block.ref_cnt or block.is_null:
            raise RuntimeError("GPU replacement index selected an unavailable block")
        self.native.remove(block)
        return block

    def popleft_n(self, n):
        events = None
        with self.lock:
            if not 0 <= n <= self.num_free_blocks:
                raise ValueError("Invalid GPU block allocation")
            if self.index:
                blocks = [self._take_free() for _ in range(n)]
            else:
                blocks = self.native.popleft_n(n)
            self.allocations += len(blocks)
            self.evictions += sum(block.block_hash is not None for block in blocks)
            self.publish(self.hits, self.allocations, self.evictions)
            if self._event_sink is not None and blocks:
                ts = monotonic_ns()
                events = []
                for block in blocks:
                    if block.block_hash is not None:
                        events.append({
                            "monotonic_ns": ts,
                            "operation": "evict",
                            "block_hash": _encode_block_hash(block.block_hash),
                            "block_id": block.block_id,
                        })
                    events.append({
                        "monotonic_ns": ts,
                        "operation": "allocate",
                        "block_hash": None,
                        "block_id": block.block_id,
                    })
        if events:
            self._event_sink(events)
        return blocks

    def popleft(self):
        return self.popleft_n(1)[0]


def install_queue(pool, policy, publish, *, event_sink=None):
    if not pool.enable_caching:
        raise RuntimeError("GPU policies require vLLM prefix caching")
    native_touch = pool.touch
    native_reset = pool.reset_prefix_cache
    queue = GPUFreeQueue(
        pool.free_block_queue,
        policy,
        pool.num_gpu_blocks - 1,
        publish,
        event_sink=event_sink,
        reset_cache_fn=native_reset,
    )

    def touch(blocks):
        native_touch(blocks)
        queue.record_hits(blocks)

    def reset_prefix_cache():
        if not native_reset():
            return False
        queue.reset()
        return True

    pool.free_block_queue = queue
    pool.touch = touch
    pool.reset_prefix_cache = reset_prefix_cache
    return queue
