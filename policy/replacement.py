"""Block replacement metadata. Allocation and transfer ownership stay with vLLM."""
from collections import OrderedDict, deque
from dataclasses import dataclass
import random


ALGORITHMS = ("fifo", "lru", "lfu", "clock", "sieve", "random")


@dataclass
class Entry:
    frequency: int
    last_access: int
    visited: bool


class ReplacementPolicy:
    def __init__(self, algorithm, seed=0):
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unsupported replacement algorithm: {algorithm}")
        self.algorithm = algorithm
        self.entries = OrderedDict()
        self.ring = []
        self.free_slots = deque()
        self.hand = 0
        self.sequence = 0
        self.rng = random.Random(seed)

    def insert(self, key):
        if key in self.entries:
            return
        self.sequence += 1
        self.entries[key] = Entry(0, self.sequence, self.algorithm == "clock")
        if self.algorithm == "clock" and self.free_slots:
            self.ring[self.free_slots.popleft()] = key
        elif self.algorithm in ("clock", "sieve"):
            self.ring.append(key)

    def access(self, keys):
        keys = list(keys)
        if not keys:
            return
        self.sequence += 1
        for key in keys:
            entry = self.entries.get(key)
            if entry is None:
                continue
            entry.frequency += 1
            entry.last_access = self.sequence
            entry.visited = True
            if self.algorithm == "lru":
                self.entries.move_to_end(key)

    def remove(self, key):
        if key not in self.entries:
            return
        del self.entries[key]
        if self.algorithm not in ("clock", "sieve"):
            return
        index = self.ring.index(key)
        if self.algorithm == "clock":
            self.ring[index] = None
            self.free_slots.append(index)
            return
        self.ring.pop(index)
        if index < self.hand:
            self.hand -= 1
        self.hand = self.hand % len(self.ring) if self.ring else 0

    def victims(self, eligible, count):
        candidates = [key for key in self.entries if key in eligible]
        if count < 0:
            raise ValueError("Victim count cannot be negative")
        if len(candidates) < count:
            return None
        if self.algorithm in ("fifo", "lru"):
            return candidates[:count]
        if self.algorithm == "lfu":
            return sorted(candidates, key=lambda key: (
                self.entries[key].frequency, self.entries[key].last_access
            ))[:count]
        if self.algorithm == "random":
            return self.rng.sample(candidates, count)
        selected = []
        while len(selected) < count:
            key = self.ring[self.hand]
            self.hand = (self.hand + 1) % len(self.ring)
            if key not in eligible or key in selected:
                continue
            if self.entries[key].visited:
                self.entries[key].visited = False
            else:
                selected.append(key)
        return selected
