"""Block replacement metadata. Allocation and transfer ownership stay with vLLM."""
from collections import OrderedDict, deque
from dataclasses import dataclass
import random


from contracts.cache import CPU_POLICIES

ALGORITHMS = tuple(CPU_POLICIES.values())


def lru2(entry):
    # Unreferenced and single-hit blocks leave before repeatedly loaded blocks.
    return entry.previous_access, entry.last_access


RANKERS = {"lfu": lambda entry: (entry.frequency, entry.last_access), "lru2": lru2}


@dataclass
class Entry:
    frequency: int
    last_access: int
    visited: bool
    inserted: int
    previous_access: int = 0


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
        self.entries[key] = Entry(0, self.sequence, self.algorithm == "clock", self.sequence)
        if self.algorithm == "clock" and self.free_slots:
            self.ring[self.free_slots.popleft()] = key
        elif self.algorithm in ("clock", "sieve"):
            self.ring.append(key)

    def access(self, keys):
        for key in keys:
            entry = self.entries.get(key)
            if entry is None:
                continue
            self.sequence += 1
            if entry.frequency:
                entry.previous_access = entry.last_access
            entry.frequency += 1
            entry.last_access = self.sequence
            entry.visited = True
            if self.algorithm == "lru":
                self.entries.move_to_end(key)

    def switched(self, algorithm):
        """Build new eviction metadata before committing a change of policy."""
        from dataclasses import replace
        new = ReplacementPolicy(algorithm)
        new.sequence = self.sequence
        new.rng.setstate(self.rng.getstate())
        order = sorted(self.entries, key=lambda key: self.entries[key].inserted)
        if algorithm == "lru":
            order.sort(key=lambda key: self.entries[key].last_access)
        for key in order:
            entry = self.entries[key]
            new.entries[key] = replace(entry, visited=algorithm == "clock" or entry.frequency > 0)
        if algorithm in ("clock", "sieve"):
            new.ring = list(order)
        return new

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

    def victims(self, eligible, count, *, cleared_out=None):
        candidates = [key for key in self.entries if key in eligible]
        if count < 0:
            raise ValueError("Victim count cannot be negative")
        if len(candidates) < count:
            return None
        if self.algorithm in ("fifo", "lru"):
            return candidates[:count]
        if self.algorithm in RANKERS:
            rank = RANKERS[self.algorithm]
            return sorted(candidates, key=lambda key: rank(self.entries[key]))[:count]
        if self.algorithm == "random":
            return self.rng.sample(candidates, count)
        selected = []
        while len(selected) < count:
            key = self.ring[self.hand]
            self.hand = (self.hand + 1) % len(self.ring)
            if key is None or key not in eligible or key in selected:
                continue
            if self.entries[key].visited:
                self.entries[key].visited = False
                if cleared_out is not None:
                    cleared_out.append(key)
            else:
                selected.append(key)
        return selected
