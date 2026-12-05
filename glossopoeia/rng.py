"""Deterministic, layer-isolated seeded random number generation."""

from __future__ import annotations

import hashlib
import random
from typing import Sequence, TypeVar

T = TypeVar("T")


class SeededRNG:
    """
    Deterministic PRNG supporting named child streams via SHA-256 salting.

    Isolating each linguistic layer (phonology, phonotactics, morphology, syntax,
    lexicon) onto its own deterministic child stream guarantees that editing a
    downstream parameter (e.g., changing word order from SOV to VSO) never
    perturbs upstream random draws (e.g., the phoneme inventory).
    """

    def __init__(self, seed: int | str, salt: str = "root"):
        self.seed_str = str(seed)
        self.salt = salt
        digest = hashlib.sha256(f"{self.seed_str}::{salt}".encode("utf-8")).digest()
        int_seed = int.from_bytes(digest[:8], "big")
        self._rng = random.Random(int_seed)

    def fork(self, sub_salt: str) -> "SeededRNG":
        return SeededRNG(self.seed_str, f"{self.salt}/{sub_salt}")

    def random(self) -> float:
        return self._rng.random()

    def uniform(self, a: float, b: float) -> float:
        return self._rng.uniform(a, b)

    def gauss(self, mu: float, sigma: float) -> float:
        return self._rng.gauss(mu, sigma)

    def randint(self, a: int, b: int) -> int:
        return self._rng.randint(a, b)

    def choice(self, seq: Sequence[T]) -> T:
        return self._rng.choice(seq)

    def choices(self, population: Sequence[T], weights: Sequence[float] | None = None, k: int = 1) -> list[T]:
        return self._rng.choices(population, weights=weights, k=k)

    def sample(self, population: Sequence[T], k: int) -> list[T]:
        return self._rng.sample(population, k)

    def shuffle(self, x: list[T]) -> None:
        self._rng.shuffle(x)

    def weighted_choice(self, items: dict[T, float]) -> T:
        keys = list(items.keys())
        weights = [max(0.0, float(items[k])) for k in keys]
        total = sum(weights)
        if total <= 0:
            return self._rng.choice(keys)
        return self._rng.choices(keys, weights=weights, k=1)[0]

    def bernoulli(self, p: float) -> bool:
        return self._rng.random() < p
