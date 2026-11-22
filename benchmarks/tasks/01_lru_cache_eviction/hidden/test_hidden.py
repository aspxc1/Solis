from __future__ import annotations

from collections import OrderedDict
import random

from lru_cache import LRUCache


def test_put_existing_key_at_full_capacity_does_not_evict() -> None:
    cache = LRUCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("a", 10)
    assert len(cache) == 2
    assert cache.get("a") == 10
    assert cache.get("b") == 2

    # "b" was just read after "a", so adding "c" must evict "a".
    cache.put("c", 3)
    assert "a" not in cache
    assert cache.get("b") == 2
    assert cache.get("c") == 3


def test_none_value_stored_distinct_from_missing_key() -> None:
    cache = LRUCache(2)
    cache.put("empty", None)
    assert "empty" in cache
    assert cache.get("empty", default="fallback") is None
    assert cache.get("missing", default="fallback") == "fallback"


def test_capacity_one_eviction() -> None:
    cache = LRUCache(1)
    cache.put("x", 10)
    cache.put("x", 20)
    assert cache.get("x") == 20
    cache.put("y", 30)
    assert "x" not in cache
    assert cache.get("y") == 30


def test_randomized_differential_against_oracle() -> None:
    rng = random.Random(42)
    cap = 5
    cache = LRUCache(cap)
    oracle: OrderedDict[int, int] = OrderedDict()

    for step in range(200):
        key = rng.randint(0, 9)
        if rng.random() < 0.5:
            expected = oracle.get(key, -1)
            if key in oracle:
                oracle.move_to_end(key)
            assert cache.get(key, -1) == expected
        else:
            if key in oracle:
                oracle.move_to_end(key)
            elif len(oracle) >= cap:
                oracle.popitem(last=False)
            oracle[key] = step
            cache.put(key, step)
        assert len(cache) == len(oracle)
