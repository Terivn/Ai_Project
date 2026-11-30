"""Kiểm thử đơn vị cho LRU cache và rate limiter của API."""

from legal_rag.api.app import LRUCache, RateLimiter


def test_lru_cache_evicts_least_recently_used():
    cache = LRUCache(max_size=2)
    cache.put(("a",), {"value": 1})
    cache.put(("b",), {"value": 2})

    # Truy cập "a" để nó thành mục mới nhất; "b" trở thành cũ nhất.
    assert cache.get(("a",)) == {"value": 1}
    cache.put(("c",), {"value": 3})

    assert cache.get(("b",)) is None
    assert cache.get(("a",)) == {"value": 1}
    assert cache.get(("c",)) == {"value": 3}
    assert cache.size == 2
    assert cache.max_size == 2


def test_lru_cache_returns_none_for_missing_key():
    cache = LRUCache(max_size=1)
    assert cache.get(("missing",)) is None


def test_rate_limiter_blocks_after_limit_and_isolates_ips():
    limiter = RateLimiter(max_per_minute=2)

    assert limiter.check("127.0.0.1") is True
    assert limiter.check("127.0.0.1") is True
    assert limiter.check("127.0.0.1") is False

    # IP khác có cửa sổ riêng.
    assert limiter.check("127.0.0.2") is True
