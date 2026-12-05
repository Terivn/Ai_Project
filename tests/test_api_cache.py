"""Kiểm thử đơn vị cho LRU cache, rate limiter và miền config của API."""

import pytest

from legal_rag.api.app import LRUCache, RateLimiter, create_app
from legal_rag.config import Settings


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


def test_lru_put_overwrite_cap_nhat_thu_tu_gan_nhat():
    """Ghi đè key có sẵn phải đưa key về cuối, không bị loại oan (R-03)."""
    cache = LRUCache(max_size=2)
    cache.put(("a",), {"value": 1})
    cache.put(("b",), {"value": 2})
    cache.put(("a",), {"value": 3})  # overwrite A
    cache.put(("c",), {"value": 4})

    # B là mục cũ nhất thật sự; A vừa ghi đè nên phải còn.
    assert cache.get(("b",)) is None
    assert cache.get(("a",)) == {"value": 3}
    assert cache.get(("c",)) == {"value": 4}
    assert cache.size == 2


def test_lru_overwrite_khong_tang_size_va_eviction_giu_invariant():
    cache = LRUCache(max_size=2)
    for value in range(5):
        cache.put(("a",), {"value": value})
        cache.put(("b",), {"value": value})
        assert cache.size == 2
        cache.put(("a",), {"value": value})
        assert cache.size == 2
    cache.put(("c",), {"value": 9})
    assert cache.size == 2
    # A vừa được dùng gần nhất, B là cũ nhất.
    assert cache.get(("b",)) is None


def test_lru_zero_tat_cache():
    """max_size=0 tắt cache: không lưu entry, không lỗi (R-04)."""
    cache = LRUCache(max_size=0)
    cache.put(("a",), {"value": 1})
    assert cache.get(("a",)) is None
    assert cache.size == 0
    assert cache.max_size == 0


def test_lru_tu_choi_max_size_am():
    with pytest.raises(ValueError, match="max_size"):
        LRUCache(max_size=-1)


def test_rate_limiter_blocks_after_limit_and_isolates_ips():
    limiter = RateLimiter(max_per_minute=2)

    assert limiter.check("127.0.0.1") is True
    assert limiter.check("127.0.0.1") is True
    assert limiter.check("127.0.0.1") is False

    # IP khác có cửa sổ riêng.
    assert limiter.check("127.0.0.2") is True


def test_rate_limiter_tu_choi_gioi_han_khong_hop_le():
    with pytest.raises(ValueError, match="max_per_minute"):
        RateLimiter(max_per_minute=0)
    with pytest.raises(ValueError, match="max_per_minute"):
        RateLimiter(max_per_minute=-1)


def test_rate_limiter_reset_sau_60s_bang_dong_ho_gia():
    now = [1000.0]
    limiter = RateLimiter(max_per_minute=1, clock=lambda: now[0])

    assert limiter.check("127.0.0.1") is True
    assert limiter.check("127.0.0.1") is False

    now[0] += 60.1  # không sleep thật
    assert limiter.check("127.0.0.1") is True


def test_rate_limiter_lay_clock_sau_khi_giu_lock():
    """Clock phải được đọc trong lock để timestamp theo đúng thứ tự (R-02)."""
    clock_while_locked: list[bool] = []
    limiter = RateLimiter(max_per_minute=2)

    def clock() -> float:
        clock_while_locked.append(limiter._lock.locked())
        return 1.0

    limiter._clock = clock
    assert limiter.check("127.0.0.1") is True
    assert clock_while_locked == [True]


def test_rate_limiter_don_cua_so_ip_het_han():
    """IP rời đi phải bị xoá khỏi map, không tích tụ vô hạn (R-02)."""
    now = [0.0]
    limiter = RateLimiter(max_per_minute=60, clock=lambda: now[0])
    for i in range(1000):
        assert limiter.check(f"10.0.{i // 256}.{i % 256}") is True
    assert len(limiter._windows) == 1000

    now[0] = 59.0
    assert limiter.check("active") is True  # chưa tới mốc dọn

    now[0] = 61.0
    assert limiter.check("new") is True  # kích hoạt dọn toàn bộ cửa sổ hết hạn
    assert set(limiter._windows) == {"active", "new"}


@pytest.mark.parametrize("value", [-1, -100])
def test_settings_tu_choi_cache_am(value):
    with pytest.raises(ValueError, match="cache_max_size"):
        Settings(cache_max_size=value)


@pytest.mark.parametrize("value", [0, -1])
def test_settings_tu_choi_rate_limit_nho_hon_1(value):
    with pytest.raises(ValueError, match="rate_limit_per_minute"):
        Settings(rate_limit_per_minute=value)


def test_settings_env_cache_va_rate_limit(monkeypatch):
    monkeypatch.delenv("LEGAL_RAG_CACHE_MAX_SIZE", raising=False)
    monkeypatch.delenv("LEGAL_RAG_RATE_LIMIT_PER_MINUTE", raising=False)

    defaults = Settings()
    assert defaults.cache_max_size == 100
    assert defaults.rate_limit_per_minute == 60

    monkeypatch.setenv("LEGAL_RAG_CACHE_MAX_SIZE", "0")
    monkeypatch.setenv("LEGAL_RAG_RATE_LIMIT_PER_MINUTE", "1")
    custom = Settings()
    assert custom.cache_max_size == 0
    assert custom.rate_limit_per_minute == 1

    monkeypatch.setenv("LEGAL_RAG_CACHE_MAX_SIZE", "-1")
    with pytest.raises(ValueError, match="cache_max_size"):
        Settings()

    monkeypatch.setenv("LEGAL_RAG_CACHE_MAX_SIZE", "1")
    monkeypatch.setenv("LEGAL_RAG_RATE_LIMIT_PER_MINUTE", "0")
    with pytest.raises(ValueError, match="rate_limit_per_minute"):
        Settings()


def test_create_app_validate_settings_bi_sua_sau_khoi_tao(monkeypatch):
    monkeypatch.delenv("LEGAL_RAG_CACHE_MAX_SIZE", raising=False)
    monkeypatch.delenv("LEGAL_RAG_RATE_LIMIT_PER_MINUTE", raising=False)
    settings = Settings()
    settings.cache_max_size = -1
    with pytest.raises(ValueError, match="cache_max_size"):
        create_app(settings)

    settings = Settings()
    settings.rate_limit_per_minute = 0
    with pytest.raises(ValueError, match="rate_limit_per_minute"):
        create_app(settings)
