"""Tests for the serving layer: middleware, rate limiter, health checks."""

import time
import pytest

from src.serving.middleware import RateLimiter


class TestRateLimiter:
    """Test the in-memory rate limiter."""

    def test_allows_within_limit(self):
        limiter = RateLimiter(max_requests=5, window_seconds=60.0)
        for _ in range(5):
            assert limiter.is_allowed("client-1") is True

    def test_blocks_over_limit(self):
        limiter = RateLimiter(max_requests=3, window_seconds=60.0)
        for _ in range(3):
            limiter.is_allowed("client-1")

        assert limiter.is_allowed("client-1") is False

    def test_separate_clients(self):
        limiter = RateLimiter(max_requests=2, window_seconds=60.0)
        assert limiter.is_allowed("client-a") is True
        assert limiter.is_allowed("client-a") is True
        assert limiter.is_allowed("client-a") is False

        # Different client should still be allowed
        assert limiter.is_allowed("client-b") is True

    def test_get_remaining(self):
        limiter = RateLimiter(max_requests=5, window_seconds=60.0)
        assert limiter.get_remaining("client-1") == 5

        limiter.is_allowed("client-1")
        limiter.is_allowed("client-1")
        assert limiter.get_remaining("client-1") == 3

    def test_window_expiry(self):
        limiter = RateLimiter(max_requests=1, window_seconds=0.1)
        assert limiter.is_allowed("client-1") is True
        assert limiter.is_allowed("client-1") is False

        time.sleep(0.15)
        assert limiter.is_allowed("client-1") is True
