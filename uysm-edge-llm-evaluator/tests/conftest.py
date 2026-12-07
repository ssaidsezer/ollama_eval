"""Tests must never reach the real servers named in .env."""

from __future__ import annotations

import pytest

from rag import pg_store, s3_store


@pytest.fixture(autouse=True)
def no_real_servers(monkeypatch):
    monkeypatch.setattr(pg_store, "PG_DSN", "")
    monkeypatch.setattr(s3_store, "S3_ENDPOINT", "")
