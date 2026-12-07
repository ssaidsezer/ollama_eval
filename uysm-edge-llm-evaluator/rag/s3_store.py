"""Document storage in MinIO (S3). Objects are only written and read, never deleted."""

from __future__ import annotations

from typing import Iterator

import urllib3
from minio import Minio

from .config import S3_ACCESS_KEY, S3_BUCKET, S3_ENDPOINT, S3_SECRET_KEY


def _client() -> Minio:
    if not S3_ENDPOINT:
        raise RuntimeError("S3_ENDPOINT tanımlı değil.")
    # shortcut: plain HTTP, the endpoint is a local SSH tunnel; add TLS if MinIO is ever exposed.
    return Minio(
        S3_ENDPOINT,
        access_key=S3_ACCESS_KEY,
        secret_key=S3_SECRET_KEY,
        secure=False,
        http_client=urllib3.PoolManager(
            timeout=urllib3.Timeout(connect=5, read=60),
            retries=urllib3.Retry(total=2, backoff_factor=0.5),
        ),
    )


def put_pdf(key: str, path: str) -> None:
    _client().fput_object(S3_BUCKET, key, path, content_type="application/pdf")


def open_pdf(key: str) -> Iterator[bytes]:
    response = _client().get_object(S3_BUCKET, key)  # fails here, before streaming starts

    def stream() -> Iterator[bytes]:
        try:
            yield from response.stream(65536)
        finally:
            response.close()
            response.release_conn()

    return stream()


def list_objects() -> list[dict]:
    return [
        {"key": item.object_name, "size": item.size, "modified": item.last_modified.isoformat()}
        for item in _client().list_objects(S3_BUCKET, recursive=True)
    ]


def put_stream(key: str, stream, content_type: str) -> None:
    # Unknown length: MinIO reads the stream in parts instead of holding the file in memory.
    _client().put_object(S3_BUCKET, key, stream, length=-1, part_size=10 * 1024 * 1024, content_type=content_type)


def download_to(key: str, path: str) -> None:
    _client().fget_object(S3_BUCKET, key, path)


def ping() -> None:
    if not _client().bucket_exists(S3_BUCKET):
        raise RuntimeError(f"'{S3_BUCKET}' kovası yok.")
