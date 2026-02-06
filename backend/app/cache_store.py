from __future__ import annotations

import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Any

import pandas as pd

from .config import settings

try:
    from redis import Redis
except Exception:
    Redis = None


class CacheStore:
    def __init__(self) -> None:
        self.cache_dir = Path(settings.cache_dir).expanduser().resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = max(5, int(settings.cache_ttl_seconds))
        self.redis_client = self._connect_redis()

    def _connect_redis(self) -> Any | None:
        if not settings.redis_url or Redis is None:
            return None
        try:
            client = Redis.from_url(settings.redis_url, decode_responses=False)
            client.ping()
            return client
        except Exception:
            return None

    def _hash_key(self, namespace: str, key: str) -> str:
        raw = f"{namespace}::{key}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _namespace_dir(self, namespace: str) -> Path:
        path = self.cache_dir / namespace
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _meta_path(self, namespace: str, key_hash: str) -> Path:
        return self._namespace_dir(namespace) / f"{key_hash}.meta.json"

    def _data_path(self, namespace: str, key_hash: str, extension: str) -> Path:
        return self._namespace_dir(namespace) / f"{key_hash}.{extension}"

    def _load_meta(self, namespace: str, key_hash: str) -> dict[str, Any] | None:
        meta_path = self._meta_path(namespace, key_hash)
        if not meta_path.exists():
            return None
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _save_meta(self, namespace: str, key_hash: str, payload: dict[str, Any]) -> None:
        meta_path = self._meta_path(namespace, key_hash)
        meta_path.write_text(json.dumps(payload), encoding="utf-8")

    def _is_expired(self, payload: dict[str, Any]) -> bool:
        expires_at = float(payload.get("expires_at", 0))
        return expires_at > 0 and time.time() > expires_at

    def _cleanup_paths(self, namespace: str, key_hash: str) -> None:
        for extension in ("meta.json", "parquet", "pkl", "json", "bin"):
            path = self._namespace_dir(namespace) / f"{key_hash}.{extension}"
            if path.exists():
                try:
                    path.unlink()
                except Exception:
                    pass

    def get_dataframe(self, namespace: str, key: str) -> pd.DataFrame | None:
        key_hash = self._hash_key(namespace, key)

        if self.redis_client is not None:
            try:
                blob = self.redis_client.get(f"market-geometry:df:{namespace}:{key_hash}")
                if blob is not None:
                    frame = pickle.loads(blob)
                    if isinstance(frame, pd.DataFrame):
                        return frame
            except Exception:
                pass

        meta = self._load_meta(namespace, key_hash)
        if not meta:
            return None
        if self._is_expired(meta):
            self._cleanup_paths(namespace, key_hash)
            return None

        storage_format = str(meta.get("format", "parquet"))
        if storage_format == "parquet":
            path = self._data_path(namespace, key_hash, "parquet")
            if path.exists():
                try:
                    return pd.read_parquet(path)
                except Exception:
                    pass
        path = self._data_path(namespace, key_hash, "pkl")
        if not path.exists():
            return None
        try:
            frame = pd.read_pickle(path)
            if isinstance(frame, pd.DataFrame):
                return frame
            return None
        except Exception:
            return None

    def set_dataframe(
        self,
        namespace: str,
        key: str,
        frame: pd.DataFrame,
        ttl_seconds: int | None = None,
    ) -> None:
        if frame.empty:
            return

        key_hash = self._hash_key(namespace, key)
        ttl = ttl_seconds if ttl_seconds is not None else self.ttl_seconds
        ttl = max(5, int(ttl))

        if self.redis_client is not None:
            try:
                blob = pickle.dumps(frame, protocol=pickle.HIGHEST_PROTOCOL)
                self.redis_client.setex(f"market-geometry:df:{namespace}:{key_hash}", ttl, blob)
            except Exception:
                pass

        created_at = time.time()
        expires_at = created_at + ttl

        storage_format = "parquet"
        parquet_path = self._data_path(namespace, key_hash, "parquet")
        try:
            frame.to_parquet(parquet_path)
            pickle_path = self._data_path(namespace, key_hash, "pkl")
            if pickle_path.exists():
                pickle_path.unlink()
        except Exception:
            storage_format = "pickle"
            frame.to_pickle(self._data_path(namespace, key_hash, "pkl"))

        self._save_meta(
            namespace,
            key_hash,
            {
                "format": storage_format,
                "created_at": created_at,
                "expires_at": expires_at,
            },
        )

    def get_json(self, namespace: str, key: str) -> dict[str, Any] | None:
        key_hash = self._hash_key(namespace, key)

        if self.redis_client is not None:
            try:
                raw = self.redis_client.get(f"market-geometry:json:{namespace}:{key_hash}")
                if raw is not None:
                    payload = json.loads(raw.decode("utf-8"))
                    if isinstance(payload, dict):
                        return payload
            except Exception:
                pass

        meta = self._load_meta(namespace, key_hash)
        if not meta:
            return None
        if self._is_expired(meta):
            self._cleanup_paths(namespace, key_hash)
            return None

        path = self._data_path(namespace, key_hash, "json")
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                return payload
            return None
        except Exception:
            return None

    def set_json(
        self,
        namespace: str,
        key: str,
        payload: dict[str, Any],
        ttl_seconds: int | None = None,
    ) -> None:
        key_hash = self._hash_key(namespace, key)
        ttl = ttl_seconds if ttl_seconds is not None else self.ttl_seconds
        ttl = max(5, int(ttl))

        if self.redis_client is not None:
            try:
                self.redis_client.setex(
                    f"market-geometry:json:{namespace}:{key_hash}",
                    ttl,
                    json.dumps(payload).encode("utf-8"),
                )
            except Exception:
                pass

        created_at = time.time()
        expires_at = created_at + ttl
        path = self._data_path(namespace, key_hash, "json")
        path.write_text(json.dumps(payload), encoding="utf-8")
        self._save_meta(
            namespace,
            key_hash,
            {
                "format": "json",
                "created_at": created_at,
                "expires_at": expires_at,
            },
        )


cache_store = CacheStore()
