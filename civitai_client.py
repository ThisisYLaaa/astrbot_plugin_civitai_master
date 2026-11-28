"""Civitai API 桥接：统一对齐 `civ_shared` 契约。

对外统一方法名：
- `fetch_version_by_hash(sha256_hex)`
- `fetch_model_detail(model_id, timeout=30.0)`
- `search_models(query="", ...)` -> dict {"items": [...], "metadata": {...}}
- `get_model_compact(...)`
- `download_model_file(...)` / `download_model_file_async(...)`
- `compute_sha256(...)` / `compute_sha256_async(...)`
- `parse_model_url(...)`
"""
from __future__ import annotations

from .netpool import ensure_civ_shared

_shared = ensure_civ_shared()

RED_API_V1 = _shared.RED_API_V1
resolve_autocivitai_dir = _shared.resolve_autocivitai_dir
ensure_civitai_api = _shared.ensure_civitai_api
compute_sha256 = _shared.compute_sha256
compute_sha256_async = _shared.compute_sha256_async
fetch_version_by_hash = _shared.fetch_version_by_hash
fetch_model_detail = _shared.fetch_model_detail
search_models = _shared.search_models
get_model_compact = _shared.get_model_compact
parse_model_url = _shared.parse_model_url
download_model_file = _shared.download_model_file
download_model_file_async = _shared.download_model_file_async
