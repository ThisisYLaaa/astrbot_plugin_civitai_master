"""模型收藏夹与生态契约：统一对齐 `AutoCivitai/civ_shared.py`。

v2 存储结构（favorites.json）：
- `models`: key = `"{model_id}@{version_id}"`（`model_id`/`version_id` 均为 `int`）
- `local_only`: key = 本地文件名 stem
"""
from __future__ import annotations

from .netpool import ensure_civ_shared

_shared = ensure_civ_shared()

DIR_TYPE = _shared.DIR_TYPE
BASE_TO_ECO = _shared.BASE_TO_ECO
MODEL_EXTS = _shared.MODEL_EXTS
CLOUD_ECOSYSTEMS = _shared.CLOUD_ECOSYSTEMS
VALID_ECOSYSTEMS = _shared.VALID_ECOSYSTEMS
CLOUD_COLD_START_SECONDS = _shared.CLOUD_COLD_START_SECONDS

normalize_ecosystem = _shared.normalize_ecosystem
normalize_base_family = _shared.normalize_base_family
normalize_model_type = _shared.normalize_model_type
build_air_urn = _shared.build_air_urn
is_cloud_supported = _shared.is_cloud_supported
compute_sha256 = _shared.compute_sha256
normalize_favorite_entry = _shared.normalize_favorite_entry
FavoritesStore = _shared.FavoritesStore

# 严格 v2 写路径的异常（收藏页用来区分 409 / 404 / 500）
StoreWriteError = _shared.StoreWriteError
EntryConflictError = _shared.EntryConflictError
EntryNotFoundError = _shared.EntryNotFoundError
build_favorite_entry = _shared.build_favorite_entry
merge_favorite_entry = _shared.merge_favorite_entry
