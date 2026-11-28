"""收藏夹轻量索引 `cloud_favorites.json`（派生文件，纯只读重建）。

契约：
- 原始 `favorites.json` 永远是**唯一真源**；本模块只读它、只写派生文件。
- 派生输出两份：`cloud_favorites.json`（名字 → id）与 `cloud_favorites.mapping.json`
  （旧键 → 新名字的逐条映射），两份带**同一个源指纹**（`favorites.json` 的 SHA256）。
- 生成过程绝不 `new FavoritesStore(...)`（那会 reload 并可能回写源文件），只用
  `json.loads(read_text())` 纯读（方案 §4.1.4 M8）。
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

INDEX_SCHEMA = 1
DEFAULT_INDEX_NAME = "cloud_favorites.json"
MAPPING_SUFFIX = ".mapping.json"


# ---------- 路径与指纹 ----------


def index_path(data_dir: Path, configured: str = "") -> Path:
    """Resolve the derived-index path.

    Args:
        data_dir: Plugin data directory.
        configured: `cloud_favorites_file` config value (empty = default name).

    Returns:
        Absolute path of `cloud_favorites.json` (or the configured file name).
    """
    name = (configured or "").strip()
    if not name:
        name = DEFAULT_INDEX_NAME
    candidate = Path(name)
    return candidate if candidate.is_absolute() else Path(data_dir) / candidate.name


def mapping_path(index_file: Path) -> Path:
    """Resolve the mapping file that sits next to the index.

    Args:
        index_file: Derived index path.

    Returns:
        Path like `cloud_favorites.mapping.json`.
    """
    name = index_file.name
    if name.endswith(".json"):
        return index_file.with_name(name[: -len(".json")] + MAPPING_SUFFIX)
    return index_file.with_name(name + MAPPING_SUFFIX)


def source_fingerprint(raw_bytes: bytes) -> str:
    """SHA256 of the source favorites bytes (the fingerprint both outputs carry).

    Args:
        raw_bytes: Bytes of `favorites.json`.

    Returns:
        Lowercase hex digest.
    """
    return hashlib.sha256(raw_bytes or b"").hexdigest()


# ---------- 纯构建 ----------


def _assign(bucket: dict[str, Any], base_name: str, value: Any, eco: str) -> str:
    """Insert one name → value pair, suffixing the ecosystem only on conflict.

    Args:
        bucket: Target mapping (mutated).
        base_name: Display short name from the entry.
        value: Value to store.
        eco: Ecosystem slug used for the disambiguation suffix.

    Returns:
        The key actually used.
    """
    name = base_name
    if name in bucket and bucket[name] != value:
        name = f"{base_name}_{eco}"
        n = 2
        while name in bucket and bucket[name] != value:
            name = f"{base_name}_{eco}{n}"
            n += 1
    bucket[name] = value
    return name


def _version_counts(models: dict[str, Any]) -> dict[int, int]:
    """Count how many favorites entries share one Civitai model id.

    Args:
        models: The `models` partition of favorites.json.

    Returns:
        Mapping model_id → number of distinct versions kept.
    """
    counts: dict[int, int] = {}
    for entry in models.values():
        if not isinstance(entry, dict):
            continue
        mid = entry.get("model_id")
        if isinstance(mid, int):
            counts[mid] = counts.get(mid, 0) + 1
    return counts


def build_index(
    data: dict[str, Any],
    *,
    source_sha256: str = "",
    updated_at: str = "",
) -> dict[str, Any]:
    """Build the derived index from a parsed favorites document.

    Args:
        data: Parsed `favorites.json` (only `models` is read; `local_only` is skipped).
        source_sha256: Fingerprint of the source bytes.
        updated_at: Timestamp to stamp into the file.

    Returns:
        Index document: `{schema, updated_at, source_sha256, base_models, loras}`.
    """
    models = (data or {}).get("models") or {}
    counts = _version_counts(models)
    base_models: dict[str, int] = {}
    loras: dict[str, Any] = {}

    for key in sorted(models.keys()):
        entry = models.get(key)
        if not isinstance(entry, dict):
            continue
        mid = entry.get("model_id")
        if not isinstance(mid, int):
            continue
        name = str(entry.get("name") or entry.get("civitai_name") or f"Model {mid}").strip()
        eco = str(entry.get("ecosystem") or "sdxl").strip() or "sdxl"
        mtype = str(entry.get("type") or "lora")
        vid = entry.get("version_id")

        if mtype == "checkpoint":
            _assign(base_models, name, mid, eco)
            continue
        # LoRA 一律带生态后缀：同名跨底模是常态
        lora_name = f"{name}_{eco}"
        if counts.get(mid, 0) > 1 and isinstance(vid, int):
            _assign(loras, lora_name, {"model_id": mid, "version_id": vid}, eco)
        else:
            _assign(loras, lora_name, mid, eco)

    return {
        "schema": INDEX_SCHEMA,
        "updated_at": updated_at or time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source_sha256": source_sha256,
        "base_models": base_models,
        "loras": loras,
    }


def build_mapping(
    data: dict[str, Any],
    index: dict[str, Any],
    *,
    source_sha256: str = "",
    updated_at: str = "",
) -> dict[str, Any]:
    """Build the old-key → new-name mapping document.

    Args:
        data: Parsed `favorites.json`.
        index: Result of `build_index` for the same source.
        source_sha256: Fingerprint of the source bytes.
        updated_at: Timestamp to stamp into the file.

    Returns:
        Mapping document with one row per favorites entry.
    """
    models = (data or {}).get("models") or {}
    rows: dict[str, Any] = {}
    lookup: dict[tuple[Any, Any, str], str] = {}
    for section, bucket in (("base_models", index.get("base_models") or {}),
                            ("loras", index.get("loras") or {})):
        for name, value in bucket.items():
            mid = value.get("model_id") if isinstance(value, dict) else value
            vid = value.get("version_id") if isinstance(value, dict) else None
            lookup[(mid, vid, section)] = name

    for key in sorted(models.keys()):
        entry = models.get(key)
        if not isinstance(entry, dict):
            continue
        mid = entry.get("model_id")
        vid = entry.get("version_id")
        eco = str(entry.get("ecosystem") or "sdxl")
        name = str(entry.get("name") or f"Model {mid}").strip()
        mtype = str(entry.get("type") or "lora")
        if mtype == "checkpoint":
            new_name = lookup.get((mid, None, "base_models")) or name
            section = "base_models"
        else:
            new_name = (lookup.get((mid, vid, "loras"))
                        or lookup.get((mid, None, "loras"))
                        or f"{name}_{eco}")
            section = "loras"
        rows[f"models:{key}"] = {
            "new_name": new_name,
            "section": section,
            "model_id": mid,
            "version_id": vid,
            "type": mtype,
            "ecosystem": eco,
            "locked": isinstance((index.get("loras") or {}).get(new_name), dict),
        }

    return {
        "schema": INDEX_SCHEMA,
        "updated_at": updated_at or time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source_sha256": source_sha256,
        "total": len(rows),
        "entries": rows,
    }


# ---------- 读写 ----------


def read_raw(favorites_file: Path) -> tuple[bytes, dict[str, Any]]:
    """Read the source favorites file without any store side effect.

    Args:
        favorites_file: Path to `favorites.json`.

    Returns:
        (raw bytes, parsed document); `({}, {})` when the file is missing or unusable.

    Raises:
        ValueError: When the file exists but is not a JSON object.
    """
    path = Path(favorites_file)
    if not path.is_file():
        return b"", {"models": {}, "local_only": {}}
    raw_bytes = path.read_bytes()
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"收藏夹源文件不是合法 JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("收藏夹源文件顶层不是对象")
    return raw_bytes, data


def _atomic_write(target: Path, payload: dict[str, Any]) -> None:
    """Write one JSON document through a same-directory temp file.

    Args:
        target: Destination path.
        payload: JSON-serializable document.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp{time.strftime('%H%M%S')}{id(payload) % 997}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(target)


def rebuild(
    *,
    favorites_file: Path,
    index_file: Path,
    mapping_file: Path | None = None,
) -> dict[str, Any]:
    """Rebuild both derived files from the source favorites file.

    Args:
        favorites_file: Source of truth (`favorites.json`).
        index_file: Destination of the derived index.
        mapping_file: Destination of the mapping; defaults to the sibling file.

    Returns:
        `{"base_models": n, "loras": n, "source_sha256": hex, "index": str, "mapping": str}`.

    Raises:
        ValueError: When the source file is unusable JSON.
    """
    raw_bytes, data = read_raw(favorites_file)
    stamp = source_fingerprint(raw_bytes)
    updated_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    index = build_index(data, source_sha256=stamp, updated_at=updated_at)
    mapping = build_mapping(data, index, source_sha256=stamp, updated_at=updated_at)
    target = Path(index_file)
    mapping_target = Path(mapping_file) if mapping_file else mapping_path(target)
    _atomic_write(target, index)
    _atomic_write(mapping_target, mapping)
    return {
        "base_models": len(index["base_models"]),
        "loras": len(index["loras"]),
        "source_sha256": stamp,
        "index": str(target),
        "mapping": str(mapping_target),
    }


def load_index_for_read(*, favorites_file: Path, index_file: Path) -> dict[str, Any]:
    """Return the derived index for answering queries, never writing for reads.

    Args:
        favorites_file: Source of truth.
        index_file: Existing derived index (may be missing or stale).

    Returns:
        A usable index: the on-disk one when its fingerprint matches, otherwise one
        built in memory from the current favorites bytes.
    """
    try:
        raw_bytes, data = read_raw(favorites_file)
    except ValueError:
        raw_bytes = b""
        data = {"models": {}, "local_only": {}}
    stamp = source_fingerprint(raw_bytes)
    target = Path(index_file)
    if target.is_file():
        try:
            on_disk = json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            on_disk = None
        if isinstance(on_disk, dict) and on_disk.get("source_sha256") == stamp:
            return on_disk
    return build_index(data, source_sha256=stamp)


def names(index: dict[str, Any], section: str) -> list[str]:
    """List the names of one section in stable order.

    Args:
        index: Derived index document.
        section: "base_models" or "loras".

    Returns:
        Sorted names.
    """
    bucket = (index or {}).get(section) or {}
    return sorted(str(name) for name in bucket.keys())


def lookup(index: dict[str, Any], section: str, name: str) -> dict[str, Any]:
    """Resolve one name to `{model_id, version_id}`.

    Args:
        index: Derived index document.
        section: "base_models" or "loras".
        name: Name as returned by `names`.

    Returns:
        `{"model_id": int|None, "version_id": int|None}` (both None when unknown).
    """
    value = ((index or {}).get(section) or {}).get((name or "").strip())
    if isinstance(value, dict):
        return {"model_id": value.get("model_id"), "version_id": value.get("version_id")}
    if isinstance(value, int):
        return {"model_id": value, "version_id": None}
    return {"model_id": None, "version_id": None}
