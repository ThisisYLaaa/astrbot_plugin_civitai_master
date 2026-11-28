"""CM 收藏夹 WebUI 的五条业务端点：只读写收藏，绝不读写任何配置。

身份（§12.2）：
- 只接受 Dashboard 登录身份；匿名由框架返回 401。
- Open API key 的登录主体（`request.username` 以 `api_key:` 开头）不是登录身份 → 403。
- 不接受表单/JSON 里传来的用户名。

数据（§12.3 / §12.4）：
- GET 只解析只读快照，绝不调用会迁移并写盘的 `FavoritesStore.reload()`。
- 写端点走 `FavoritesStore` 的严格 v2 写路径（同锁重读 + 原字节备份 + 只改目标条目），
  写成功后按同一源指纹重建派生索引 `cloud_favorites.json`。
- 展示字段白名单：key/revision/name/note/model_id/version_id/type/ecosystem/
  local_name/cloud_ready/file_hash（外加 section/use_count/added_at，均为收藏数据本身），
  不返回绝对路径、不返回上游原始错误。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

from astrbot.api import logger
from astrbot.api.web import error_response, json_response, request

from .favorites import FavoritesStore, normalize_favorite_entry
from .netpool import pool_run

try:  # 框架常量：Open API key 的登录主体前缀
    from astrbot.core.workspace import API_KEY_USERNAME_PREFIX
except Exception:  # pragma: no cover - 极旧框架兜底
    API_KEY_USERNAME_PREFIX = "api_key:"

SECTIONS = ("models", "local_only")
MAX_QUERY = 128
MAX_NOTE = 500
SORT_FIELDS = ("name", "added_at")
MAX_LIMIT = 100
DEFAULT_LIMIT = 30
DISPLAY_FIELDS = (
    "key", "section", "revision", "name", "note", "model_id", "version_id",
    "type", "ecosystem", "local_name", "cloud_ready", "file_hash",
    "use_count", "added_at",
)
_BAD_KEY_CHARS = re.compile(r"[\\/]|\.\.")


# ---------- 身份 ----------


def check_identity() -> Any | None:
    """Validate the caller identity shared by all five endpoints.

    Returns:
        An error response to return as-is, or None when the caller is allowed.
    """
    username = (getattr(request, "username", None) or "").strip()
    if not username:
        return error_response("需要 Dashboard 登录", status_code=401)
    if username.startswith(API_KEY_USERNAME_PREFIX):
        return error_response(
            "Open API key 不能作为收藏夹页的登录身份，请在 Dashboard 里登录后打开",
            status_code=403,
        )
    return None


# ---------- 快照与视图 ----------


def read_snapshot(favorites_file: Path) -> dict[str, Any]:
    """Read favorites JSON as-is (no store, no migration, no write).

    Args:
        favorites_file: Path to `favorites.json`.

    Returns:
        `{"models": {...}, "local_only": {...}}`.

    Raises:
        ValueError: When the file exists but is not a usable favorites document.
    """
    path = Path(favorites_file)
    if not path.is_file():
        return {"models": {}, "local_only": {}}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"收藏文件无法解析: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("收藏文件顶层不是对象")
    models, local_only = raw.get("models"), raw.get("local_only")
    if not isinstance(models, dict) or not isinstance(local_only, dict):
        raise ValueError("收藏文件分区结构异常")
    return {"models": models, "local_only": local_only}


def item_view(section: str, key: str, entry: dict[str, Any]) -> dict[str, Any]:
    """Shape one entry into the whitelisted display payload.

    Args:
        section: "models" or "local_only".
        key: Key inside that partition.
        entry: Raw entry from the snapshot.

    Returns:
        Display dict with `key` = `<section>:<key>` and its `revision`.
    """
    norm = normalize_favorite_entry(entry, is_local_only=(section == "local_only"))
    return {
        "key": f"{section}:{key}",
        "section": section,
        "revision": FavoritesStore.entry_revision(entry),
        "name": str(norm.get("name") or ""),
        "note": str(norm.get("note") or ""),
        "model_id": norm.get("model_id"),
        "version_id": norm.get("version_id"),
        "type": str(norm.get("type") or ""),
        "ecosystem": str(norm.get("ecosystem") or ""),
        "local_name": str(norm.get("local_name") or ""),
        "cloud_ready": bool(norm.get("cloud_ready")),
        "file_hash": str(norm.get("file_hash") or ""),
        "use_count": int(norm.get("use_count") or 0),
        "added_at": str(norm.get("added_at") or ""),
    }


def snapshot_items(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten a snapshot into display items (both partitions).

    Args:
        snapshot: Result of `read_snapshot`.

    Returns:
        List of display dicts, sorted by (name, key) for stable ordering.
    """
    items: list[dict[str, Any]] = []
    for section in SECTIONS:
        bucket = snapshot.get(section) or {}
        if not isinstance(bucket, dict):
            continue
        for key in sorted(bucket.keys()):
            entry = bucket.get(key)
            if isinstance(entry, dict):
                items.append(item_view(section, str(key), entry))
    return items


def _matches(item: dict[str, Any], needle: str) -> bool:
    """Case-insensitive substring match over the searchable fields.

    Args:
        item: Display item.
        needle: Lowercased query.

    Returns:
        True when any searchable field contains the needle.
    """
    if not needle:
        return True
    haystack = " ".join(
        str(item.get(field) or "")
        for field in ("name", "local_name", "note", "model_id", "version_id", "ecosystem", "type")
    ).lower()
    return needle in haystack


# ---------- 输入校验 ----------


def _int_param(raw: Any, name: str, *, minimum: int = 0) -> int:
    """Parse an integer query/JSON field.

    Args:
        raw: Raw value.
        name: Field name for the error message.
        minimum: Inclusive lower bound.

    Returns:
        The parsed integer.

    Raises:
        ValueError: When the value is not an integer >= minimum.
    """
    if isinstance(raw, bool) or raw is None:
        raise ValueError(f"{name} 必须是整数")
    try:
        value = int(str(raw).strip()) if not isinstance(raw, int) else raw
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是整数") from exc
    if value < minimum:
        raise ValueError(f"{name} 不能小于 {minimum}")
    return value


def _split_key(raw: Any) -> tuple[str, str]:
    """Split a `<section>:<key>` token into its two parts.

    Args:
        raw: Key token from query or JSON.

    Returns:
        (section, key).

    Raises:
        ValueError: When the token is malformed.
    """
    token = str(raw or "").strip()
    if not token or len(token) > 200:
        raise ValueError("key 不合法")
    section, _, key = token.partition(":")
    if section not in SECTIONS or not key:
        raise ValueError("key 必须是 models:<键> 或 local_only:<键>")
    if _BAD_KEY_CHARS.search(key):
        raise ValueError("key 里不允许出现路径分隔符")
    return section, key


def _json_body(payload: Any, allowed: tuple[str, ...]) -> dict[str, Any]:
    """Validate a JSON body against a field whitelist.

    Args:
        payload: Parsed JSON body.
        allowed: Allowed field names.

    Returns:
        The body with only allowed keys.

    Raises:
        ValueError: When the body is not an object or carries unknown keys.
    """
    if not isinstance(payload, dict):
        raise ValueError("请求体必须是 JSON 对象")
    unknown = sorted(set(payload.keys()) - set(allowed))
    if unknown:
        raise ValueError(f"不允许的字段: {', '.join(unknown)}")
    return payload


# ---------- 处理器 ----------


def build_handlers(plugin) -> dict[str, Callable[[], Any]]:
    """Build the five closures registered as CM web routes.

    Args:
        plugin: The CM plugin instance (favorites store, index helpers).

    Returns:
        Mapping handler name → zero-argument coroutine function.
    """

    def _favorites_file() -> Path:
        return Path(plugin.favorites.path)

    async def _snapshot() -> dict[str, Any]:
        return await pool_run(read_snapshot, _favorites_file())

    async def list_handler():
        denied = check_identity()
        if denied is not None:
            return denied
        query = request.query
        try:
            needle = str(query.get("q", "") or "").strip()[:MAX_QUERY].lower()
            offset = _int_param(query.get("offset", 0) or 0, "offset", minimum=0)
            limit = _int_param(query.get("limit", DEFAULT_LIMIT) or DEFAULT_LIMIT, "limit", minimum=1)
        except ValueError as exc:
            return error_response(str(exc), status_code=400)
        if limit > MAX_LIMIT:
            return error_response(f"limit 最大 {MAX_LIMIT}", status_code=400)
        sort_field = str(query.get("sort", "name") or "name").strip()
        if sort_field not in SORT_FIELDS:
            return error_response(f"sort 只支持 {'/'.join(SORT_FIELDS)}", status_code=400)
        try:
            snapshot = await _snapshot()
        except ValueError as exc:
            return error_response(str(exc), status_code=500)
        items = snapshot_items(snapshot)
        filtered = [item for item in items if _matches(item, needle)]
        if sort_field == "added_at":
            filtered.sort(key=lambda it: (str(it.get("added_at") or ""), str(it.get("key") or "")))
        else:
            filtered.sort(key=lambda it: (str(it.get("name") or "").lower(), str(it.get("key") or "")))
        page = filtered[offset:offset + limit]
        return json_response({
            "ok": True,
            "items": page,
            "total": len(filtered),
            "offset": offset,
            "limit": limit,
            "sort": sort_field,
            "sections": {
                "models": sum(1 for it in items if it["section"] == "models"),
                "local_only": sum(1 for it in items if it["section"] == "local_only"),
            },
        })

    async def detail_handler():
        denied = check_identity()
        if denied is not None:
            return denied
        try:
            section, key = _split_key(request.query.get("key", ""))
            snapshot = await _snapshot()
        except ValueError as exc:
            return error_response(str(exc), status_code=400)
        entry = (snapshot.get(section) or {}).get(key)
        if not isinstance(entry, dict):
            return error_response("收藏条目不存在", status_code=404)
        return json_response({"ok": True, "item": item_view(section, key, entry)})

    async def add_handler():
        denied = check_identity()
        if denied is not None:
            return denied
        try:
            body = _json_body(await request.json(default=None), ("model_id", "version_id"))
            model_id = _int_param(body.get("model_id"), "model_id", minimum=1)
            version_id = None
            if body.get("version_id") is not None:
                version_id = _int_param(body["version_id"], "version_id", minimum=1)
        except ValueError as exc:
            return error_response(str(exc), status_code=400)
        from . import civitai_client as cc
        try:
            detail = await cc.fetch_model_detail(model_id, raise_on_error=True)
        except Exception:
            return error_response("查询 Civitai 模型详情失败，请稍后再试", status_code=502)
        if not detail:
            return error_response("Civitai 上找不到该模型", status_code=404)
        if version_id is not None:
            versions = detail.get("modelVersions") or []
            if not any(int(v.get("id") or 0) == version_id for v in versions):
                return error_response("指定的版本不属于该模型", status_code=422)
        try:
            action, entry = await pool_run(
                plugin.favorites.add_from_civitai, detail, version_id=version_id
            )
        except Exception as exc:
            logger.warning(f"[CivitaiMaster] 收藏页入藏失败: {exc}")
            return error_response("写入收藏失败，原文件未改动", status_code=500)
        index_note = await pool_run(plugin.rebuild_cloud_index)
        section = "models"
        key = FavoritesStore.entry_key_of(entry, section)
        return json_response({
            "ok": True,
            "action": action,
            "item": item_view(section, key, entry),
            "index": index_note,
        })

    async def note_handler():
        denied = check_identity()
        if denied is not None:
            return denied
        try:
            body = _json_body(await request.json(default=None), ("key", "revision", "note"))
            section, key = _split_key(body.get("key"))
            revision = str(body.get("revision") or "").strip()
            note = body.get("note")
            if note is None or not isinstance(note, str):
                raise ValueError("note 必须是字符串")
            if len(note) > MAX_NOTE:
                raise ValueError(f"note 最多 {MAX_NOTE} 字")
        except ValueError as exc:
            return error_response(str(exc), status_code=400)
        try:
            entry = await pool_run(
                plugin.favorites.patch_entry, section, key, {"note": note},
                expect_revision=revision or None,
            )
        except Exception as exc:
            mapped = _map_store_error(exc)
            if mapped is not None:
                return mapped
            raise
        index_note = await pool_run(plugin.rebuild_cloud_index)
        return json_response({
            "ok": True,
            "item": item_view(section, key, entry),
            "index": index_note,
        })

    async def remove_handler():
        denied = check_identity()
        if denied is not None:
            return denied
        try:
            body = _json_body(await request.json(default=None), ("key", "revision"))
            section, key = _split_key(body.get("key"))
            revision = str(body.get("revision") or "").strip()
        except ValueError as exc:
            return error_response(str(exc), status_code=400)
        try:
            await pool_run(
                plugin.favorites.delete_entry_strict, section, key,
                expect_revision=revision or None,
            )
        except Exception as exc:
            mapped = _map_store_error(exc)
            if mapped is not None:
                return mapped
            raise
        index_note = await pool_run(plugin.rebuild_cloud_index)
        return json_response({
            "ok": True,
            "removed": f"{section}:{key}",
            "index": index_note,
            "note": "只移除了收藏记录，模型文件没有动",
        })

    return {
        "list": list_handler,
        "detail": detail_handler,
        "add": add_handler,
        "note": note_handler,
        "remove": remove_handler,
    }


def _map_store_error(exc: Exception) -> Any | None:
    """Map strict-write exceptions to public HTTP responses.

    按**类名**判定而不是 isinstance：`civ_shared` 在插件热重载边界之外会被
    `importlib.reload` 重建，异常类对象因此会换新（同名不同对象），isinstance 会漏判。

    Args:
        exc: Exception raised by the store.

    Returns:
        An error response for known failures, or None to re-raise.
    """
    names = {cls.__name__ for cls in type(exc).__mro__}
    if "EntryConflictError" in names:
        return error_response("条目已在别处被修改（revision 过期），请刷新后重试", status_code=409)
    if "EntryNotFoundError" in names:
        return error_response("收藏条目不存在", status_code=404)
    if "StoreWriteError" in names:
        logger.warning(f"[CivitaiMaster] 收藏写入中止: {exc}")
        return error_response("写入收藏失败，原文件未改动", status_code=500)
    return None
