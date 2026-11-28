"""Civitai API 桥接：统一转发 `civitai_client` 标准接口（保留旧名兼容）。"""
from __future__ import annotations

from . import civitai_client as _cc

RED_API = _cc.RED_API_V1
_resolve_autocivitai_dir = _cc.resolve_autocivitai_dir
_ensure_civitai_api = _cc.ensure_civitai_api
by_hash = _cc.fetch_version_by_hash
model_detail = _cc.fetch_model_detail


async def search_models(query: str = "", **kwargs) -> list[dict]:
    """搜索模型（旧版 list 返回兼容包装，内部走 `civitai_client.search_models`）。"""
    res = await _cc.search_models(query=query, **kwargs)
    return res.get("items", [])
