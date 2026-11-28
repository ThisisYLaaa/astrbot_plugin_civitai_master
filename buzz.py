"""Buzz 余额查询（tRPC buzz.getBuzzAccount，com/red 双通实测）。

非官方端点，失败时由调用方降级为本地消耗统计。
HTTP 层用 requests + 本插件自己的线程池（事件循环内 aiohttp 行为不可靠，
requests 同步调用经 civitai_api.py 大量验证稳定）。
"""
from __future__ import annotations

import asyncio
import time

import requests

from .netpool import pool_run

TRPC_URLS = [
    "https://civitai.red/api/trpc/buzz.getBuzzAccount",
    "https://civitai.com/api/trpc/buzz.getBuzzAccount",
]

_HEADERS = {
    "Accept": "application/json",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36",
}


def _fetch(api_key: str) -> dict | None:
    """同步查询（在线程池执行）。civitai.red 偶发 TLS 风控，每 URL 重试 2 次。"""
    headers = dict(_HEADERS, Authorization=f"Bearer {api_key}")
    params = {"batch": "1", "input": '{"json":{}}'}
    for url in TRPC_URLS:
        for attempt in range(2):
            try:
                r = requests.get(url, headers=headers, params=params, timeout=15)
                if r.status_code != 200:
                    break  # 非网络问题（如端点变更），换下一个 URL
                data = r.json()
                if isinstance(data, list) and data:
                    data = data[0]
                payload = ((data.get("result") or {}).get("data") or {}).get("json")
                if isinstance(payload, dict):
                    return {
                        "blue": int(payload.get("blue") or 0),
                        "green": int(payload.get("green") or 0),
                        "yellow": int(payload.get("yellow") or 0),
                    }
            except Exception:
                if attempt == 0:
                    time.sleep(1.5)
    return None


async def get_balance(api_key: str, timeout: int = 15) -> dict | None:
    """查询三色 Buzz 余额。返回 {"blue":n,"green":n,"yellow":n} 或 None。"""
    if not api_key:
        return None
    try:
        return await pool_run(_fetch, api_key)
    except Exception:
        return None
