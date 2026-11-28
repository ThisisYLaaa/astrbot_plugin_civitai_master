"""每日自动点赞领 Blue Buzz。

实测结论（2026-10-16）：
- 图流：GET /api/v1/images?sort=Newest（公开端点）
- 点赞：POST /api/trpc/reaction.toggle {"json":{"entityId":id,"entityType":"image","reaction":"Like","authed":true}}
  返回 "created"（新点赞，+2 Buzz）/ "removed"（移除，不得分）
- **com 与 red 共享反应状态**：固定用 com 点赞，跳过本地已赞记录
- 每日上限 50 次有效点赞 = 100 Blue Buzz

HTTP 层用 requests + to_thread（事件循环内 aiohttp 行为不可靠）。
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from astrbot.api import logger

from .netpool import pool_run

REACTION_URL = "https://civitai.com/api/trpc/reaction.toggle"
IMAGES_URL = "https://civitai.red/api/v1/images"

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36",
    "Accept": "application/json",
}

DEFAULT_LIMIT = 50
DEFAULT_DELAY = 1.5


class AutoLiker:
    def __init__(self, state_dir: Path, api_key: str):
        self.state_dir = state_dir
        self.api_key = api_key
        self.liked_path = state_dir / "liked_images.json"
        self.enabled = False
        self.daily_limit = DEFAULT_LIMIT
        self.delay = DEFAULT_DELAY
        self.nsfw_filter: str | None = None
        self._running = False

    # ---------- 状态 ----------

    def _load(self) -> dict:
        if self.liked_path.exists():
            try:
                return json.loads(self.liked_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save(self, data: dict):
        self.liked_path.parent.mkdir(parents=True, exist_ok=True)
        days = sorted(data.keys())[-3:]
        self.liked_path.write_text(
            json.dumps({d: data[d] for d in days}, ensure_ascii=False), encoding="utf-8"
        )

    def today_key(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def today_count(self) -> int:
        return len(self._load().get(self.today_key(), []))

    # ---------- 同步 HTTP（线程池执行） ----------

    def _fetch_images(self, pages: int = 3) -> list[int]:
        ids: list[int] = []
        for page in range(1, pages + 1):
            params = {"sort": "Newest", "limit": 100, "page": page}
            if self.nsfw_filter:
                params["nsfw"] = self.nsfw_filter
            try:
                r = requests.get(IMAGES_URL, params=params, headers=_HEADERS, timeout=20)
                if r.status_code != 200:
                    break
                items = (r.json() or {}).get("items") or []
                if not items:
                    break
                ids.extend(int(it["id"]) for it in items if it.get("id"))
            except Exception as e:
                logger.warning(f"[CivitaiMaster] 图流拉取失败: {e}")
                break
            time.sleep(0.5)
        return ids

    def _like(self, image_id: int) -> str:
        headers = {**_HEADERS, "Authorization": f"Bearer {self.api_key}",
                   "Content-Type": "application/json"}
        try:
            r = requests.post(
                REACTION_URL, headers=headers,
                json={"json": {
                    "entityId": image_id,
                    "entityType": "image",
                    "reaction": "Like",
                    "authed": True,
                }},
                timeout=15,
            )
            if r.status_code != 200:
                return f"http{r.status_code}"
            data = r.json()
            if isinstance(data, list) and data:
                data = data[0]
            return str(((data.get("result") or {}).get("data") or {}).get("json") or "?")
        except Exception as e:
            return f"error:{e}"

    # ---------- 核心 ----------

    async def run_once(self) -> dict:
        """执行一轮点赞。返回统计。"""
        if self._running:
            return {"ok": False, "msg": "上一轮还在跑"}
        if not self.api_key:
            return {"ok": False, "msg": "未配置 API key"}
        self._running = True
        stats = {"created": 0, "removed": 0, "failed": 0, "already": 0, "earned": 0}
        try:
            data = self._load()
            today = self.today_key()
            done: set[int] = set(data.get(today, []))
            remaining = max(self.daily_limit - len(done), 0)
            if remaining <= 0:
                return {"ok": True, "msg": f"今日已满 {self.daily_limit} 赞", **stats}

            candidates = await pool_run(self._fetch_images)
            for img_id in candidates:
                if stats["created"] >= remaining:
                    break
                if img_id in done:
                    stats["already"] += 1
                    continue
                res = await pool_run(self._like, img_id)
                if res == "created":
                    stats["created"] += 1
                    stats["earned"] += 2
                    done.add(img_id)
                elif res == "removed":
                    stats["removed"] += 1
                else:
                    stats["failed"] += 1
                    if stats["failed"] >= 5:
                        logger.warning("[CivitaiMaster] 连续失败，停止本轮")
                        break
                # 限速 + 抖动（防风控）
                await asyncio.sleep(self.delay + random.uniform(0, 0.7))
            data[today] = sorted(done)
            self._save(data)
            return {"ok": True, **stats}
        except Exception as e:
            logger.error(f"[CivitaiMaster] 自动点赞异常: {e}")
            return {"ok": False, "msg": str(e), **stats}
        finally:
            self._running = False

    # ---------- onboarding 检查 ----------
    #
    # 2026-11-04 修：原来只走 MCP `mcp.civitai.com` 的 whoami，那台机器连不上时
    # 整个自动点赞会被**硬拦**（11-02/03/04 连续三天白丢 100 Buzz/天）。
    # 现在主路径改成 tRPC `user.getSelfStatus`（同一份 onboarding 数据，走的还是
    # civitai.com 主站，点赞本身也在用），MCP 只做兜底；两者都不可用时**放行**并告警
    # ——让点赞自己去试，而不是被一个"检查"掐死。

    TRPC_SELF = "https://civitai.com/api/trpc/user.getSelfStatus?batch=1&input=" + (
        "%7B%220%22%3A%7B%22json%22%3A%7B%7D%7D%7D"  # {"0":{"json":{}}}
    )

    def _self_status_trpc(self) -> tuple[bool | None, str]:
        headers = {**_HEADERS, "Authorization": f"Bearer {self.api_key}"}
        r = requests.get(self.TRPC_SELF, headers=headers, timeout=20)
        if r.status_code != 200:
            raise RuntimeError(f"http{r.status_code}")
        payload = r.json()
        if isinstance(payload, list) and payload:
            payload = payload[0]
        data = ((payload or {}).get("result") or {}).get("data") or {}
        status = data.get("json") or {}
        onb = status.get("onboarding") or {}
        name = status.get("username", "")
        if onb.get("isOnboarded"):
            return True, name
        steps = onb.get("completedSteps") or []
        return False, f"未完成 onboarding（已完成: {','.join(steps) or '无'}）"

    def _whoami_mcp(self) -> tuple[bool, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "whoami", "arguments": {}}}
        r = requests.post("https://mcp.civitai.com/mcp", headers=headers,
                          json=body, timeout=20)
        data = r.json()
        sc = (data.get("result") or {}).get("structuredContent") or {}
        if sc.get("isOnboarded"):
            return True, sc.get("username", "")
        steps = sc.get("completedSteps") or []
        return False, f"未完成 onboarding（已完成: {','.join(steps) or '无'}）"

    async def check_onboarding(self) -> tuple[bool, str]:
        """onboarding 检查：tRPC 主路径 → MCP 兜底 → 都挂了就放行（fail-soft）。"""
        try:
            return await pool_run(self._self_status_trpc)
        except Exception as e:
            logger.warning(f"[CivitaiMaster] onboarding(tRPC) 检查失败: {e}")
        try:
            return await pool_run(self._whoami_mcp)
        except Exception as e:
            logger.warning(f"[CivitaiMaster] onboarding(MCP) 检查也失败，放行: {e}")
        return True, "onboarding 检查不可用，已跳过（不阻断点赞）"
