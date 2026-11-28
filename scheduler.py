"""用量统计 + 定时调度器。

usage.json: {"2026-10-16": {"images": 3, "buzz": 37}}
state.json: {"last_autolike_date": "...", "last_notify_check": ts, "last_daily_report": "..."}
"""
from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from astrbot.api import logger


class Scheduler:
    """自包含定时调度：每 60s tick，触发 autolike / notify / 日报。"""

    def __init__(self, plugin):
        self.plugin = plugin
        self.state_path = plugin.data_dir / "state.json"
        self._task: asyncio.Task | None = None

    def _load(self) -> dict:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save(self, data: dict):
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def start(self):
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop())
            logger.info("[CivitaiMaster] 调度器已启动")

    def stop(self):
        if self._task and not self._task.done():
            self._task.cancel()

    async def _loop(self):
        while True:
            try:
                await self._tick()
            except Exception as e:
                logger.error(f"[CivitaiMaster] 调度 tick 异常: {e}")
            await asyncio.sleep(60)

    async def _tick(self):
        now = datetime.now()
        today = now.strftime("%Y-%m-%d")
        # 2026-11-04：Buzz 的日额度（点赞 50 / 关注 3 / 助推 1）全按 **UTC 日**重置，
        # 这里原来拿本地日期判断 → 北京时间 00:00~08:00 会「以为换日了」，把 UTC
        # 前一天的额度当新一天用（11-02 就是这么漏掉的）。统一改 UTC。
        utc_today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        state = self._load()

        daily = getattr(self.plugin, "daily", None)
        liker = self.plugin.liker

        # 1. 每日白拿链：每个 UTC 日一轮（领助推 +25 → 关注 3 人并立刻取关 +30）
        if daily and daily.enabled and state.get("last_daily_chain") != utc_today:
            logger.info("[CivitaiMaster] 每日白拿链触发（助推 / 关注→取关）")
            state["last_daily_chain"] = utc_today
            self._save(state)
            try:
                await self.plugin.run_daily_chain()
            except Exception as e:
                logger.error(f"[CivitaiMaster] 每日白拿链异常: {e}")

        # 2. 自动点赞：UTC 日内最多试 3 次、间隔 ≥ 30 分钟
        #    原来失败也算"今天跑过了"，一次网络抖动就白丢一天 100 Buzz（11-02~11-04 实测踩中）
        if liker and liker.enabled and liker.today_count() < liker.daily_limit:
            attempts = state.setdefault("autolike_attempts", {})
            for k in [k for k in list(attempts) if k != utc_today]:
                attempts.pop(k, None)
            n = int(attempts.get(utc_today, 0) or 0)
            last_ts = float(state.get("last_autolike_ts") or 0)
            if n < 3 and time.time() - last_ts > 1800:
                attempts[utc_today] = n + 1
                state["last_autolike_ts"] = time.time()
                state["last_autolike_date"] = utc_today
                self._save(state)
                logger.info(
                    f"[CivitaiMaster] 定时自动点赞触发（UTC {utc_today} 第 {n + 1}/3 次）"
                )
                await self.plugin._run_autolike_with_notify()

        # 2. 通知检查：每 N 小时
        watcher = self.plugin.notifier
        interval_h = float(self.plugin.config.get("notify_check_interval_hours", 1) or 1)
        last_check = float(state.get("last_notify_check") or 0)
        if watcher and watcher.list_all() and time.time() - last_check > interval_h * 3600:
            logger.info("[CivitaiMaster] 定时通知检查触发")
            updates = await watcher.check_once()
            if updates:
                await self.plugin._push_notify_updates(updates)
            state["last_notify_check"] = time.time()
            self._save(state)

        # 3. 日报：每天 HH:MM
        report_hour = int(self.plugin.config.get("daily_report_hour", 9) or 9)
        if (
            state.get("last_daily_report") != today
            and now.hour >= report_hour
        ):
            state["last_daily_report"] = today
            self._save(state)
            await self.plugin._push_daily_report()
