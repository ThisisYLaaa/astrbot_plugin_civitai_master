"""模型新版本通知：定时轮询收藏夹/监控列表中模型的版本变化。

/notify add <名称|civitai_id> 把模型加入监控；调度器每小时检查一次，
发现新版本 → 推送到 notify_umo（AstrBot 会话 umo，配置项）。
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from astrbot.api import logger

from . import civitai_client as cc


class NotifyWatcher:
    def __init__(self, state_dir: Path):
        self.state_dir = state_dir
        self.path = state_dir / "notify_watch.json"
        self.data: dict = self._load()

    def _load(self) -> dict:
        if self.path.exists():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # ---------- 管理 ----------

    def add(self, model_id: int, name: str, version_id: int | None = None) -> dict:
        entry = {
            "model_id": model_id,
            "name": name,
            "version_id": version_id,
            "added_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "last_notified_version": version_id,
        }
        self.data[str(model_id)] = entry
        self._save()
        return entry

    def remove(self, key: str) -> bool:
        """key 可以是 model id 或名称。"""
        if key in self.data:
            del self.data[key]
            self._save()
            return True
        for mid, e in list(self.data.items()):
            if e.get("name", "").lower() == key.lower():
                del self.data[mid]
                self._save()
                return True
        return False

    def list_all(self) -> list[dict]:
        return list(self.data.values())

    # ---------- 检查 ----------

    async def check_once(self) -> list[dict]:
        """轮询所有监控模型，返回有新版本的列表。"""
        updates = []
        for mid, entry in list(self.data.items()):
            try:
                detail = await cc.fetch_model_detail(int(mid))
                versions = detail.get("modelVersions") or []
                if not versions:
                    continue
                latest = versions[0]
                latest_vid = latest.get("id")
                known = entry.get("last_notified_version")
                if known and latest_vid and latest_vid != known:
                    updates.append({
                        "model_id": int(mid),
                        "name": detail.get("name") or entry.get("name"),
                        "old_version": known,
                        "new_version": latest_vid,
                        "new_version_name": latest.get("name") or "",
                        "base": latest.get("baseModel") or "",
                        "trained_words": (latest.get("trainedWords") or [])[:5],
                        "url": f"https://civitai.red/models/{mid}?modelVersionId={latest_vid}",
                    })
                    entry["last_notified_version"] = latest_vid
                    entry["version_id"] = latest_vid
                    self._save()
                elif not known and latest_vid:
                    entry["last_notified_version"] = latest_vid
                    entry["version_id"] = latest_vid
                    self._save()
            except Exception as e:
                logger.warning(f"[CivitaiMaster] 通知检查失败 {mid}: {e}")
            await asyncio.sleep(0.6)
        return updates

    @staticmethod
    def format_update(u: dict) -> str:
        tw = ", ".join(u.get("trained_words") or [])[:80]
        return (
            f"🔔 收藏模型发新版！\n"
            f"{u['name']}\n"
            f"新版本: {u['new_version_name'] or u['new_version']} | 底模: {u['base']}\n"
            f"触发词: {tw or '无'}\n"
            f"🔗 {u['url']}"
        )
