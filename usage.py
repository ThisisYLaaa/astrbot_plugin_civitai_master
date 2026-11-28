"""用量统计：每日出图数与 Buzz 消耗。

usage.json: {"2026-10-16": {"images": 3, "buzz": 37}}
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path


class UsageTracker:
    def __init__(self, state_dir: Path):
        self.state_dir = state_dir
        self.path = state_dir / "usage.json"

    def _load(self) -> dict:
        if self.path.exists():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save(self, data: dict):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        days = sorted(data.keys())[-30:]
        self.path.write_text(
            json.dumps({d: data[d] for d in days}, ensure_ascii=False), encoding="utf-8"
        )

    def record(self, images: int, buzz: int):
        today = datetime.now().strftime("%Y-%m-%d")
        data = self._load()
        day = data.setdefault(today, {"images": 0, "buzz": 0})
        day["images"] += images
        day["buzz"] += buzz
        self._save(data)

    def today(self) -> dict:
        return self._load().get(datetime.now().strftime("%Y-%m-%d"),
                                {"images": 0, "buzz": 0})

    def week(self) -> dict:
        data = self._load()
        today = datetime.now()
        total = {"images": 0, "buzz": 0}
        for i in range(7):
            d = (today - __import__("datetime").timedelta(days=i)).strftime("%Y-%m-%d")
            day = data.get(d)
            if day:
                total["images"] += day.get("images", 0)
                total["buzz"] += day.get("buzz", 0)
        return total
