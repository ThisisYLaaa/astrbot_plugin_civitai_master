"""每日白拿 Buzz —— 领取每日助推 + 关注领分的"关注即取关"花招。

额度与规则全部按 civitai/civitai 源码核对（2026-11-04，`src/server/rewards/active/*.reward.ts`）：

| 奖励 | 额度 | 触发 |
|---|---|---|
| `dailyBoost` | +25/天（cap 25） | POST `buzz.claimDailyBoostReward`，等于生图器里点"每日助推" |
| `firstDailyFollow` | +10/人，**3 人/天 = 30/天**（cap 30） | POST `user.toggleFollow` |
| `encouragement` | +2/赞，50 赞/天 = 100/天（cap 100） | 由 `autolike.AutoLiker` 负责 |
| `firstDailyPost` | +25/天 | 必须真的**发布**一张图（draft 不给），本模块不做 |

关键行为（源码实证，别被"关注"这个名字误导）：
1. **发奖只发生在"变成已关注"那一瞬**：`user.controller.ts` 里 `if (following) firstDailyFollowReward.apply(...)`；
   取关那支只 `track Delete`，**没有任何回收 Buzz 的逻辑** → 关注后立刻取关，分留着。
2. **同一个人只给一次，永远**：账本幂等键 `firstDailyFollow:<对方id>-<我id>-<我id>` 永不过期；
   官方 tooltip 原话 "If you unfollow and follow the same person, you will not get this reward again."
   所以本地 `followed_users.json` 记下每个用过的 id，永不重复。
3. 每天 3 个名额按 **UTC 日**重置（= 北京时间 08:00）。重复关注老面孔跨天被账本判重后，
   当天额度会还回来（`releaseCapForRefusedAward`），不浪费名额——但也不给分。

HTTP 层沿用 requests + asyncio.to_thread（AstrBot 事件循环内 aiohttp 不可靠）。
tRPC 调用格式实测（2026-11-04）：
- 查询 GET  `<trpc>/<route>?batch=1&input={"0":{"json":{...}}}`
  带 Date 参数时还要塞 superjson meta：`{"0":{"json":{...},"meta":{"values":{"start":["Date"]}}}`
- 变更 POST `<trpc>/<route>`，body `{"json": {...}}`（与 autolike 的 reaction.toggle 一致）
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import requests

from astrbot.api import logger

from .netpool import pool_run

TRPC = "https://civitai.com/api/trpc/"
IMAGES_URL = "https://civitai.red/api/v1/images"

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36",
    "Accept": "application/json",
}

FOLLOW_CAP = 3          # firstDailyFollow：每天前 3 个人 × 10 = 30 Blue Buzz
FOLLOW_REWARD = 10
BOOST_REWARD = 25


def _unwrap(payload) -> object:
    """tRPC 批量响应 → 真正的返回值（失败时抛错，不静默返回 None）。"""
    if isinstance(payload, list) and payload:
        item = payload[0] or {}
    else:
        item = payload or {}
    if isinstance(item, dict) and item.get("error"):
        err = item["error"]
        msg = ((err.get("json") or {}).get("message") if isinstance(err, dict) else None) or err
        raise RuntimeError(f"tRPC error: {str(msg)[:300]}")
    data = ((item or {}).get("result") or {}).get("data") if isinstance(item, dict) else None
    if isinstance(data, dict) and "json" in data:
        return data["json"]
    return data


class DailyFarmer:
    """每日白拿 Buzz：一次 boost 领取 + 3 次"关注→取关"。"""

    def __init__(
        self,
        state_dir: Path,
        api_key: str,
        follow_limit: int = FOLLOW_CAP,
        delay: float = 2.5,
    ):
        self.state_dir = state_dir
        self.api_key = api_key
        self.follow_limit = max(int(follow_limit or FOLLOW_CAP), 0)
        self.delay = max(float(delay or 2.5), 0.5)
        self.enabled = True
        self.state_path = state_dir / "followed_users.json"
        self._busy = False

    # ---------- 状态 ----------

    def _load(self) -> dict:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8")) or {}
            except Exception:
                return {}
        return {}

    def _save(self, data: dict):
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        by_day = data.get("by_day") or {}
        # 只留最近 30 天的按天记录；seen/farm 是永久账（同一个人永远只给一次分）
        keep = sorted(by_day.keys())[-30:]
        data["by_day"] = {k: by_day[k] for k in keep}
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.state_path)

    def seen_ids(self) -> set[int]:
        return {int(x) for x in (self._load().get("seen") or []) if str(x).isdigit()}

    def farm_ids(self) -> set[int]:
        return {int(x) for x in (self._load().get("farm") or []) if str(x).isdigit()}

    @staticmethod
    def utc_today() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def today_follow_count(self) -> int:
        return len((self._load().get("by_day") or {}).get(self.utc_today(), []))

    # ---------- HTTP ----------

    def _headers(self) -> dict:
        return {**_HEADERS, "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"}

    def _get(self, route: str, payload: dict | None = None, dates: list[str] | None = None):
        entry: dict = {"json": payload or {}}
        if dates:
            entry["meta"] = {"values": {k: ["Date"] for k in dates}}
        raw = json.dumps({"0": entry}, separators=(",", ":"))
        url = f"{TRPC}{route}?batch=1&input={quote(raw)}"
        r = requests.get(url, headers=self._headers(), timeout=25)
        if r.status_code != 200:
            raise RuntimeError(f"{route} http{r.status_code}: {r.text[:200]}")
        return _unwrap(r.json())

    def _post(self, route: str, payload: dict | None = None):
        r = requests.post(f"{TRPC}{route}", headers=self._headers(),
                          json={"json": payload or {}}, timeout=25)
        if r.status_code != 200:
            raise RuntimeError(f"{route} http{r.status_code}: {r.text[:200]}")
        return _unwrap(r.json())

    # ---------- 账户事实 ----------

    def self_profile(self) -> dict:
        return self._get("user.getSelfStatus") or {}

    def following_ids(self) -> set[int]:
        try:
            lst = self._get("user.getFollowingUsers") or []
        except Exception as e:
            logger.warning(f"[CivitaiMaster] 关注列表读取失败: {e}")
            return set()
        return {int(x) for x in lst if isinstance(x, (int, float))}

    def transactions(self, days: int = 2, limit: int = 200) -> list[dict]:
        now = datetime.now(timezone.utc)
        start = (now - timedelta(days=days)).strftime("%Y-%m-%dT00:00:00.000Z")
        end = (now + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        try:
            data = self._get(
                "buzz.getUserTransactions",
                {"start": start, "end": end, "accountTypes": ["blue"], "limit": limit},
                dates=["start", "end"],
            ) or {}
        except Exception as e:
            logger.warning(f"[CivitaiMaster] 账本查询失败: {e}")
            return []
        return data.get("transactions") or []

    def used_follows_today(self) -> int:
        """今天（UTC 日）账本里已经拿到的 firstDailyFollow 次数 —— 权威口径。"""
        today = self.utc_today()
        n = 0
        for t in self.transactions(days=1):
            det = t.get("details") or {}
            if det.get("type") != "firstDailyFollow":
                continue
            if str(t.get("date") or "").startswith(today):
                n += 1
        return n

    def backfill_seen(self, days: int = 180) -> int:
        """把历史账本里已发过 firstDailyFollow 的对方 id 补进 seen（别再白撞）。"""
        data = self._load()
        if data.get("backfilled_at"):
            return 0
        added = 0
        try:
            for t in self.transactions(days=days, limit=200):
                det = t.get("details") or {}
                if det.get("type") == "firstDailyFollow" and det.get("forId"):
                    data.setdefault("seen", [])
                    fid = int(det["forId"])
                    if fid not in data["seen"]:
                        data["seen"].append(fid)
                        added += 1
        except Exception as e:
            logger.warning(f"[CivitaiMaster] 关注奖励账本回填失败: {e}")
            return 0
        data["backfilled_at"] = datetime.now(timezone.utc).isoformat()
        self._save(data)
        logger.info(f"[CivitaiMaster] 关注奖励账本回填: +{added} 个已用过的 id")
        return added

    # ---------- 选人 ----------

    def _candidate_usernames(self, pages: int = 2, limit: int = 100) -> list[str]:
        """从最新图流里捞作者用户名（去重、保序）。"""
        names: list[str] = []
        seen: set[str] = set()
        for page in range(1, pages + 1):
            try:
                r = requests.get(
                    IMAGES_URL,
                    params={"sort": "Newest", "limit": limit, "page": page},
                    headers=_HEADERS,
                    timeout=25,
                )
                if r.status_code != 200:
                    break
                items = (r.json() or {}).get("items") or []
            except Exception as e:
                logger.warning(f"[CivitaiMaster] 图流拉取失败: {e}")
                break
            for it in items:
                u = (it.get("username") or "").strip()
                if u and u not in seen:
                    seen.add(u)
                    names.append(u)
            if not items:
                break
            time.sleep(0.4)
        return names

    # ---------- 核心：领取 / 关注 ----------

    async def claim_boost(self) -> dict:
        """领取每日助推 +25 Blue Buzz（每 UTC 日一次，重复调用无副作用）。"""
        if not self.api_key:
            return {"ok": False, "msg": "未配置 API key"}
        try:
            await pool_run(self._post, "buzz.claimDailyBoostReward", {})
            return {"ok": True, "earned": BOOST_REWARD, "msg": f"dailyBoost +{BOOST_REWARD}"}
        except Exception as e:
            return {"ok": False, "earned": 0, "msg": f"助推领取失败: {e}"}

    async def run_follows(self, want: int | None = None) -> dict:
        return await pool_run(self._run_follows_sync, want)

    def _run_follows_sync(self, want: int | None) -> dict:
        stat = {"ok": False, "done": 0, "earned": 0, "skipped": 0,
                "protected": 0, "errors": 0, "note": "", "targets": []}
        if not self.api_key:
            stat["note"] = "未配置 API key"
            return stat
        if self._busy:
            stat["note"] = "上一轮还在跑"
            return stat
        self._busy = True
        try:
            self.backfill_seen()
            me = self.self_profile()
            my_id = int(me.get("id") or 0)
            my_name = str(me.get("username") or "")

            # 权威额度：账本今天已经拿到几次
            used = self.used_follows_today()
            remaining = max(FOLLOW_CAP - used, 0)
            if want is None:
                want = remaining
            want = min(int(want), remaining)
            if want <= 0:
                stat.update(ok=True, note=f"今日已拿满 {FOLLOW_CAP} 次（+{FOLLOW_CAP * FOLLOW_REWARD} Buzz）")
                return stat

            # 已经在关注的人一律不碰：盲 toggle 会把主人真想要的关注取消掉
            following = self.following_ids()
            data = self._load()
            seen = {int(x) for x in (data.get("seen") or [])}

            for name in self._candidate_usernames():
                if stat["done"] >= want:
                    break
                if my_name and name.lower() == my_name.lower():
                    continue
                try:
                    creator = self._get("user.getCreator", {"username": name}) or {}
                except Exception:
                    stat["errors"] += 1
                    continue
                try:
                    uid = int(creator.get("id") or 0)
                except Exception:
                    continue
                if not uid or uid == my_id:
                    continue
                if creator.get("bannedAt") or creator.get("deletedAt"):
                    continue
                if uid in following:
                    stat["protected"] += 1
                    continue
                if uid in seen:
                    stat["skipped"] += 1
                    continue

                try:
                    res = self._post("user.toggleFollow", {"targetUserId": uid}) or {}
                except Exception as e:
                    stat["errors"] += 1
                    logger.warning(f"[CivitaiMaster] 关注 {name}({uid}) 失败: {e}")
                    continue
                if not res.get("following"):
                    # 说明本来就在关注（或服务端拒了）→ 记下来别再来
                    logger.info(f"[CivitaiMaster] {name}({uid}) 未进入关注状态，跳过")
                    seen.add(uid)
                    following.add(uid)
                    stat["protected"] += 1
                    continue

                # 分已经到账：立刻取关，列表保持干净（源码里取关不回收）
                time.sleep(1.2 + random.uniform(0, 0.8))
                try:
                    self._post("user.toggleFollow", {"targetUserId": uid})
                except Exception as e:
                    logger.warning(f"[CivitaiMaster] 取关 {name}({uid}) 失败（列表残留）: {e}")

                seen.add(uid)
                stat["done"] += 1
                stat["earned"] += FOLLOW_REWARD
                stat["targets"].append({"id": uid, "name": name})
                data.setdefault("farm", [])
                if uid not in data["farm"]:
                    data["farm"].append(uid)
                day = self.utc_today()
                data.setdefault("by_day", {}).setdefault(day, []).append(uid)
                data["seen"] = sorted(seen)[-5000:]
                self._save(data)
                logger.info(
                    f"[CivitaiMaster] 关注→取关 {name}({uid}) +{FOLLOW_REWARD} Blue Buzz "
                    f"（今日 {used + stat['done']}/{FOLLOW_CAP}）"
                )
                time.sleep(self.delay + random.uniform(0, 0.8))
            stat["ok"] = True
            stat["note"] = (
                f"完成 {stat['done']} 人 / 今日 {used + stat['done']}/{FOLLOW_CAP}"
                if stat["done"] else "没找到合适的新面孔（候选都关注过或已在关注列表）"
            )
            return stat
        except Exception as e:
            logger.error(f"[CivitaiMaster] 关注领分异常: {e}")
            stat["note"] = str(e)
            return stat
        finally:
            self._busy = False

    async def run_all(self, claim: bool = True) -> dict:
        """一次跑完：领助推 + 关注领分。"""
        out: dict = {"boost": None, "follows": None}
        if claim:
            out["boost"] = await self.claim_boost()
        out["follows"] = await self.run_follows()
        return out

    # ---------- 状态 ----------

    def status(self) -> dict:
        data = self._load()
        return {
            "enabled": self.enabled,
            "today": self.today_follow_count(),
            "cap": self.follow_limit or FOLLOW_CAP,
            "used_by_ledger": None,
            "seen": len(data.get("seen") or []),
            "farm": len(data.get("farm") or []),
            "by_day": data.get("by_day") or {},
            "backfilled_at": data.get("backfilled_at"),
        }

    async def unfollow_all_farm(self) -> dict:
        """清理"关注了但取关那一步没成功"的残留（只动 farm 账里的）。

        口径（2026-11-04 收紧）：只处理 **当前仍在关注** 且 **在本插件 farm 账里** 的 id。
        `seen` 里的老 id 不在清理范围 —— 那些多是主人自己关注过的画师（只是恰好拿过奖励），
        动它们等于删掉真关注。
        """
        return await pool_run(self._unfollow_all_farm_sync)

    def _unfollow_all_farm_sync(self) -> dict:
        res = {"ok": False, "removed": [], "kept": [], "errors": 0}
        try:
            following = self.following_ids()
            farm = self.farm_ids()
            for uid in sorted(following):
                if uid not in farm:
                    res["kept"].append(uid)
                    continue
                try:
                    self._post("user.toggleFollow", {"targetUserId": uid})
                    res["removed"].append(uid)
                    time.sleep(1.0 + random.uniform(0, 0.6))
                except Exception as e:
                    res["errors"] += 1
                    logger.warning(f"[CivitaiMaster] 取关 {uid} 失败: {e}")
            res["ok"] = True
            return res
        except Exception as e:
            res["error"] = str(e)
            return res
