"""Civitai 大师 — AstrBot 插件入口。

功能（统一 /civ 子指令入口，参考 sd_webui 插件的子指令模式）：
- /civ cf <模型名> <提示词> [参数] — 云端生图（优先收藏夹模型，提交+每秒轮询）
- /civ fav list|add|remove|note|scan|info — 收藏夹管理
- /civ buzz — Buzz 三色余额与消耗
- /civ autolike on|off|now|status — 每日自动点赞领 Blue Buzz（定时调度）
- /civ notify add|remove|list|check — 收藏模型新版本通知（定时轮询）
- LLM function calling 工具（AI 主动搜模型/生图/查余额）

配置项见 _conf_schema.json。
"""
import asyncio
import json
import re
import uuid
from pathlib import Path

from astrbot.api import logger
from astrbot.api.event import MessageChain, MessageEventResult, filter, AstrMessageEvent
from astrbot.api.message_components import Node, Plain
from astrbot.api.star import Context, Star, StarTools, register

from .autolike import AutoLiker
from .buzz import get_balance
from .cloud import CloudGenError, OrchestrationClient
from .daily import DailyFarmer, FOLLOW_CAP, FOLLOW_REWARD
from .favorites import FavoritesStore, is_cloud_supported
from .notify import NotifyWatcher
from .scheduler import Scheduler
from .usage import UsageTracker
from .netpool import pool_run
from . import civitai_client as cc

HELP_TEXT = """☁️ Civitai 大师 — 命令列表（/civ 子指令）

/civ cf <底模名> <提示词> [参数] — 云端生图（底模须在收藏夹中）
  参数: --lora 名:权重(可多次) --neg 负词 --w 宽 --h 高 --steps 步数 --cfg 引导 --seed 种子 --n 数量
  例: /civ cf waiANIMA 1girl, silver hair --lora firefly:0.8 --neg worst quality
/civ fav list [类型] — 收藏夹列表（checkpoint/lora）
/civ fav add <civitai_id> — 按 civitai 模型 id 入藏（写入后自动重建索引）
/civ fav remove <名称> — 移除
/civ fav note <名称> <备注> — 改备注
/civ fav scan — 重新扫描本地模型目录并补全
/civ fav info <名称> — 查看详情（触发词/生态/来源）
/civ cloudfav rebuild — 重建收藏夹轻量索引（cloud_favorites.json + 逐条映射）
/civ buzz — Buzz 三色余额 + 今日本地消耗
/civ autolike on|off|now|status — 每日自动点赞领 Buzz（50 赞/天上限）
/civ daily status|now|boost|follows|clean — 每日白拿（助推 +25 / 关注 3 人 +30，关注后自动取关）
/civ notify add <名称|id>|remove|list|check — 收藏模型新版本通知

NSFW 生图口径：默认**不声明成熟内容** —— 不声明成熟内容时平台不拦，blue 一样结算、分级由平台判；
只有显式 allow_mature_content=true 才算「声明成熟」，那种走 Yellow，余额不足只做提示（改用默认路径可继续出图），
本地不预检余额、不阻止重试。配置 allow_nsfw_generation=false 只拒绝 NSFW 意图，跟余额无关。"""

# 已知 flag -> 是否消耗下一个 token 作为值
FLAGS_WITH_VALUE = {
    "--lora", "--neg", "--w", "--width", "--h", "--height",
    "--steps", "--cfg", "--seed", "--n", "--num", "--eco",
}

PLUGIN_NAME = "astrbot_plugin_civitai_master"


@register(
    "astrbot_plugin_civitai_master",
    "半言",
    "Civitai 云端生图 + 模型收藏夹 + Buzz 经济自动化（Orchestration API）",
    "1.3.1",
)
class CivitaiMasterPlugin(Star):
    def __init__(self, context: Context, config: dict = None):
        super().__init__(context)
        self.config = config or {}
        # 画图总开关：关闭后不注入 LLM 工具，/civ cf 也不可用
        self.draw_enabled = bool(self.config.get("enable_draw", True))
        self.data_dir: Path = StarTools.get_data_dir("astrbot_plugin_civitai_master")
        self.temp_dir = self.data_dir / "temp"
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.favorites = FavoritesStore(self.data_dir / "favorites.json")
        self.usage = UsageTracker(self.data_dir)
        self.liker = AutoLiker(self.data_dir, (self.config.get("api_key") or "").strip())
        self.liker.enabled = bool(self.config.get("autolike_enabled", False))
        self.liker.daily_limit = int(self.config.get("autolike_daily_limit", 50) or 50)
        self.liker.delay = float(self.config.get("autolike_delay", 1.5) or 1.5)
        self.liker.nsfw_filter = (self.config.get("autolike_nsfw") or "").strip() or None
        self.notifier = NotifyWatcher(self.data_dir)
        self.daily = DailyFarmer(
            self.data_dir,
            (self.config.get("api_key") or "").strip(),
            follow_limit=int(self.config.get("daily_follow_count", FOLLOW_CAP) or FOLLOW_CAP),
            delay=float(self.config.get("daily_delay", 2.5) or 2.5),
        )
        self.daily.enabled = bool(self.config.get("daily_enabled", True))
        self.scheduler = Scheduler(self)
        self._client: OrchestrationClient | None = None
        self._scan_task: asyncio.Task | None = None
        # 登录服务（AutoCivitai app.py）地址：登录/状态查询功能读这一项
        self.login_service_url = (
            self.config.get("login_service_url") or "http://127.0.0.1:8600"
        ).strip()

        # LLM function calling 工具 —— 三档注册矩阵（见 llm_tools 模块头）：
        #   A 档 enable_draw=false + U6=false            → 0 个 civ_*
        #   B 档 enable_draw=false + U6=true（默认）      → 只读 7 个规范名（+3 只读别名）
        #   C 档 enable_draw=true                        → 9 个规范名（+5 兼容名）
        # register_llm_tools 内部会先摘掉本插件不在目标集合里的旧工具，热重载换档也准。
        self.readonly_tools_when_draw_off = bool(
            self.config.get("enable_readonly_tools_when_draw_off", True)
        )
        try:
            from .llm_tools import register_llm_tools
            registered = register_llm_tools(
                self,
                draw_enabled=self.draw_enabled,
                readonly_when_off=self.readonly_tools_when_draw_off,
            )
            if not self.draw_enabled:
                logger.info(
                    f"[CivitaiMaster] 画图已关闭（enable_draw=false）："
                    f"{'注册只读工具' if self.readonly_tools_when_draw_off else '不注册任何 LLM 工具'}"
                    f"（本次新注册 {registered} 个）"
                )
        except Exception as e:
            logger.error(f"[CivitaiMaster] LLM 工具注册失败: {e}")

        # 收藏夹 WebUI（五条业务端点；只在 Dashboard 登录身份下可用）
        self._register_web_api()

        # 收藏夹为空时后台自动扫描填充
        if not self.favorites.list_all():
            self._scan_task = asyncio.create_task(self._background_scan())
        # 定时调度器
        self.scheduler.start()

    # ---------- 基础设施 ----------

    @property
    def client(self) -> OrchestrationClient:
        if self._client is None:
            self._client = OrchestrationClient(self.config.get("api_key", ""))
        return self._client

    @property
    def models_root(self) -> Path:
        p = (self.config.get("sd_models_root") or "").strip()
        return Path(p) if p else Path.home() / "sd-webui-forge-neo" / "models"

    # ---------- 派生索引（cloud_favorites.json） ----------

    def cloud_index_path(self) -> Path:
        """收藏夹轻量索引的落地路径（`cloud_favorites_file` 可改文件名）。"""
        from .cloud_favorites import index_path
        return index_path(self.data_dir, self.config.get("cloud_favorites_file") or "")

    def cloud_index(self) -> dict:
        """读索引给工具/指令用；指纹过期就地内存重建，**不写盘**。"""
        from .cloud_favorites import load_index_for_read
        return load_index_for_read(
            favorites_file=self.favorites.path, index_file=self.cloud_index_path()
        )

    def rebuild_cloud_index(self) -> str:
        """写成功后重建派生索引；失败只记日志并返回提示串，不打断主流程。"""
        try:
            from .cloud_favorites import mapping_path, rebuild
            idx = self.cloud_index_path()
            stats = rebuild(
                favorites_file=self.favorites.path,
                index_file=idx,
                mapping_file=mapping_path(idx),
            )
            return f"索引已重建（底模 {stats['base_models']} / LoRA {stats['loras']}）"
        except Exception as e:
            logger.warning(f"[CivitaiMaster] 派生索引重建失败: {e}")
            return "收藏已修改，索引待重建（可 /civ cloudfav rebuild）"

    # ---------- 收藏夹 WebUI 端点 ----------

    def _register_web_api(self) -> None:
        """注册收藏夹页的五条业务端点（只读写收藏，不碰配置）。"""
        try:
            from .web_favorites import build_handlers
            routes = [
                ("/web/favorites", ["GET"], "list"),
                ("/web/favorites/detail", ["GET"], "detail"),
                ("/web/favorites/add", ["POST"], "add"),
                ("/web/favorites/note", ["POST"], "note"),
                ("/web/favorites/remove", ["POST"], "remove"),
            ]
            handlers = build_handlers(self)
            for route, methods, key in routes:
                self.context.register_web_api(
                    route=f"/{PLUGIN_NAME}{route}",
                    view_handler=handlers[key],
                    methods=methods,
                    desc=f"Civitai 大师 · 收藏夹 {route}",
                )
            logger.info("[CivitaiMaster] 收藏夹 WebUI 端点已注册: 5 条")
        except Exception:
            import traceback
            logger.error("[CivitaiMaster] 收藏夹 WebUI 端点注册失败:\n%s", traceback.format_exc())

    def _check_key(self) -> str | None:
        if not (self.config.get("api_key") or "").strip():
            return "❌ 未配置 Civitai API key，请在插件配置中填写"
        return None

    async def _background_scan(self):
        try:
            await asyncio.sleep(3)
            stats = await self.favorites.scan_local(
                self.models_root,
                hash_lookup=cc.fetch_version_by_hash,
                detail_fetcher=cc.fetch_model_detail,
            )
            logger.info(f"[CivitaiMaster] 收藏夹自动扫描完成: {stats}")
        except Exception as e:
            logger.error(f"[CivitaiMaster] 后台扫描失败: {e}")

    async def terminate(self):
        self.scheduler.stop()
        if self._scan_task and not self._scan_task.done():
            self._scan_task.cancel()
        if self._client:
            self._client.close()
        try:
            from .llm_tools import unregister_llm_tools
            unregister_llm_tools(self.context)
        except Exception:
            pass

    # ---------- 推送（主动消息） ----------

    async def _push(self, text: str):
        """推送到配置的 notify_umo；未配置则只记日志。"""
        umo = (self.config.get("notify_umo") or "").strip()
        if not umo:
            logger.info(f"[CivitaiMaster] 无 notify_umo，跳过推送: {text[:80]}")
            return
        try:
            await self.context.send_message(
                umo, MessageChain(chain=[Plain(text=text)])
            )
        except Exception as e:
            logger.error(f"[CivitaiMaster] 推送失败: {e}")

    async def _run_autolike_with_notify(self, notify: bool = True) -> tuple[bool, str]:
        ok_onboarded, msg = await self.liker.check_onboarding()
        if not ok_onboarded:
            text = f"⚠️ 自动点赞未执行: {msg}（请在浏览器完成 civitai.red 的 onboarding）"
            if notify:
                await self._push(text)
            return False, msg
        stats = await self.liker.run_once()
        if not stats.get("ok"):
            text = f"⚠️ 自动点赞失败: {stats.get('msg', stats)}"
            if notify:
                await self._push(text)
            return False, stats.get("msg", "")
        text = (
            f"👍 今日自动点赞完成: +{stats['earned']} Blue Buzz "
            f"（新赞 {stats['created']}，已赞跳过 {stats['already']}，"
            f"失效 {stats['failed']}，今日累计 {self.liker.today_count()}/{self.liker.daily_limit}）"
        )
        if notify:
            await self._push(text)
        return True, text

    async def run_daily_chain(self) -> dict:
        """每 UTC 日一轮白拿：领每日助推(+25) → 关注 3 个新面孔并立刻取关(+30) → 自动点赞(+100)。

        幂等：boost 重复领不再发钱；关注按账本算当天剩余名额；点赞按本地已赞记录跳过。
        任何一环炸掉都不拦后面的环节 —— 白拿的钱能拿多少拿多少。
        """
        out: dict = {}
        lines = ["🎁 Civitai 每日白拿"]
        if self.daily.enabled:
            try:
                out["boost"] = await self.daily.claim_boost()
                b = out["boost"]
                lines.append(f"{'✅' if b.get('ok') else '⚠️'} 每日助推: {b.get('msg')}")
            except Exception as e:
                out["boost"] = {"ok": False, "msg": str(e)}
                lines.append(f"⚠️ 每日助推: {e}")
            try:
                out["follows"] = await self.daily.run_follows()
                f = out["follows"]
                who = "、".join(x["name"] for x in (f.get("targets") or []))
                lines.append(
                    f"{'✅' if f.get('ok') else '⚠️'} 关注领分: {f.get('note')}"
                    + (f" +{f['earned']} Buzz（已取关: {who}）" if f.get("done") else "")
                )
            except Exception as e:
                out["follows"] = {"ok": False, "note": str(e)}
                lines.append(f"⚠️ 关注领分: {e}")
        if self.liker.enabled:
            try:
                ok, msg = await self._run_autolike_with_notify(notify=False)
                out["autolike"] = {"ok": ok, "msg": msg}
                lines.append(("✅ " if ok else "⚠️ ") + msg)
            except Exception as e:
                out["autolike"] = {"ok": False, "msg": str(e)}
                lines.append(f"⚠️ 自动点赞: {e}")
        await self._push("\n".join(lines))
        logger.info(f"[CivitaiMaster] 每日白拿: {json.dumps(out, ensure_ascii=False)[:500]}")
        return out

    async def _push_notify_updates(self, updates: list[dict]):
        from .notify import NotifyWatcher as NW
        for u in updates:
            await self._push(NW.format_update(u))

    async def _push_daily_report(self):
        bal = await get_balance(self.config.get("api_key", ""))
        t = self.usage.today()
        w = self.usage.week()
        lines = ["📊 Civitai 大师日报"]
        if bal:
            lines.append(f"💰 Blue {bal['blue']} | Green {bal['green']} | Yellow {bal['yellow']}")
        lines.append(f"今日: 出图 {t['images']} 张 / 耗 {t['buzz']} Buzz")
        lines.append(f"近 7 日: 出图 {w['images']} 张 / 耗 {w['buzz']} Buzz")
        lines.append(f"今日点赞: {self.liker.today_count()}/{self.liker.daily_limit}")
        await self._push("\n".join(lines))

    # ---------- /civ 统一入口 ----------

    #: 超过这个字数就改用「合并转发」发送，避免一屏塞爆
    LONG_TEXT_THRESHOLD = 600

    def _forward_msg(self, text: str) -> MessageEventResult:
        """把文本包成 QQ 合并转发消息（Node）。"""
        return MessageEventResult(chain=[Node(uin=0, name="AstrBot", content=[Plain(str(text))])])

    def _send(self, event: AstrMessageEvent, text: str):
        """长文本走合并转发，短文本走普通消息（阈值 LONG_TEXT_THRESHOLD）。"""
        t = "" if text is None else str(text)
        if len(t) > self.LONG_TEXT_THRESHOLD:
            return self._forward_msg(t)
        return event.plain_result(t)

    def _help_text(self) -> str:
        """命令列表；画图关闭时在末尾附一句说明（按 U6 档位写清工具情况）。"""
        if self.draw_enabled:
            return HELP_TEXT
        tools_note = (
            "LLM 工具只保留 7 个只读工具（搜模型/查详情/查余额/列底模与 LoRA/查参数）"
            if self.readonly_tools_when_draw_off
            else "LLM 工具一个都不注册"
        )
        return HELP_TEXT + (
            "\n\n⚠️ 画图已在插件配置中关闭（是否启用画图 = 否）："
            f"/civ cf 不可用，{tools_note}；其余功能照常。"
        )

    @filter.command("civ")
    async def civ_command(self, event: AstrMessageEvent):
        """Civitai 大师统一命令：/civ <子命令> [参数]"""
        event.should_call_llm(False)

        # 解析子命令（模式参考 astrbot_plugin_sd_webui）
        msg_parts = event.message_str.strip().split(maxsplit=1)
        if len(msg_parts) > 1:
            sub_parts = msg_parts[1].strip().split(maxsplit=1)
            sub = sub_parts[0].strip().lower()
            arg = sub_parts[1].strip() if len(sub_parts) > 1 else ""
        else:
            sub = ""
            arg = ""

        logger.info(f"[CivitaiMaster] 收到 /civ 子指令: {sub or '(空)'} arg={arg[:40]}")

        if not sub or sub in ("help", "h"):
            yield self._send(event, self._help_text())
            return

        if sub == "cf":
            async for r in self._cmd_cf(event, arg):
                yield r
        elif sub == "fav":
            async for r in self._cmd_fav(event, arg):
                yield r
        elif sub == "cloudfav":
            async for r in self._cmd_cloudfav(event, arg):
                yield r
        elif sub == "buzz":
            async for r in self._cmd_buzz(event):
                yield r
        elif sub == "autolike":
            async for r in self._cmd_autolike(event, arg):
                yield r
        elif sub == "daily":
            async for r in self._cmd_daily(event, arg):
                yield r
        elif sub == "notify":
            async for r in self._cmd_notify(event, arg):
                yield r
        else:
            yield self._send(event, f"❌ 未知子指令: {sub}\n\n{self._help_text()}")

    # ---------- 子指令：cf 云端生图 ----------

    async def _cmd_cf(self, event: AstrMessageEvent, raw: str):
        """云端生图：/civ cf <收藏夹底模名> <提示词> [--lora 名:权重] [--neg ...] 等"""
        if not self.draw_enabled:
            yield self._send(event, 
                "🚫 画图功能已关闭（插件配置「是否启用画图」= 否），/civ cf 不可用。\n"
                "需要画图请先在 AstrBot 插件配置里打开该开关并重载插件。"
            )
            return
        err = self._check_key()
        if err:
            yield self._send(event, err)
            return
        if not raw:
            yield self._send(event, self._help_text())
            return

        # ── 单遍解析：flag 进 opts，其余进 prompt ──
        opts: dict[str, list[str]] = {}
        rest: list[str] = []
        tokens = raw.split()
        i = 0
        while i < len(tokens):
            t = tokens[i]
            if t in FLAGS_WITH_VALUE and i + 1 < len(tokens):
                opts.setdefault(t, []).append(tokens[i + 1])
                i += 2
            else:
                rest.append(t)
                i += 1
        prompt = " ".join(rest).strip()

        # ── 模型选择：prompt 首个词命中收藏夹底模（名称或 civitai id）则用作模型 ──
        model_entry = None
        words = prompt.split()
        if words:
            hit = self.favorites.find_entry(words[0])
            if hit and hit.get("type") == "checkpoint" and is_cloud_supported(hit):
                model_entry = hit
                prompt = " ".join(words[1:]).strip()
        if not model_entry:
            avail = ", ".join(
                f"{e['name']}(id {e.get('model_id')})"
                for e in self.favorites.list_by_type("checkpoint")
                if is_cloud_supported(e)
            )[:400]
            yield self._send(event, 
                "❌ 请指定收藏夹中的底模（第一个词，可用名称或 civitai id）。\n"
                f"例: /civ cf waiANIMA 1girl\n云端可用底模: {avail or '（收藏夹为空，先 /civ fav scan）'}\n"
                "注: Illustrious / Pony 底模会自动按 sdxl 提交（2026-10-17 实测可跑通）。"
            )
            return
        if not prompt:
            yield self._send(event, "❌ 缺少提示词")
            return

        # ── 数值参数 ──
        def _int(key: str, default: int) -> int:
            try:
                return int(opts.get(key, [default])[-1])
            except (ValueError, IndexError):
                return default

        def _float(key: str, default: float) -> float:
            try:
                return float(opts.get(key, [default])[-1])
            except (ValueError, IndexError):
                return default

        width = _int("--w", int(self.config.get("default_width", 1248)))
        height = _int("--h", int(self.config.get("default_height", 1824)))
        steps = _int("--steps", int(self.config.get("default_steps", 28)))
        cfg = _float("--cfg", float(self.config.get("default_cfg", 5.5)))
        seed = _int("--seed", 0) or None
        quantity = min(_int("--n", 1), 8)
        neg = opts.get("--neg", [""])[-1]
        ecosystem = opts.get("--eco", [model_entry.get("ecosystem", "sdxl")])[-1]

        # ── LoRA 解析（查收藏夹转 URN，名称或 civitai id 均可） ──
        lora_urns: dict[str, float] = {}
        lora_report: list[str] = []
        for spec in opts.get("--lora", []):
            nm, _, s = spec.partition(":")
            try:
                strength = float(s) if s else 0.8
            except ValueError:
                strength = 0.8
            entry = self.favorites.find_entry(nm)
            if entry and is_cloud_supported(entry) and entry.get("type") == "lora":
                lora_urns[entry["air_urn"]] = strength
                lora_report.append(f"{entry['name']}×{strength}")
            else:
                lora_report.append(f"{nm}✗(未入藏/云端不可用)")

        # ── 预算闸门 ──
        est = self._estimate(ecosystem, width, height, steps, len(lora_urns))
        budget = float(self.config.get("buzz_budget_per_job", 0) or 0)
        if budget > 0 and est > budget:
            yield self._send(event, 
                f"❌ 预估 ~{est:.0f} Buzz 超过单次预算 {budget:.0f} Buzz，已拦截"
            )
            return

        yield self._send(event, 
            f"☁️ 已提交，正在生成（约 10-40 秒）…\n模型: {model_entry['name']} | 生态: {ecosystem}\n"
            f"尺寸: {width}×{height} | 步数: {steps} | CFG: {cfg} | 数量: {quantity}\n"
            f"LoRA: {', '.join(lora_report) if lora_report else '无'}\n预估: ~{est:.0f} Buzz"
        )

        try:
            # notes 在 generate 之前建好并传进去：降级/尺寸提示由 cloud 侧 append，
            # 返回值仍是三元组，两处解包不用改。
            ok_notes: list[str] = []
            images, cost, account = await self.client.generate(
                ecosystem=ecosystem,
                model_urn=model_entry["air_urn"],
                prompt=prompt,
                negative_prompt=neg,
                width=width,
                height=height,
                steps=steps,
                cfg_scale=cfg,
                seed=seed,
                quantity=quantity,
                loras=lora_urns or None,
                hires_chain=str(self.config.get("hires_chain", "auto") or "auto").lower() != "off",
                hires_scale=float(self.config.get("hires_scale", 1.5) or 1.5),
                hires_denoise=float(self.config.get("hires_denoise", 0.4) or 0.4),
                hires_steps=int(self.config.get("hires_steps", 12) or 12),

                notes=ok_notes,
                poll_interval=float(self.config.get("poll_interval_seconds", 2.0) or 2.0),
                poll_max_wait=int(self.config.get("poll_max_wait_seconds", 120) or 120),
            )
        except CloudGenError as e:
            yield self._send(event, f"❌ 生成失败: {e}")
            return
        except Exception as e:
            yield self._send(event, f"❌ 异常: {e}")
            return

        # ── 下载并发送（优先 GetBlob 原图端点） ──
        batch = uuid.uuid4().hex[:8]
        api_key = self.config.get("api_key", "")
        for idx, img in enumerate(images):
            dest = self.temp_dir / f"cf_{batch}_{idx}.jpg"
            try:
                await OrchestrationClient.download_async(img, dest, api_key)
            except Exception as e:
                yield self._send(event, f"❌ 图片下载失败: {e}")
                continue
            yield event.image_result(str(dest))

        try:
            self.favorites.bump_use_count(model_entry, delta=quantity)
        except Exception as e:
            logger.warning(f"[CivitaiMaster] use_count 回写失败: {e}")
        self.usage.record(images=len(images), buzz=cost)
        tail = ""
        if ok_notes:
            tail = "\n备注: " + "；".join(ok_notes)
        yield self._send(event, 
            f"✅ 完成 | 消耗 {cost} {account or 'buzz'} | 模型: {model_entry['name']}"
            + (f" | LoRA: {', '.join(lora_report)}" if lora_report else "")
            + tail
        )

    @staticmethod
    def _estimate(ecosystem: str, w: int, h: int, steps: int, n_lora: int) -> float:
        """粗估 Buzz（实测基准: anima/sdxl 1024²/25步 = 11，LoRA +2/个）。

        Illustrious / Pony 已经在 favorites.base_to_eco 归一到 sdxl，
        所以这里只可能拿到 sdxl/anima/sd1/flux1/flux2。
        """
        mp = max(w * h / (1024 * 1024), 0.01)
        if ecosystem in ("anima", "sdxl"):
            base = 11.0 * mp * (steps / 25)
            if ecosystem == "sd1":
                base *= 0.4
            return base + 2.0 * n_lora
        if ecosystem == "sd1":
            return 4.5 * mp * (steps / 25) + 2.0 * n_lora
        if ecosystem == "flux2":
            return 12.0 * mp + 2.0 * n_lora
        if ecosystem == "flux1":
            return 40.0 * mp * (1.5 if n_lora else 1.0)
        return 12.0

    # ---------- 子指令：fav 收藏夹 ----------

    async def _cmd_fav(self, event: AstrMessageEvent, raw: str):
        """收藏夹管理：list / add / remove / note / scan / info"""
        parts = raw.split(maxsplit=1)
        sub = parts[0].lower() if parts else "list"
        arg = parts[1].strip() if len(parts) > 1 else ""

        if sub in ("list", "ls", ""):
            mtype = arg if arg in ("checkpoint", "lora") else None
            entries = self.favorites.list_by_type(mtype) if mtype else self.favorites.list_all()
            if not entries:
                yield self._send(event, 
                    "收藏夹是空的。\n/civ fav scan — 扫描本地模型自动填充\n/civ fav add <civitai_id> — 按 id 入藏"
                )
                return
            lines = [f"📁 收藏夹（{len(entries)} 个）"]
            for e in entries:
                mark = "☁️" if is_cloud_supported(e) else "📴"
                disp = e.get("local_name") or e.get("name") or "?"
                mid = e.get("model_id")
                idstr = f" (id {mid})" if mid else ""
                tw = ""
                if e.get("trigger_words"):
                    tw = f" | 触发词: {e['trigger_words'][0][:40]}"
                note = f" | 📝{e['note']}" if e.get("note") else ""
                lines.append(
                    f"{mark} [{e['type'][:4]}] {disp}{idstr}"
                    f" | {e.get('ecosystem', '?')}"
                    f" | 用过{e.get('use_count', 0)}次{tw}{note}"
                )
            yield self._send(event, "\n".join(lines))
            return

        if sub == "scan":
            yield self._send(event, "🔍 开始扫描本地模型目录（大文件算 hash 需要点时间）…")
            try:
                stats = await self.favorites.scan_local(
                    self.models_root,
                    hash_lookup=cc.fetch_version_by_hash,
                    detail_fetcher=cc.fetch_model_detail,
                )
                index_note = self.rebuild_cloud_index() if (stats["added"] or stats["updated"]) else ""
                yield self._send(event, 
                    f"✅ 扫描完成: 共 {stats['scanned']} 个文件 | "
                    f"新增 {stats['added']} | 更新 {stats['updated']} | "
                    f"跳过 {stats['skipped']} | 失败 {stats['failed']}"
                    + (f"\n{index_note}" if index_note else "")
                )
            except Exception as e:
                yield self._send(event, f"❌ 扫描失败: {e}")
            return

        if sub == "add":
            if not arg.isdigit():
                yield self._send(event, "用法: /civ fav add <civitai_model_id>")
                return
            try:
                detail = await cc.fetch_model_detail(int(arg), raise_on_error=True)
                action_done, entry = self.favorites.add_from_civitai(detail)
                yield self._send(event, 
                    f"✅ 已{'入藏' if action_done == 'added' else '更新'}: {entry['name']}\n"
                    f"生态: {entry['ecosystem']} | 触发词: "
                    f"{', '.join(entry['trigger_words'][:3]) or '无'}\n"
                    f"{self.rebuild_cloud_index()}"
                )
            except Exception as e:
                yield self._send(event, f"❌ 入藏失败: {e}")
            return

        if sub in ("remove", "rm", "del"):
            if not arg:
                yield self._send(event, "用法: /civ fav remove <名称>")
                return
            entry = self.favorites.find_entry(arg)
            if not entry:
                yield self._send(event, f"❌ 没找到: {arg}")
                return
            try:
                section, key = self.favorites.locate_entry(entry)
                self.favorites.delete_entry_strict(section, key)
                yield self._send(event, 
                    f"✅ 已移除: {entry.get('local_name') or entry.get('name')}\n"
                    f"{self.rebuild_cloud_index()}"
                )
            except Exception as e:
                yield self._send(event, f"❌ 移除失败: {e}")
            return

        if sub == "note":
            p = arg.split(maxsplit=1)
            if len(p) < 2:
                yield self._send(event, "用法: /civ fav note <名称> <备注>")
                return
            entry = self.favorites.find_entry(p[0])
            if not entry:
                yield self._send(event, f"❌ 没找到: {p[0]}")
                return
            try:
                section, key = self.favorites.locate_entry(entry)
                self.favorites.patch_entry(section, key, {"note": p[1]})
                yield self._send(event, f"✅ 已更新备注: {p[0]}")
            except Exception as e:
                yield self._send(event, f"❌ 改备注失败: {e}")
            return

        if sub == "info":
            e = self.favorites.find_entry(arg)
            if not e:
                yield self._send(event, f"❌ 没找到: {arg}")
                return
            lines = [
                f"📋 {e.get('local_name') or e['name']}",
                f"civitai: {e.get('civitai_name') or e['name']} | "
                f"id {e.get('model_id', '-')} | version {e.get('version_id', '-')}",
                f"类型: {e['type']} | 生态: {e.get('ecosystem', '?')} | "
                f"云端: {'可用' if is_cloud_supported(e) else ('生态暂不支持' if e.get('cloud_ready') else '不可用（无 civitai 记录）')}",
                f"URN: {e.get('air_urn', '-')}",
                f"触发词: {', '.join(e.get('trigger_words', [])[:10]) or '无'}",
                f"本地: {e.get('local_path') or '（无本地文件）'}",
            ]
            if e.get("note"):
                lines.append(f"备注: {e['note']}")
            yield self._send(event, "\n".join(lines))
            return

        yield self._send(event, f"❌ 未知 fav 子指令: {sub}\n\n{self._help_text()}")

    # ---------- 子指令：cloudfav 轻量索引 ----------

    async def _cmd_cloudfav(self, event: AstrMessageEvent, raw: str):
        """收藏夹轻量索引：rebuild（原始 favorites.json 永远是唯一真源）。"""
        sub = raw.split()[0].lower() if raw.split() else "status"
        idx = self.cloud_index_path()
        if sub in ("rebuild", "build"):
            yield self._send(event, "🧱 正在重建收藏夹索引…")
            try:
                from .cloud_favorites import mapping_path, rebuild
                stats = rebuild(
                    favorites_file=self.favorites.path,
                    index_file=idx,
                    mapping_file=mapping_path(idx),
                )
                yield self._send(event, 
                    f"✅ 索引已重建：底模 {stats['base_models']} 个 / LoRA {stats['loras']} 个\n"
                    f"源指纹: {stats['source_sha256'][:16]}…\n"
                    f"索引: {idx.name} | 映射: {Path(stats['mapping']).name}"
                )
            except Exception as e:
                yield self._send(event, f"❌ 重建失败: {e}")
            return

        if sub in ("status", "list"):
            index = self.cloud_index()
            yield self._send(event, 
                f"📦 收藏夹索引\n"
                f"文件: {idx}\n"
                f"底模 {len(index.get('base_models') or {})} 个 | "
                f"LoRA {len(index.get('loras') or {})} 个\n"
                f"源指纹: {str(index.get('source_sha256') or '')[:16]}… | "
                f"生成时间: {index.get('updated_at') or '?'}\n"
                f"用法: /civ cloudfav rebuild — 强制重建"
            )
            return

        yield self._send(event, "用法: /civ cloudfav rebuild|status")

    # ---------- 子指令：buzz 余额 ----------

    async def _cmd_buzz(self, event: AstrMessageEvent):
        """Buzz 余额 + 消耗统计"""
        err = self._check_key()
        if err:
            yield self._send(event, err)
            return
        yield self._send(event, "💰 查询中…")
        bal = await get_balance(self.config.get("api_key", ""))
        t = self.usage.today()
        w = self.usage.week()
        lines = []
        if bal:
            lines.append(
                f"💰 Blue {bal['blue']} | Green {bal['green']} | Yellow {bal['yellow']}"
            )
        else:
            lines.append("⚠️ 余额查询失败（tRPC 无响应），以下仅本地统计")
        lines.append(f"📊 今日: 出图 {t['images']} 张 / 耗 {t['buzz']} Buzz")
        lines.append(f"📊 近 7 日: 出图 {w['images']} 张 / 耗 {w['buzz']} Buzz")
        if self.liker.enabled:
            lines.append(
                f"👍 自动点赞: {self.liker.today_count()}/{self.liker.daily_limit}（已开启）"
            )
        yield self._send(event, "\n".join(lines))

    # ---------- 子指令：autolike 自动点赞 ----------

    async def _cmd_autolike(self, event: AstrMessageEvent, raw: str):
        """自动点赞领 Buzz：on / off / now / status"""
        sub = raw.split()[0].lower() if raw else "status"

        if sub == "status":
            lines = [
                f"开关: {'✅ 开启' if self.liker.enabled else '❌ 关闭'}",
                f"今日进度: {self.liker.today_count()}/{self.liker.daily_limit} 赞"
                f"（≈ {self.liker.today_count() * 2} Buzz）",
                f"点赞间隔: {self.liker.delay}s + 随机抖动",
                f"推送目标: {self.config.get('notify_umo') or '（未配置，结果只进日志）'}",
            ]
            yield self._send(event, "\n".join(lines))
            return

        if sub == "on":
            self.liker.enabled = True
            yield self._send(event, 
                "✅ 自动点赞已开启（每日 UTC 0 点后自动执行一轮，满 "
                f"{self.liker.daily_limit} 赞停）。现在 /civ autolike now 可立即跑一轮。"
            )
            return

        if sub == "off":
            self.liker.enabled = False
            yield self._send(event, "✅ 自动点赞已关闭")
            return

        if sub == "now":
            err = self._check_key()
            if err:
                yield self._send(event, err)
                return
            yield self._send(event, "👍 开始点赞（限速进行中，约需 1-2 分钟）…")
            ok_onboarded, msg = await self.liker.check_onboarding()
            if not ok_onboarded:
                yield self._send(event, 
                    f"❌ {msg}\n请先在浏览器完成 civitai.red 的 onboarding（含 Buzz 步 recaptcha）"
                )
                return
            stats = await self.liker.run_once()
            if not stats.get("ok"):
                yield self._send(event, f"❌ 执行失败: {stats.get('msg', stats)}")
                return
            yield self._send(event, 
                f"✅ 本轮完成: 新赞 {stats['created']}（+{stats['earned']} Buzz）| "
                f"已赞跳过 {stats['already']} | 失效 {stats['failed']}\n"
                f"今日累计 {self.liker.today_count()}/{self.liker.daily_limit}"
            )
            return

        yield self._send(event, "用法: /civ autolike on|off|now|status")

    # ---------- 子指令：daily 每日白拿（助推 / 关注领分） ----------

    async def _cmd_daily(self, event: AstrMessageEvent, raw: str):
        """每日白拿：status / now / boost / follows [n] / clean / on / off"""
        parts = raw.split()
        sub = parts[0].lower() if parts else "status"

        if sub in ("on", "off"):
            self.daily.enabled = sub == "on"
            yield self._send(event, 
                f"✅ 每日白拿已{'开启' if self.daily.enabled else '关闭'}"
                "（开启后每个 UTC 日自动跑一轮：助推 +25 → 关注 3 人 +30 → 点赞 +100）"
            )
            return

        err = self._check_key() if sub in ("now", "run", "all", "boost", "follows", "clean", "unfollow") else None
        if err:
            yield self._send(event, err)
            return

        if sub == "status":
            st = self.daily.status()
            used = await pool_run(self.daily.used_follows_today)
            bal = await get_balance(self.config.get("api_key", ""))
            lines = ["🎁 每日白拿状态"]
            if bal:
                lines.append(
                    f"💰 Blue {bal['blue']} | Green {bal['green']} | Yellow {bal['yellow']}"
                )
            lines.append(f"开关: {'✅ 开启' if self.daily.enabled else '❌ 关闭'}")
            lines.append(f"关注领分: 账本今日 {used}/{FOLLOW_CAP}（换算 +{max(FOLLOW_CAP - used, 0) * FOLLOW_REWARD} 还有）")
            lines.append(f"已用过的面孔: {st['seen']} 个（同一个 id 永不再撞）")
            lines.append(f"👍 自动点赞: {self.liker.today_count()}/{self.liker.daily_limit}"
                         f"（{'开启' if self.liker.enabled else '关闭'}）")
            lines.append("额度按 UTC 日（北京 08:00 换日）：助推 +25 / 关注 3 人 +30 / 点赞 50 次 +100")
            yield self._send(event, "\n".join(lines))
            return

        if sub in ("now", "run", "all"):
            yield self._send(event, "🎁 开始每日白拿（助推 → 关注→取关 → 点赞，约 1-3 分钟）…")
            res = await self.run_daily_chain()
            b = res.get("boost") or {}
            f = res.get("follows") or {}
            a = res.get("autolike") or {}
            earned = 25 if b.get("ok") else 0
            earned += int(f.get("earned") or 0)
            m = re.search(r"\+(\d+) Blue Buzz", str(a.get("msg") or ""))
            if m:
                earned += int(m.group(1))
            lines = [
                f"{'✅' if b.get('ok') else '⚠️'} 每日助推: {b.get('msg')}",
                f"{'✅' if f.get('ok') else '⚠️'} 关注领分: {f.get('note')}",
            ]
            if f.get("targets"):
                lines.append("   已取关: " + "、".join(x["name"] for x in f["targets"]))
            lines.append(("✅ " if a.get("ok") else "⚠️ ") + str(a.get("msg") or ""))
            lines.append(f"💰 本轮合计 +{earned} Blue Buzz")
            yield self._send(event, "\n".join(lines))
            return

        if sub == "boost":
            yield self._send(event, "🎁 领取每日助推…")
            r = await self.daily.claim_boost()
            yield self._send(event, f"{'✅' if r.get('ok') else '⚠️'} {r.get('msg')}")
            return

        if sub == "follows":
            n = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
            yield self._send(event, "🎁 关注→立刻取关 领分中（限速进行中）…")
            r = await self.daily.run_follows(n)
            if not r.get("ok"):
                yield self._send(event, f"❌ {r.get('note') or r}")
                return
            lines = [f"✅ {r.get('note')}"]
            for t in r.get("targets") or []:
                lines.append(f"   +{FOLLOW_REWARD} {t['name']}（id {t['id']}，已取关）")
            lines.append(f"💰 本轮 +{r['earned']} Blue Buzz")
            yield self._send(event, "\n".join(lines))
            return

        if sub in ("clean", "unfollow"):
            yield self._send(event, "🧹 清理刷分留下的关注（只动刷分账里的，不碰真关注）…")
            r = await self.daily.unfollow_all_farm()
            if not r.get("ok"):
                yield self._send(event, f"❌ {r.get('error') or r}")
                return
            removed = ", ".join(map(str, r.get("removed") or [])) or "无"
            kept = ", ".join(map(str, r.get("kept") or [])) or "无"
            yield self._send(event, f"✅ 已取关: {removed}\n🔒 保留（真关注）: {kept}")
            return

        yield self._send(event, "用法: /civ daily status|now|boost|follows [n]|clean|on|off")

    # ---------- 子指令：notify 新版本通知 ----------

    async def _cmd_notify(self, event: AstrMessageEvent, raw: str):
        """模型新版本通知：add / remove / list / check"""
        parts = raw.split(maxsplit=1)
        sub = parts[0].lower() if parts else "list"
        arg = parts[1].strip() if len(parts) > 1 else ""

        if sub in ("list", "ls", ""):
            items = self.notifier.list_all()
            if not items:
                yield self._send(event, 
                    "监控列表为空。\n/civ notify add <收藏夹中的名称 或 civitai_id> — 添加监控"
                )
                return
            lines = [f"🔔 监控中的模型（{len(items)} 个）"]
            for e in items:
                lines.append(
                    f"  [{e['model_id']}] {e['name']} | 当前版本 {e.get('version_id') or '?'}"
                )
            yield self._send(event, "\n".join(lines))
            return

        if sub == "add":
            if not arg:
                yield self._send(event, "用法: /civ notify add <名称|civitai_id>")
                return
            model_id = None
            name = arg
            version_id = None
            if arg.isdigit():
                model_id = int(arg)
                detail = await cc.fetch_model_detail(model_id)
                if not detail:
                    yield self._send(event, f"❌ civitai 上找不到模型 {model_id}")
                    return
                name = detail.get("name") or arg
                versions = detail.get("modelVersions") or []
                version_id = versions[0].get("id") if versions else None
            else:
                entry = self.favorites.find_entry(arg)
                if entry and entry.get("model_id"):
                    model_id = entry["model_id"]
                    version_id = entry.get("version_id")
                    name = entry["name"]
                else:
                    yield self._send(event, 
                        f"❌ 收藏夹里找不到 {arg!r}，或该模型无 civitai 记录。\n"
                        f"也可以用 id: /civ notify add <civitai_id>"
                    )
                    return
            self.notifier.add(model_id, name, version_id)
            yield self._send(event, 
                f"✅ 已加入监控: {name}\n有新版本时推送到: "
                f"{self.config.get('notify_umo') or '（未配置 notify_umo，仅日志）'}"
            )
            return

        if sub in ("remove", "rm"):
            if not arg:
                yield self._send(event, "用法: /civ notify remove <名称|id>")
                return
            if self.notifier.remove(arg):
                yield self._send(event, f"✅ 已取消监控: {arg}")
            else:
                yield self._send(event, f"❌ 监控列表中找不到: {arg}")
            return

        if sub == "check":
            items = self.notifier.list_all()
            if not items:
                yield self._send(event, "监控列表为空")
                return
            yield self._send(event, f"🔍 检查 {len(items)} 个监控模型…")
            updates = await self.notifier.check_once()
            if not updates:
                yield self._send(event, "✅ 都没有新版本")
                return
            for u in updates:
                yield self._send(event, 
                    f"🔔 {u['name']} 发新版: {u['new_version_name'] or u['new_version']}"
                    f"（{u['base']}）\n🔗 {u['url']}"
                )
            return

        yield self._send(event, f"❌ 未知 notify 子指令: {sub}\n\n{self._help_text()}")
