"""LLM function calling 工具：让 AI 主动搜模型、查收藏夹/索引、查推荐参数、查余额、调云端生图。

注册矩阵（方案 §6.1 三档，按**工具名**而不是类名判定）：
- A 档 `enable_draw=false` 且 `enable_readonly_tools_when_draw_off=false` → 0 个 `civ_*`
- B 档 `enable_draw=false` 且 U6=`true`（默认）→ 只读 7 个规范名（+ 3 个只读兼容名）
- C 档 `enable_draw=true` → 9 个规范名（+ 5 个兼容名）

画图类与 `civ_manage_favorites`（add/remove 会写收藏）在 A/B 档都不注册。

生命周期接口：
- `register_llm_tools(plugin_instance, *, draw_enabled=None, readonly_when_off=None)`
- `unregister_llm_tools(context)`
- `clear_plugin_instance()`
"""
from __future__ import annotations

import re
import time
import uuid

from pydantic import Field
from pydantic.dataclasses import dataclass

from astrbot.api import logger
from astrbot.api.event import MessageChain
from astrbot.api.message_components import Image, Plain
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.agent.tool import FunctionTool, ToolExecResult
from astrbot.core.astr_agent_context import AstrAgentContext

from .cloud import format_task_summary, normalize_params_override, normalize_sampler

# 单次工具调用的等待预算（秒）。框架侧 `tool_loop_agent_runner` 对工具有 150 秒硬超时，
# 一旦超过就抛 TimeoutError、用户侧只看到「卡住」。这里留 20 秒余量。
# 2026-11-24 实测：云端排队能吃掉 66 秒（15:38:23 提交 → 15:39:29 才开始跑，总 156 秒），
# 所以超时不再是异常而是常态 —— 超时要靠「挂起补取」而不是加预算来兜。
TOOL_WAIT_BUDGET = 130

# 画质地板（2026-11-24 实拍）：总像素低于 ~1.8 MP 云端出图会明显发糊
# （832×1216 = 1.01 MP 时，脸颊和下巴整片糊掉）；cfg < 5.5 也会让结构发散。
MIN_PIXELS = 2_200_000
MIN_CFG = 5.5

# 默认负面提示词：对齐本地 SD 那套（尤其压缩伪影类，缺了它们画面容易显「糊」）。
# 后半段「色彩溢出类」是 2026-11-23 实拍的教训：画风 LoRA（如 Rurudo）+ prompt 里的
# `xxx style` / `glossy` 会双重强化，把高光渲染成虹彩，集中在眼、嘴、衣边出现荧光色块
# （实测：同 prompt 去掉风格词 + 这段负面后，脸恢复正常、只剩嘴角一点淡斑）。
DEFAULT_NEGATIVE = (
    "lowres, jpeg artifacts, compression artifacts, blurry, bad anatomy, bad hands, "
    "worst quality, low quality, username, signature, watermark, text, extra fingers, "
    "deformed hands, missing limbs, dull colors, "
    "rainbow, iridescent, chromatic aberration, color bleeding, neon colors, glowing mouth"
)
from .favorites import build_air_urn, is_cloud_supported, normalize_ecosystem

_plugin_instance = None

# B 档（关画图时）允许注册的只读规范名；画图类与 civ_manage_favorites 都不在内
READONLY_TOOL_NAMES = (
    "civ_search_models",
    "civ_get_model_detail",
    "civ_get_buzz_balance",
    "civ_list_base_models",
    "civ_get_base_model_params",
    "civ_list_loras",
    "civ_get_lora_params",
)

EMPTY_INDEX_HINT = (
    "收藏夹索引为空：先 `/civ fav add <id>`（会自动重建索引）"
    "或 `/civ cloudfav rebuild`"
)


def clear_plugin_instance():
    global _plugin_instance
    _plugin_instance = None


def _build_tools(
    plugin_instance,
    *,
    draw_enabled: bool,
    readonly_when_off: bool,
) -> list[FunctionTool[AstrAgentContext]]:
    """Build the tool list for one registration tier.

    Args:
        plugin_instance: Plugin instance (reads `register_legacy_tool_aliases`).
        draw_enabled: `enable_draw` value.
        readonly_when_off: `enable_readonly_tools_when_draw_off` value.

    Returns:
        Tools to register; empty list for tier A.
    """
    if draw_enabled:
        classes = list(ALL_TOOL_CLASSES)
        alias_pairs = list(LEGACY_TOOL_ALIASES)
    elif readonly_when_off:
        classes = [cls for cls in ALL_TOOL_CLASSES if cls.name in READONLY_TOOL_NAMES]
        alias_pairs = [
            (cls, old) for cls, old in LEGACY_TOOL_ALIASES if cls.name in READONLY_TOOL_NAMES
        ]
    else:
        return []

    tools: list[FunctionTool[AstrAgentContext]] = [cls() for cls in classes]
    if bool(plugin_instance.config.get("register_legacy_tool_aliases", True)):
        for new_cls, old_name in alias_pairs:
            alias_tool = new_cls()
            alias_tool.name = old_name
            alias_tool.description = f"[兼容别名，等同 {new_cls.name}] " + alias_tool.description
            tools.append(alias_tool)
    return tools


def _prune_plugin_tools(context, keep: set[str]) -> int:
    """Remove this plugin's tools whose names are not in `keep`.

    Args:
        context: AstrBot plugin context.
        keep: Tool names that must stay registered.

    Returns:
        Number of removed tools.
    """
    try:
        func_list = context.provider_manager.llm_tools.func_list
    except Exception:
        return 0
    ours = {cls.name for cls in ALL_TOOL_CLASSES} | {old for _, old in LEGACY_TOOL_ALIASES}
    removed = 0
    for func_tool in list(func_list):
        module_path = getattr(func_tool, "handler_module_path", "") or ""
        if (
            func_tool.name in ours
            and func_tool.name not in keep
            and "astrbot_plugin_civitai_master" in module_path
        ):
            func_list.remove(func_tool)
            removed += 1
    return removed


def register_llm_tools(
    plugin_instance,
    *,
    draw_enabled: bool | None = None,
    readonly_when_off: bool | None = None,
) -> int:
    """在插件 `__init__` 末尾调用，按三档矩阵完成 LLM 工具注册。

    Args:
        plugin_instance: Plugin instance.
        draw_enabled: Overrides `enable_draw` when given.
        readonly_when_off: Overrides `enable_readonly_tools_when_draw_off` when given.

    Returns:
        Number of newly registered tools.
    """
    global _plugin_instance
    _plugin_instance = plugin_instance
    if draw_enabled is None:
        draw_enabled = bool(plugin_instance.config.get("enable_draw", True))
    if readonly_when_off is None:
        readonly_when_off = bool(
            plugin_instance.config.get("enable_readonly_tools_when_draw_off", True)
        )
    tools = _build_tools(
        plugin_instance,
        draw_enabled=bool(draw_enabled),
        readonly_when_off=bool(readonly_when_off),
    )
    desired = {tool.name for tool in tools}
    pruned = _prune_plugin_tools(plugin_instance.context, desired)
    try:
        registered = {
            t.name for t in plugin_instance.context.provider_manager.llm_tools.func_list
        }
    except Exception:
        registered = set()
    new_tools = [t for t in tools if t.name not in registered]
    if new_tools:
        plugin_instance.context.add_llm_tools(*new_tools)
    logger.info(
        f"[CivitaiMaster] LLM 工具注册完成: {len(new_tools)} 个新注册"
        f" / 目标 {len(tools)} 个 / 清掉过期 {pruned} 个"
        f"（enable_draw={bool(draw_enabled)}, U6={bool(readonly_when_off)}）"
    )
    return len(new_tools)


def unregister_llm_tools(context) -> int:
    """移除本插件注册过的 LLM 工具，返回移除数量。"""
    global _plugin_instance
    _plugin_instance = None
    try:
        func_list = context.provider_manager.llm_tools.func_list
    except Exception:
        return 0
    names = {cls.name for cls in ALL_TOOL_CLASSES} | {old for _, old in LEGACY_TOOL_ALIASES}
    removed = 0
    for func_tool in list(func_list):
        module_path = getattr(func_tool, "handler_module_path", "") or ""
        if func_tool.name in names and "astrbot_plugin_civitai_master" in module_path:
            func_list.remove(func_tool)
            removed += 1
    return removed


# 兼容旧名
remove_llm_tools = unregister_llm_tools


def _pick_default_checkpoint(plugin) -> tuple[dict | None, str]:
    """未指定底模时的兜底选择（§4.2.5：`required` 放宽为 `["prompt"]` 之后）。

    优先级：`default_ecosystem` 命中的云端可用底模 → 收藏夹里第一个云端可用底模。
    只读收藏夹快照，不改任何条目。

    Args:
        plugin: 插件实例（读 `config` 与 `favorites`）。

    Returns:
        `(entry, 写进摘要的说明串)`；收藏夹里没有云端可用底模时 `(None, "")`。
    """
    usable = [e for e in plugin.favorites.list_by_type("checkpoint") if is_cloud_supported(e)]
    if not usable:
        return None, ""
    want = normalize_ecosystem(plugin.config.get("default_ecosystem"), default="")
    picked = next((e for e in usable if e.get("ecosystem") == want), None) if want else None
    if picked is not None:
        return picked, f"底模未指定：按 default_ecosystem={want} 选用 {picked.get('name')}"
    first = usable[0]
    return first, (
        f"底模未指定：收藏夹无 {want or '?'} 生态的云端底模，"
        f"按兜底选用 {first.get('name')}"
    )


def _resolve_lora_item(plugin, raw, ckpt_eco: str) -> tuple[str, str | None, float, str]:
    """解析 `loras` 数组里的一项 → 显示名 / AIR URN / 权重 / 跳过原因。

    任何一项解析不出来都**不抛异常**：返回 `urn=None` 与一句原因，由调用方回列进摘要
    （一条坏 LoRA 不该让整单失败）。生态必须与底模一致（官方规则），不一致直接跳过。

    Args:
        plugin: 插件实例（读 `favorites`）。
        raw: `loras` 里的一项（期望 `{name, version_id?, weight?}`）。
        ckpt_eco: 已选定底模的 ecosystem。

    Returns:
        `(name, urn, weight, why)`；`urn is None` 时 `why` 是写进摘要的原因文本。
    """
    if not isinstance(raw, dict):
        return "", None, 0.0, f"{raw!r}(格式不对，已跳过)"
    name = str(raw.get("name") or "").strip()
    if not name:
        return "", None, 0.0, "(缺 name，已跳过)"
    weight = raw.get("weight")
    try:
        weight = 0.8 if weight is None else float(weight)
    except (TypeError, ValueError):
        return name, None, 0.0, f"{name}(权重 {raw.get('weight')!r} 不是数字，已跳过)"
    entry = plugin.favorites.find_entry(name)
    if not entry or entry.get("type") != "lora":
        return name, None, 0.0, f"{name}(未入藏，已跳过)"
    if not is_cloud_supported(entry):
        return name, None, 0.0, (
            f"{entry.get('local_name') or entry['name']}"
            f"(生态 {entry.get('ecosystem')} 云端不可用，已跳过)"
        )
    urn = str(entry.get("air_urn") or "")
    vid = raw.get("version_id")
    if vid is not None:
        try:
            urn = build_air_urn(entry.get("ecosystem"), "lora", entry.get("model_id"), int(vid))
        except (TypeError, ValueError):
            return name, None, 0.0, f"{name}(version_id {vid!r} 不是数字，已跳过)"
    if not urn:
        return name, None, 0.0, f"{name}(缺 AIR URN，已跳过)"
    lora_eco = urn.split(":")[2] if urn.count(":") >= 3 else "?"
    if lora_eco != ckpt_eco:
        return name, None, 0.0, f"{name}(生态 {lora_eco} ≠ 底模 {ckpt_eco}，已跳过)"
    return str(entry.get("name") or name), urn, weight, ""


@dataclass
class CivGenerateImageTool(FunctionTool[AstrAgentContext]):
    name: str = "civ_generate_image"
    description: str = (
        "使用 Civitai 云端生成图片（不占本地显卡，约 10-35 秒/张，消耗 Buzz）。"
        "适用：用户要求画图/看画面时。底模与 LoRA 从收藏夹选取，"
        "生态自动匹配（anima LoRA 只能配 anima 底模）。"
        "模型可用【收藏夹名称】或【civitai model id】指定；"
        "同一角色的多个相似名称是不同变体（服装/姿态不同），按用户描述的特征选择。"
        "**云端支持 anima / sdxl / sd1 / flux1 / flux2 生态；"
        "Illustrious 与 Pony 底模会自动按 sdxl 提交（2026-10-17 实测可跑通），"
        "首次使用某个底模可能要等 3-4 分钟冷加载。**"
        "调用前如需确认模型是否存在，可先 civ_list_base_models / civ_list_loras。"
        "未传的参数由本工具内部按官方推荐值补齐，无需先调 civ_get_base_model_params。"
        "**参数默认值已对齐本地 SD（28 步 / CFG 5.5 / Euler a），一般不必手动指定。**"
        "**云端没有 hires fix（实测确认），画质靠「同尺寸二次重绘（img2img）」补偿，"
        "由插件配置 hires_chain 控制（默认 auto）；链模式下强制单张，quantity>1 会被收敛成 1。"
        "**尺寸直接决定细节：总像素约 2.2 MP 最优（竖图 1248×1824 / 横图 1824×1248）；小于 1.5 MP 会明显偏平，超过 2.3 MP 精修会自动跳过。用户没说尺寸时优先给 1248×1824 这个量级，别用 1024×1024。**"
        "想更接近本地那种细腻质感，建议同时挂一个**画风 LoRA**（如 Rurudo Art Style）角色 LoRA 之外再加一个。**注意：挂了画风 LoRA 就不要再在 prompt 里写 `xxx style` / `soft glossy coloring` 这类风格词**——两者叠加会把高光推成虹彩，在眼、嘴、衣边出现荧光色块（2026-11-23 实测）。"
        "可一次叠多个 LoRA（loras 数组）；底层引擎参数用 params_override 覆盖，不认识的键会被忽略并在摘要里列出。"
    )
    parameters: dict = Field(default_factory=lambda: {
        "type": "object",
        "properties": {
            "prompt": {"type": "string",
                       "description": "正向提示词（英文）。含画面主体、风格、光线等"},
            "model_name": {"type": "string",
                           "description": "【兼容旧参数】收藏夹中的底模名或 civitai model id（数字），"
                                          "如 waiANIMA_v10Base10 或 2544636；等价于 base_model"},
            "base_model": {"type": "string",
                           "description": "收藏夹中的底模名（civ_list_base_models 返回的名字，推荐用这个）；"
                                          "与 model_name 等价，同时给时以 base_model 为准。"
                                          "两个都不传时按 default_ecosystem + 收藏夹第一个云端可用底模兜底，"
                                          "并在返回摘要里写明实际用的模型"},
            "lora_name": {"type": "string",
                          "description": "【兼容旧参数】收藏夹中的 LoRA 名或 civitai model id（可选，留空不加）"},
            "loras": {"type": "array",
                      "description": "可选，可多个（一次叠多个 LoRA）。与 lora_name 同时给时两批都会加上；"
                                     "同名时以 loras 里的权重为准",
                      "items": {
                          "type": "object",
                          "properties": {
                              "name": {"type": "string",
                                       "description": "收藏夹中的 LoRA 名或 civitai model id"},
                              "version_id": {"type": "integer",
                                             "description": "可选：指定版本；不传用收藏夹锁定的版本"},
                              "weight": {"type": "number", "minimum": 0, "maximum": 1.5,
                                         "description": "权重，缺省 0.8"},
                          },
                          "required": ["name"],
                          "additionalProperties": False,
                      }},
            "lora_weight": {"type": "number",
                            "description": "LoRA 权重，默认 0.8，范围 0-1.5"},
            "negative_prompt": {"type": "string",
                                "description": "负面提示词（英文），可留空"},
            "width": {"type": "integer", "minimum": 64, "maximum": 2048, "description": "宽度（64–2048），默认 1248（不是正方形：默认竖构图 1248×1824，细节最优量级）"},
            "height": {"type": "integer", "minimum": 64, "maximum": 2048, "description": "高度（64–2048），默认 1824。横构图请显式给 width/height 对调"},
            "steps": {"type": "integer", "minimum": 1, "maximum": 60, "description": "步数（1–60），默认 28（对齐本地 SD）"},
            "cfg_scale": {"type": "number", "description": "CFG，默认 5.5（对齐本地 SD）"},
            "sampler": {"type": "string",
                        "description": "采样器。云端只认这些枚举值：euler / euler_a / dpm2 / heun / lcm / res_multistep / res_2s / ipndm / ipndm_v / tcd。其它写法（如 DPM++ 2M Karras）不会被提交，会自动省略并用服务端默认，结果里会回告。不确定就别传。"},
            "schedule": {"type": "string",
                         "description": "调度器。云端只认：karras / exponential / simple / sgm_uniform。其它值会被省略并在结果里回告。"},
            "seed": {"type": "integer",
                     "description": "随机种子（可选；不传由服务端决定）"},
            "quantity": {"type": "integer", "minimum": 1, "maximum": 4,
                         "description": "一次生成几张，默认 1（成本按张数翻倍）"},
            "allow_mature_content": {
                "type": "boolean",
                "description": "NSFW 生图意图。默认路径不声明成熟内容（平台不拦、blue 可结算）；"
                               "只有明确要求声明时才置 true，此时若服务端报余额不足会提示改用默认路径",
            },
            "params_override": {
                "type": "object",
                "description": "可选：覆盖底层引擎参数。仅允许下面这些键；未知键（如 clipSkip）"
                               "会被忽略并在返回摘要里列出，不会让请求 400。值原样提交，"
                               "本工具不改写、不从区间里替你挑一个——"
                               "**例外**：sampleMethod / schedule 是引擎枚举，会先过枚举归一，"
                               "不认识的取值不提交并回告",
                "properties": {
                    "sampleMethod": {
                        "type": "string",
                        "enum": ["euler", "euler_a", "dpm2", "heun", "lcm",
                                 "res_multistep", "res_2s", "ipndm", "ipndm_v", "tcd"],
                        "description": "与 sampler 同义，同样只认这些枚举值；"
                                       "写别的会被省略（不会 400），结果里会回告",
                    },
                    "schedule": {
                        "type": "string",
                        "enum": ["karras", "exponential", "simple", "sgm_uniform"],
                        "description": "与 sampler 的 schedule 同义，只认这些值",
                    },
                    "vaeModel": {"type": "string"},
                    "outputFormat": {"type": "string", "enum": ["jpeg", "png", "webP"]},
                    "quantity": {"type": "integer", "minimum": 1, "maximum": 4},
                },
                "additionalProperties": False,
            },
        },
        "required": ["prompt"],
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        plugin = _plugin_instance
        if plugin is None:
            return "插件未初始化"
        if not getattr(plugin, "draw_enabled", True):
            return "画图功能已在插件配置中关闭（是否启用画图 = 否），本次不生成图片。"

        # ── 先把上次超时挂起的单补取回来 ──
        # 云端排队能吃掉一分多钟（实测总 156s > 工具预算），超时的那单图仍在服务端，
        # 这里顺手取回并发出去，既不让用户白等，也不让 buzz 白花。
        try:
            _pend = getattr(plugin, "_pending_wf", None) or []
            if _pend:
                _keep = []
                _api_key = plugin.config.get("api_key", "")
                for _wid in _pend:
                    try:
                        _wf = await plugin.client.poll(_wid, max_wait=2, interval=0.5)
                    except Exception:
                        _keep.append(_wid)
                        continue
                    _st = _wf.get("status")
                    if _st == "succeeded":
                        _imgs, _src = plugin.client._pick_final(_wf)
                        for _img in _imgs:
                            _dest = plugin.temp_dir / f"late_{int(time.time()*1000)}_{uuid.uuid4().hex[:6]}.jpg"
                            try:
                                await plugin.client.__class__.download_async(_img, _dest, _api_key)
                                await context.context.event.send(
                                    MessageChain(chain=[Image.fromFileSystem(str(_dest))])
                                )
                            except Exception as _e:
                                logger.warning(f"[CivitaiMaster] 补取发图失败: {_e}")
                        logger.info(f"[CivitaiMaster] 已补取上一单超时的图: {_wid}")
                    elif _st not in ("failed", "canceled", "expired"):
                        _keep.append(_wid)
                plugin._pending_wf = _keep
        except Exception as _e:
            logger.warning(f"[CivitaiMaster] 补取挂起单失败: {_e}")
        want_mature = bool(kwargs.get("allow_mature_content"))
        # 配置闸门只拒「NSFW 意图」，不判余额、不看黄币（v6.2 §6.3）
        if want_mature and not bool(plugin.config.get("allow_nsfw_generation", True)):
            return (
                "NSFW 生图已在插件配置中关闭（allow_nsfw_generation = 否）："
                "本次属于 NSFW 意图，未提交、未扣费。要画请先在插件配置里打开该开关。"
            )
        prompt = kwargs.get("prompt", "")
        lora_key = kwargs.get("lora_name", "")
        lora_weight = float(kwargs.get("lora_weight") or 0.8)
        negative = kwargs.get("negative_prompt") or DEFAULT_NEGATIVE
        def _rng(val, lo, hi, name):
            if val < lo or val > hi:
                raise ValueError(f"{name}={val}（允许 {lo}–{hi}）")
            return val
        try:
            width = _rng(int(kwargs.get("width") or 1248), 64, 2048, "width")
            height = _rng(int(kwargs.get("height") or 1824), 64, 2048, "height")
            steps = _rng(int(kwargs.get("steps") or 28), 1, 60, "steps")
            quantity = _rng(int(kwargs.get("quantity") or 1), 1, 4, "quantity")
        except (TypeError, ValueError) as _e:
            return f"生图参数超范围：{_e}。本次未提交、未扣费。"
        cfg = float(kwargs.get("cfg_scale") or 5.5)
        # ── 画质地板：小了就抬，低了就抬，并在摘要里说清楚（别默默改用户意图）──
        floor_notes: list[str] = []
        try:
            _w0, _h0 = int(width), int(height)
            if _w0 * _h0 < MIN_PIXELS:
                k = (MIN_PIXELS / (_w0 * _h0)) ** 0.5
                width = min(2048, max(64, int(round(_w0 * k / 16)) * 16))
                height = min(2048, max(64, int(round(_h0 * k / 16)) * 16))
                floor_notes.append(f"尺寸 {_w0}×{_h0} 太小会发糊，已按比例抬到 {width}×{height}")
            if cfg < MIN_CFG:
                floor_notes.append(f"cfg {cfg} 偏低会让结构发散，已抬到 {MIN_CFG}")
                cfg = MIN_CFG
        except Exception:
            pass
        seed = kwargs.get("seed")
        seed = int(seed) if seed is not None else None
        # 默认采样器对齐本地 SD 的「Euler a」（云端枚举名 euler_a）。
        sampler = str(kwargs.get("sampler") or "").strip() or "euler_a"
        schedule = str(kwargs.get("schedule") or "").strip() or None
        # 云端 `sampleMethod`/`schedule` 是 C# 枚举，A1111 写法（"DPM++ 2M Karras"）会直接 400。
        # 这里先归一：能映射就映射，映射不了就不发 + 回告，绝不让原始串进请求体。
        sampler, schedule, sampler_note = normalize_sampler(sampler, schedule)
        overrides, ignored_keys = normalize_params_override(kwargs.get("params_override"))

        model_key = str(kwargs.get("base_model") or kwargs.get("model_name") or "").strip()
        auto_note = ""
        if model_key:
            ckpt = plugin.favorites.find_entry(model_key)
        else:
            # §4.2.5：required 放宽为 ["prompt"] 之后的兜底 —— default_ecosystem + 第一个云端可用底模
            ckpt, auto_note = _pick_default_checkpoint(plugin)
            if ckpt is None:
                return (
                    "没传 base_model / model_name，收藏夹里也没有云端可用的底模。"
                    + EMPTY_INDEX_HINT
                )
            model_key = str(ckpt.get("name") or "")
        if not ckpt or ckpt.get("type") != "checkpoint" or not is_cloud_supported(ckpt):
            avail = ", ".join(
                f"{e['name']}(id {e.get('model_id')})"
                for e in plugin.favorites.list_by_type("checkpoint")
                if is_cloud_supported(e)
            )[:400]
            if ckpt and ckpt.get("type") == "checkpoint" and not is_cloud_supported(ckpt):
                return (f"底模 {ckpt.get('local_name') or ckpt['name']} 是 "
                        f"{ckpt.get('ecosystem')} 生态，云端暂不支持（仅 anima/sdxl/sd1/flux1/flux2）。"
                        f"请建议用户本地生成或换 anima/sdxl 底模。云端可用: {avail}")
            return f"收藏夹中找不到底模 {model_key!r}。可用底模: {avail}"

        try:
            await context.context.event.send(
                MessageChain(chain=[Plain("☁️ 正在云端生成，请等待...")])
            )
        except Exception:
            pass

        loras: dict[str, float] = {}
        reports: list[str] = []
        if lora_key:
            le = plugin.favorites.find_entry(lora_key)
            if le and is_cloud_supported(le) and le.get("type") == "lora":
                loras[le["air_urn"]] = lora_weight
                reports.append(f"{le['name']}×{lora_weight}")
            elif le and not is_cloud_supported(le):
                reports.append(f"{le.get('local_name') or le['name']}(生态 {le.get('ecosystem')} 云端不可用，已跳过)")
            else:
                reports.append(f"{lora_key}(未入藏，已跳过)")
        # `loras` 数组（§4.2.5）：真的接进 LoRA 段 —— 逐项解析收藏夹、按底模生态校验，
        # 再并进同一个 {air_urn: weight} dict（sdcpp 的 loras 就是 dict，原生支持多个）。
        # 坏的一项只跳过并回列，不让整单 400。
        for raw in kwargs.get("loras") or []:
            name, urn, weight, why = _resolve_lora_item(plugin, raw, ckpt.get("ecosystem", "sdxl"))
            if urn is None:
                reports.append(why)
            else:
                loras[urn] = weight
                reports.append(f"{name}×{weight}")
        lora_report = ", ".join(r for r in reports if r) or "无"

        # 云端画质链（生成 → 插值放大 → 二次重绘 → JPEG）：配置关掉就退回单步，行为与改前一致。
        chain_on = str(plugin.config.get("hires_chain", "auto") or "auto").lower() != "off"
        h_scale = float(plugin.config.get("hires_scale", 1.5) or 1.5)
        h_denoise = float(plugin.config.get("hires_denoise", 0.4) or 0.4)
        h_steps = int(plugin.config.get("hires_steps", 12) or 12)

        # notes 必须**在 generate 之前**建好并传进去：降级/尺寸提示由 cloud 侧 append，
        # 这样 generate 的返回值仍是三元组，两处解包都不用改。
        notes: list[str] = []

        try:
            images, cost, account = await plugin.client.generate(
                ecosystem=ckpt.get("ecosystem", "sdxl"),
                model_urn=ckpt["air_urn"],
                prompt=prompt,
                negative_prompt=negative,
                width=width, height=height, steps=steps, cfg_scale=cfg,
                seed=seed,
                quantity=quantity,
                sampler=sampler,
                schedule=schedule,
                overrides=overrides or None,
                loras=loras or None,
                declare_mature=want_mature,
                hires_chain=chain_on,
                hires_scale=h_scale,
                hires_denoise=h_denoise,
                hires_steps=h_steps,
                notes=notes,
                poll_interval=float(plugin.config.get("poll_interval_seconds", 2.0) or 2.0),
                poll_max_wait=min(
                    int(plugin.config.get("poll_max_wait_seconds", TOOL_WAIT_BUDGET) or TOOL_WAIT_BUDGET),
                    TOOL_WAIT_BUDGET,
                ),
            )
        except Exception as e:
            msg = str(e)
            if "轮询超时" in msg:
                # 云端排队可能吃掉一分多钟（实测 156 秒才完成）。超时不再等于失败：
                # 把 workflow id 挂在插件上，下次调用画图时先补取，图不白花钱。
                try:
                    _m = re.search(r"workflow:\s*([0-9a-z-]+)", msg, re.I)
                    if _m:
                        pend = getattr(plugin, "_pending_wf", None)
                        if pend is None:
                            pend = []
                            setattr(plugin, "_pending_wf", pend)
                        pend.append(_m.group(1))
                except Exception:
                    pass
                # 框架对单次工具调用有 150 秒硬超时（tool_loop_agent_runner），
                # 所以这里最多等到 TOOL_WAIT_BUDGET；**不能**让它一直挂着等 300 秒，
                # 那样框架会直接抛 TimeoutError、用户只看到「卡住」。
                return (
                    f"图还没出完：本次等待已到上限（约 {TOOL_WAIT_BUDGET} 秒）。{msg}。"
                    "云端任务通常还在跑——过一会儿再让我查一次，或者直接说「再画一次」。"
                )
            return f"云端生图失败: {e}"

        sent = 0
        api_key = plugin.config.get("api_key", "")
        for img in images:
            dest = plugin.temp_dir / f"llm_{int(time.time()*1000)}_{uuid.uuid4().hex[:6]}.jpg"
            try:
                await plugin.client.__class__.download_async(img, dest, api_key)
                await context.context.event.send(
                    MessageChain(chain=[Image.fromFileSystem(str(dest))])
                )
                sent += 1
            except Exception as e:
                logger.warning(f"[CivitaiMaster] LLM 生图发送失败: {e}")

        try:
            plugin.favorites.bump_use_count(ckpt, delta=1)
        except Exception as e:
            logger.warning(f"[CivitaiMaster] use_count 回写失败: {e}")
        plugin.usage.record(images=len(images), buzz=cost)
        # notes 已在 generate 之前建好（cloud 侧会往里 append 降级/尺寸提示）。
        # 注意顺序：cloud 追加的文案排在 auto_note / sampler_note 之前 —— 无害。
        for _fn in floor_notes:
            notes.append(_fn)
        if auto_note:
            notes.append(auto_note)
        if sampler_note:
            notes.append(sampler_note)
        if chain_on and quantity > 1:
            notes.append("多张（quantity>1）与画质链互斥，本次只出 1 张")
        if ignored_keys:
            notes.append(
                "params_override 忽略的键: " + ", ".join(ignored_keys)
                + "（未提交，按引擎默认值兜底）"
            )
        if chain_on:
            w0 = (images[0].get("width") if images else None) or "?"
            h0 = (images[0].get("height") if images else None) or "?"
            if any("已回退原图" in n for n in notes):
                notes.append(f"画质链：放大步未完成，本次交付的是底图 {w0}×{h0}")
            else:
                notes.append(f"画质链：生成→插值放大→二次重绘→JPEG（实际输出 {w0}×{h0}）")
        return format_task_summary(
            sent=sent,
            ckpt_name=str(ckpt.get("name") or ""),
            lora_report=lora_report,
            images=images,
            cost=cost,
            account=account or "",
            notes="；".join(notes),
        )


@dataclass
class CivSearchModelsTool(FunctionTool[AstrAgentContext]):
    name: str = "civ_search_models"
    description: str = (
        "搜索 Civitai 上的模型（底模/LoRA）。用于帮用户找模型、"
        "确认某个角色/风格是否有云端可用的模型。"
    )
    parameters: dict = Field(default_factory=lambda: {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "搜索关键词（角色名/风格/作者）"},
            "model_type": {"type": "string",
                           "description": "类型: Checkpoint 或 LORA，留空搜全部"},
            "base_model": {"type": "string",
                           "description": "底模过滤: Anima/Illustrious/SDXL 1.0/Flux.1 D 等，留空不限"},
        },
        "required": ["query"],
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        from . import civitai_client as cc
        query = kwargs.get("query", "")
        mtype = kwargs.get("model_type") or None
        base = kwargs.get("base_model") or None
        res = await cc.search_models(
            query, types=mtype, base_models=base,
            sort="Most Downloaded", period="AllTime", limit=10,
        )
        items = res.get("items") or []
        if not items:
            return f"没有找到匹配 {query!r} 的模型"
        lines = []
        for it in items[:8]:
            bases = ",".join(it.get("baseModels") or [])
            dl = (it.get("stats") or {}).get("downloadCount", 0)
            v = (it.get("modelVersions") or [{}])[0]
            tw = (v.get("trainedWords") or [""])[0][:40]
            lines.append(
                f"[{it.get('id')}] {it.get('name')} | {it.get('type')} | {bases} "
                f"| dl={dl} | 触发词: {tw}"
            )
        return "搜索结果（id | 名称 | 类型 | 底模 | 下载量 | 触发词）:\n" + "\n".join(lines)


@dataclass
class CivGetModelDetailTool(FunctionTool[AstrAgentContext]):
    name: str = "civ_get_model_detail"
    description: str = "获取 Civitai 模型详情：版本列表、触发词、文件大小、AIR URN。"
    parameters: dict = Field(default_factory=lambda: {
        "type": "object",
        "properties": {
            "model_id": {"type": "integer", "description": "civitai 模型 id"},
        },
        "required": ["model_id"],
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        from . import civitai_client as cc
        try:
            mid = int(kwargs.get("model_id"))
        except (TypeError, ValueError):
            return "model_id 必须是数字"
        detail = await cc.fetch_model_detail(mid)
        if not detail:
            return f"模型 {mid} 不存在或查询失败"
        lines = [
            f"名称: {detail.get('name')}",
            f"类型: {detail.get('type')} | 底模: {','.join(detail.get('baseModels') or [])}",
            f"NSFW: {detail.get('nsfw')}",
        ]
        for v in (detail.get("modelVersions") or [])[:5]:
            files = v.get("files") or []
            size = ""
            if files:
                size = f" | {round((files[0].get('sizeKB') or 0)/1048576, 1)}GB"
            tw = ",".join((v.get("trainedWords") or [])[:5])[:80]
            lines.append(
                f"版本 [{v.get('id')}] {v.get('name')} | {v.get('baseModel')}{size} "
                f"| 触发词: {tw or '无'}"
            )
        return "\n".join(lines)


@dataclass
class CivManageFavoritesTool(FunctionTool[AstrAgentContext]):
    name: str = "civ_manage_favorites"
    description: str = (
        "管理模型收藏夹：列出收藏、查看详情、按 civitai id 入藏、移除。"
        "生图选模型前可用本工具确认收藏夹内容。"
    )
    parameters: dict = Field(default_factory=lambda: {
        "type": "object",
        "properties": {
            "action": {"type": "string",
                       "description": "list / info / add / remove"},
            "name": {"type": "string",
                     "description": "模型名（info/remove 用）或 civitai id（add 用）"},
        },
        "required": ["action"],
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        from . import civitai_client as cc
        plugin = _plugin_instance
        if plugin is None:
            return "插件未初始化"
        action = kwargs.get("action", "list")
        name = (kwargs.get("name") or "").strip()
        fav = plugin.favorites

        if action == "list":
            entries = fav.list_all()
            if not entries:
                return "收藏夹为空"
            lines = []
            for e in entries:
                mark = "☁️" if is_cloud_supported(e) else "📴"
                disp = e.get("local_name") or e.get("name") or "?"
                lines.append(
                    f"{mark} [{e['type'][:4]}] {disp} (id {e.get('model_id')}) "
                    f"| {e.get('ecosystem', '?')}"
                )
            return f"收藏夹 {len(entries)} 个（☁️=云端可用，📴=仅本地）:\n" + "\n".join(lines[:40])

        if action == "info":
            e = fav.find_entry(name)
            if not e:
                return f"收藏夹中找不到 {name!r}"
            cloud_state = "可用" if is_cloud_supported(e) else (
                f"生态 {e.get('ecosystem')} 云端暂不支持" if e.get("cloud_ready") else "不可用")
            return (
                f"{e.get('local_name') or e['name']} (id {e.get('model_id')}) | "
                f"{e['type']} | {e.get('ecosystem')} | 云端{cloud_state} | "
                f"触发词: {', '.join(e.get('trigger_words', [])[:8]) or '无'}"
            )

        if action == "add":
            if not name.isdigit():
                return "add 需要 civitai 模型 id（数字）"
            try:
                detail = await cc.fetch_model_detail(int(name), raise_on_error=True)
                action_done, entry = fav.add_from_civitai(detail)
                note = plugin.rebuild_cloud_index()
                return (
                    f"✅ 已{'入藏' if action_done == 'added' else '更新'} "
                    f"{entry['name']}（id {entry['model_id']}，{entry['ecosystem']}）｜{note}"
                )
            except Exception as e:
                return f"入藏失败: {e}"

        if action == "remove":
            e = fav.find_entry(name)
            if not e:
                return f"找不到 {name!r}"
            try:
                section, key = fav.locate_entry(e)
                fav.delete_entry_strict(section, key)
                note = plugin.rebuild_cloud_index()
                return f"✅ 已移除 {e.get('local_name') or e.get('name')}｜{note}"
            except Exception as exc:
                return f"移除失败: {exc}"

        return f"未知 action: {action}"


@dataclass
class CivGetBuzzBalanceTool(FunctionTool[AstrAgentContext]):
    name: str = "civ_get_buzz_balance"
    description: str = "查询 Civitai 账号 Buzz 余额（blue/green/yellow 三色）。"
    parameters: dict = Field(default_factory=lambda: {
        "type": "object", "properties": {},
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        from .buzz import get_balance
        plugin = _plugin_instance
        if plugin is None:
            return "插件未初始化"
        bal = await get_balance(plugin.config.get("api_key", ""))
        if bal is None:
            return "余额查询失败（tRPC 端点无响应），本地统计: " + str(plugin.usage.today())
        t = plugin.usage.today()
        return (
            f"💰 Blue {bal['blue']} | Green {bal['green']} | Yellow {bal['yellow']}\n"
            f"今日本地消耗: {t['buzz']} Buzz / {t['images']} 张"
        )



def _list_fav_lines(plugin, want: str) -> list:
    """按类型列收藏条目，每行给「展示名 ｜ 本地文件名 ｜ 版本 ｜ 生态」。

    want: "checkpoint" 或 "lora"。只列能在云端跑的（cloud_ready）。
    之所以要带本地文件名：用户日常是拿文件名（如 rinAnimeArtflow_v50_2）来称呼底模的，
    只给展示名（RIN Flanime Illustrious）会让模型对不上号。
    """
    out = []
    try:
        data = plugin.favorites.data or {}
        entries = list((data.get("models") or {}).values())
    except Exception:
        return out
    for e in entries:
        if not isinstance(e, dict):
            continue
        if str(e.get("type") or "") != want:
            continue
        if not e.get("cloud_ready"):
            continue
        name = str(e.get("name") or e.get("civitai_name") or "").strip()
        local = str(e.get("local_name") or "").strip()
        ver = str(e.get("version_name") or "").strip()
        eco = str(e.get("ecosystem") or "").strip()
        bits = [name or local or "(无名)"]
        if local and local != name:
            bits.append("本地文件 " + local)
        if ver:
            bits.append(ver)
        if eco:
            bits.append(eco)
        out.append(" ｜ ".join(bits))
    out.sort()
    return out

def _resolve_fav(plugin, index, section: str, name: str) -> dict:
    """把一个名字解析成 `{model_id, version_id}`。

    清单里每行印的是「展示名 ｜ 本地文件」两个名字，模型回喂哪个都得能对上，
    所以两步走：先查派生索引（展示名），失败再退回收藏夹本地匹配
    （`find_entry` 认 local_name / 带不带扩展名的文件名 / 前缀 / 子串）。
    """
    miss = {"model_id": None, "version_id": None}
    key = (name or "").strip()
    if not key:
        return miss
    from .cloud_favorites import lookup

    hit = lookup(index, section, key)
    if hit.get("model_id") is not None:
        return hit
    want = "checkpoint" if section == "base_models" else "lora"
    try:
        entry = plugin.favorites.find_entry(key)
    except Exception:
        entry = None
    if isinstance(entry, dict) and str(entry.get("type") or "") == want:
        if entry.get("model_id") is not None:
            return {"model_id": entry.get("model_id"), "version_id": entry.get("version_id")}
    return miss


@dataclass
class CivListBaseModelsTool(FunctionTool[AstrAgentContext]):
    name: str = "civ_list_base_models"
    description: str = (
        "列出收藏夹里可当底模的条目（每行给：展示名 ｜ 本地文件名 ｜ 版本 ｜ 生态）。"
        "用户平时常用本地文件名（如 rinAnimeArtflow_v50_2）称呼底模，两种名字都能对上；画图前先看这个。"
    )
    parameters: dict = Field(default_factory=lambda: {
        "type": "object", "properties": {}, "required": [],
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        plugin = _plugin_instance
        if plugin is None:
            return "插件未初始化"
        items = _list_fav_lines(plugin, "checkpoint")
        if not items:
            return "收藏夹里没有云端可用的底模。" + EMPTY_INDEX_HINT
        return (f"收藏夹底模 {len(items)} 个（每行给：展示名 ｜ 本地文件名 ｜ 版本 ｜ 生态）：\n"
                + "\n".join(items))


@dataclass
class CivListLorasTool(FunctionTool[AstrAgentContext]):
    name: str = "civ_list_loras"
    description: str = (
        "列出收藏夹里的 LoRA（每行给：展示名 ｜ 本地文件名 ｜ 版本 ｜ 生态）。"
        "两个名字都能直接回喂给 civ_get_lora_params 与 civ_generate_image；"
        "接着用 civ_get_lora_params 查触发词与推荐权重。"
    )
    parameters: dict = Field(default_factory=lambda: {
        "type": "object", "properties": {}, "required": [],
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        plugin = _plugin_instance
        if plugin is None:
            return "插件未初始化"
        items = _list_fav_lines(plugin, "lora")
        if not items:
            return "收藏夹里没有云端可用的 LoRA。" + EMPTY_INDEX_HINT
        return (f"收藏夹 LoRA {len(items)} 个（每行给：展示名 ｜ 本地文件名 ｜ 版本 ｜ 生态）：\n"
                + "\n".join(items))


@dataclass
class CivGetBaseModelParamsTool(FunctionTool[AstrAgentContext]):
    name: str = "civ_get_base_model_params"
    description: str = (
        "查一个底模的推荐出图参数（名称或 model_id 二选一）。"
        "返回 baseModel/生态/AIR URN/触发词/推荐 steps、cfg、采样器、尺寸、负面词与参数来源。"
        "查到的参数可直接传给 civ_generate_image；没查到的不要猜。"
    )
    parameters: dict = Field(default_factory=lambda: {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "civ_list_base_models 返回的名字"},
            "model_id": {"type": "integer",
                         "description": "可选，直接给 civitai model id（与 name 二选一）"},
        },
        "required": [],
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        from . import civitai_client as cc
        from .cloud_favorites import names
        from .model_params import parse_recommended_params
        plugin = _plugin_instance
        if plugin is None:
            return "插件未初始化"
        name = (kwargs.get("name") or "").strip()
        mid = kwargs.get("model_id")
        index = plugin.cloud_index()
        if mid is None and name:
            mid = _resolve_fav(plugin, index, "base_models", name).get("model_id")
        if mid is None:
            avail = ", ".join(names(index, "base_models")[:20])
            return f"找不到底模 {name!r}。可用: {avail or '（' + EMPTY_INDEX_HINT + '）'}"
        try:
            mid = int(mid)
        except (TypeError, ValueError):
            return "model_id 必须是数字"
        detail = await cc.fetch_model_detail(mid)
        if not detail:
            return f"模型 {mid} 不存在或查询失败"
        versions = detail.get("modelVersions") or []
        ver = versions[0] if versions else {}
        vid = ver.get("id")
        base_raw = ver.get("baseModel") or ((detail.get("baseModels") or [None])[0])
        eco = normalize_ecosystem(base_raw)
        params = parse_recommended_params(
            description="\n\n".join(
                part for part in (ver.get("description") or "", detail.get("description") or "") if part
            ),
            images=ver.get("images") or [],
            defaults=plugin.config,
        )
        air = ver.get("air") or ""
        if not air and vid is not None:
            air = build_air_urn(eco, str(detail.get("type") or "lora"), mid, vid)
        lines = [
            f"名称: {detail.get('name')}",
            f"model_id: {mid} | version_id: {vid}",
            f"baseModel: {base_raw or '?'} | ecosystem: {eco}",
            f"AIR URN: {air or '（缺 version_id，无法生成）'}",
            f"触发词: {', '.join((ver.get('trainedWords') or [])[:8]) or '无'}",
            f"supportsGeneration: {ver.get('supportsGeneration', '未知')}"
            f" | canGenerate: {ver.get('canGenerate', '未知')}",
            "推荐参数: " + _format_params(params),
            f"参数来源: {params.get('source')}",
        ]
        if params.get("notes"):
            lines.append("备注: " + "；".join(params["notes"]))
        return "\n".join(lines)


@dataclass
class CivGetLoraParamsTool(FunctionTool[AstrAgentContext]):
    name: str = "civ_get_lora_params"
    description: str = (
        "查一个 LoRA 的触发词/生态/推荐权重（name 或 model_id 二选一，可选 version_id）。"
        "若返回『候选版本列表』，请用列表里的 version_id 重新调用本工具——不要自己挑最新版。"
    )
    parameters: dict = Field(default_factory=lambda: {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "civ_list_loras 返回的名字"},
            "model_id": {"type": "integer", "description": "可选，与 name 二选一"},
            "version_id": {"type": "integer",
                           "description": "可选；不传用字典锁定版本或最新版。"
                                          "若上次返回了『候选版本列表』，请用列表里的 version_id 重新调用本工具"},
        },
        "required": [],
    })

    async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
        from . import civitai_client as cc
        from .cloud_favorites import names
        from .model_params import fetch_version_detail, html_to_text, parse_recommended_params
        plugin = _plugin_instance
        if plugin is None:
            return "插件未初始化"
        name = (kwargs.get("name") or "").strip()
        mid = kwargs.get("model_id")
        vid = kwargs.get("version_id")
        index = plugin.cloud_index()
        pinned = _resolve_fav(plugin, index, "loras", name) if name else {"model_id": None, "version_id": None}
        if mid is None:
            mid = pinned.get("model_id")
        if vid is None:
            vid = pinned.get("version_id")
        if mid is None:
            avail = ", ".join(names(index, "loras")[:20])
            return f"找不到 LoRA {name!r}。可用: {avail or '（' + EMPTY_INDEX_HINT + '）'}"
        try:
            mid = int(mid)
            vid = int(vid) if vid is not None else None
        except (TypeError, ValueError):
            return "model_id / version_id 必须是数字"

        if vid is None:
            detail = await cc.fetch_model_detail(mid)
            if not detail:
                return f"模型 {mid} 不存在或查询失败"
            versions = detail.get("modelVersions") or []
            bases = {str(v.get("baseModel") or "?") for v in versions}
            if len(bases) > 1:
                rows = [
                    f"  version_id {v.get('id')} | {v.get('baseModel')} | {v.get('name')}"
                    f" | {', '.join((v.get('trainedWords') or [])[:3]) or '无触发词'}"
                    for v in versions[:10]
                ]
                return (
                    f"{detail.get('name')} 有 {len(bases)} 个不同底模的版本，本工具不擅自选最新版。\n"
                    "候选版本列表（请用列表里的 version_id 重新调用 civ_get_lora_params）:\n"
                    + "\n".join(rows)
                )
            vid = (versions[0] or {}).get("id") if versions else None
            if vid is None:
                return f"模型 {mid} 没有可用版本"

        ver = await fetch_version_detail(vid)
        if not ver:
            return f"版本 {vid} 查询失败"
        base_raw = ver.get("baseModel")
        eco = normalize_ecosystem(base_raw)
        text = html_to_text(ver.get("description") or "")
        weight = 0.8
        m = re.search(r"(?:weight|权重)\s*[:=]?\s*([\d.]+)", text, re.I) if text else None
        if m:
            try:
                weight = float(m.group(1))
            except ValueError:
                weight = 0.8
        params = parse_recommended_params(
            description=ver.get("description") or "",
            images=ver.get("images") or [],
            defaults={},
        )
        lines = [
            f"名称: {ver.get('model', {}).get('name') if isinstance(ver.get('model'), dict) else name}",
            f"model_id: {mid} | version_id: {vid}",
            f"baseModel: {base_raw or '?'} | ecosystem: {eco}",
            f"AIR URN: {ver.get('air') or build_air_urn(eco, 'lora', mid, vid)}",
            f"触发词: {', '.join((ver.get('trainedWords') or [])[:8]) or '无'}",
            f"推荐权重: {weight:.2f}（传 lora_weight）",
            f"参数来源: {'description' if text else 'recipe_default'}",
        ]
        if params.get("notes"):
            lines.append("备注: " + "；".join(params["notes"]))
        return "\n".join(lines)


def _format_params(params: dict) -> str:
    """Render one parsed parameter set as a single readable line.

    Args:
        params: Result of `parse_recommended_params`.

    Returns:
        Text like `steps=30 | cfg=4.0 | sampler=Euler a | 1024×1024 | ...`.
    """
    parts = []
    if params.get("steps") is not None:
        parts.append(f"steps={params['steps']}")
    if params.get("cfg_scale") is not None:
        parts.append(f"cfg={params['cfg_scale']}")
    if params.get("sampler"):
        parts.append(f"sampler={params['sampler']}")
    if params.get("schedule"):
        parts.append(f"schedule={params['schedule']}")
    if params.get("width") and params.get("height"):
        parts.append(f"{params['width']}×{params['height']}")
    if params.get("clip_skip") is not None:
        parts.append(f"clip_skip={params['clip_skip']}（仅供参考，云端不提交）")
    if params.get("negative_prompt"):
        parts.append(f"negative={params['negative_prompt'][:80]}")
    return " | ".join(parts) or "（没解析到，按默认值或省略）"


ALL_TOOL_CLASSES = [
    CivGenerateImageTool,
    CivSearchModelsTool,
    CivGetModelDetailTool,
    CivManageFavoritesTool,
    CivGetBuzzBalanceTool,
    CivListBaseModelsTool,
    CivGetBaseModelParamsTool,
    CivListLorasTool,
    CivGetLoraParamsTool,
]

LEGACY_TOOL_ALIASES = [
    (CivGenerateImageTool, "generate_image_cloud"),
    (CivSearchModelsTool, "search_civitai_models"),
    (CivGetModelDetailTool, "get_model_detail"),
    (CivManageFavoritesTool, "manage_favorites"),
    (CivGetBuzzBalanceTool, "get_buzz_balance"),
]

# 兼容旧符号引用
GenerateImageCloudTool = CivGenerateImageTool
SearchCivitaiModelsTool = CivSearchModelsTool
GetModelDetailTool = CivGetModelDetailTool
ManageFavoritesTool = CivManageFavoritesTool
GetBuzzBalanceTool = CivGetBuzzBalanceTool
