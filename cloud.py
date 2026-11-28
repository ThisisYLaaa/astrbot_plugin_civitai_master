"""Orchestration API 封装（Civitai 云端生图）。

实测结论（2026-10-16，LeakedYilo 账号）：
- 端点：POST https://orchestration.civitai.com/v2/consumer/workflows?wait=60
  body: {"steps":[{"$type":"imageGen","input":{...}}]}（$type 单键，勿加 type）
- civitai.red 的 orchestration 被 Cloudflare 拦截（403），生成只能走 com
- sdcpp 引擎支持 ecosystem: sd1/sdxl/anima/flux1/flux2
  （Illustrious / Pony 已统一走 sdxl 桶，见 favorites.BASE_TO_ECO）
- AIR URN 格式：urn:air:<eco>:<checkpoint|lora>:civitai:<modelId>@<versionId>
- 价格实测：anima 1024x1024/25步/cfg7 = 11 blue buzz/张，LoRA 叠加 +2/个
- whatif=true 未生效（直接执行）；本插件不启用该参数（不算钱，URL 里带不带都不写）

HTTP 层用 requests + to_thread（AstrBot 事件循环内 aiohttp 行为不可靠）。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import requests

from .favorites import CLOUD_ECOSYSTEMS
from .netpool import pool_run

ORCH_BASE = "https://orchestration.civitai.com"

_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36",
}

# LoRA 参数形态：sdcpp/klein 用 dict {airUrn: strength}；flux dev 用 array
DICT_LORA_ENGINES = {"sdcpp", "flux2"}

# 引擎枚举白名单（2026-11-23 实测：orchestration 的 `sampleMethod` / `schedule`
# 是 C# 枚举，传 A1111 风格字符串（如 "DPM++ 2M Karras"）会被 ASP.NET 直接 400：
#   "The JSON value could not be converted to Civitai.Orchestration.Models.SdCppSampleMethod."
# 下面只收实测通过的取值；不在表里的一律**不发**，改用服务端默认并回告调用方。
SDCPP_SAMPLE_METHODS = frozenset({
    "euler", "euler_a", "dpm2", "heun", "lcm",
    "res_multistep", "res_2s", "ipndm", "ipndm_v", "tcd",
})
SDCPP_SCHEDULES = frozenset({"karras", "exponential", "simple", "sgm_uniform"})

# ── 云端 hires（二次重绘）──
# 2026-11-23 实测结论：`imageGen` 的 `createVariant` 就是 img2img（带 `image` + `strength`），
# 与本地 Forge 的 hires fix 同构：「插值放大 → 以放大图为 init、低 denoise 重绘」。
# 早先那条「压缩生成尺寸 → 4x ESRGAN 放大」是错的：把生成侧压到 0.2 MP 会让 SDXL 画不出结构，
# 放大只是把崩坏放大（实测出图手/书全糊成色块、过曝、彩色描边）。
# 2026-11-23 晚系统搜参（烧 ~155 buzz、10 组对照）的结论：
# **放大是负收益** —— base 直接出目标尺寸、只做「同尺寸精修」最干净。
# 对照：base 1024×1536 → 放大到 1216×1824 重绘 = 细节平、皮肤蜡、有荧光块；
#       base 1248×1824 → 同尺寸 strength 0.30/16 步重绘 = 脸干净、发丝与蕾丝都出来。
# 反面证据：strength 0.5 会发花、base steps 36 与 cfg 6.5 都会出彩色噪点。
HIRES_SCALE = 1.0      # 默认不放大（同尺寸精修）——想要放大可以调，但不建议超过 1.2
HIRES_DENOISE = 0.30   # createVariant 的 strength：低强度只做精修，不重画结构
HIRES_STEPS = 16       # 二次重绘步数：16 是细节与噪点的平衡点，再高开始出彩噪
HIRES_MAX_WIDTH = 2048  # 精修宽的上限
# **总像素上限（实测硬限制）**：2026-11-23 对照同一份 body 只改放大后尺寸 ——
# 1280×1920（2.46 MP）succeeded；1536×2304（3.54 MP）连续两次 failed（且各扣 13 buzz、
# 退回 6）。所以二次重绘这一步吃不住 3.5 MP，按 2.5 MP 留出余量。
HIRES_MAX_PIXELS = 2_300_000


def hires_target_size(width: int, height: int, scale: float | None = None) -> tuple[int, int]:
    """按请求尺寸算 hires 目标尺寸：`请求 × scale`，取 8 的倍数，受宽/总像素双重上限约束。

    Args:
        width: 请求宽。
        height: 请求高。
        scale: 放大倍数；None 时用模块默认 `HIRES_SCALE`（调用方一般从配置读）。

    Returns:
        `(tw, th)`：比例与请求一致；总像素不超过 `HIRES_MAX_PIXELS`；
        **`tw` 与 `th` 都是 16 的倍数**——实测 `createVariant` 只接受 16 倍数的尺寸
        （1248×1824、1280×1920 成功；1232×1848 失败），而 `convertImage` 的 resize
        只给 `targetWidth`、高度由服务端按比例算，所以必须从「能预测出 16 倍数高度」的
        `tw` 里挑。
    """
    s = HIRES_SCALE if scale is None else float(scale)
    if not width:
        return 64, 64
    want = int(round(width * s / 16)) * 16
    want = max(64, min(HIRES_MAX_WIDTH, want))

    tw = want
    while tw > 64:
        th = int(round(tw * height / width))
        if tw % 16 == 0 and th % 16 == 0 and tw * th <= HIRES_MAX_PIXELS:
            return tw, th
        tw -= 16
    tw = max(64, (want // 16) * 16)
    return tw, max(64, int(round(tw * height / width / 16)) * 16)

# A1111 / WebUI 常见写法 → (sampleMethod, schedule)，只为最容易撞上的几个名字兜底。
# 没收录的同样走「不发 + 回告」，绝不把原始串塞进请求体。
A1111_SAMPLER_ALIASES = {
    "euler": ("euler", None),
    "euler a": ("euler_a", None),
    "euler_a": ("euler_a", None),
    "heun": ("heun", None),
    "lcm": ("lcm", None),
    "dpm2": ("dpm2", None),
    "dpm2 a": ("dpm2", None),
    "karras": ("euler", "karras"),
    "dpm++ 2m karras": ("res_multistep", "karras"),
    "dpm++ 2m": ("res_multistep", None),
    "dpm++ sde karras": ("euler_a", "karras"),
    "unipc": ("res_multistep", None),
    "restart": ("res_multistep", None),
    "lms": ("euler", None),
    "lms karras": ("euler", "karras"),
}


def normalize_sampler(sampler, schedule=None) -> tuple[str | None, str | None, str]:
    """把调用方给的采样器/调度器归一成引擎枚举值。

    Args:
        sampler: LLM 或配置传来的采样器名（可能是 A1111 写法，也可能是枚举值本身）。
        schedule: 可选的调度器名。

    Returns:
        `(sampleMethod, schedule, note)`。无法映射时对应位为 None（= 不发送，
        交给服务端默认），并在 `note` 里给出可读说明；正常映射时 `note` 为空串。
    """
    raw = (sampler or "").strip()
    sched = (schedule or "").strip() or None
    notes: list[str] = []

    method: str | None = None
    if raw:
        low = raw.lower()
        if low in SDCPP_SAMPLE_METHODS:
            method = low
        elif low in A1111_SAMPLER_ALIASES:
            method, hint_sched = A1111_SAMPLER_ALIASES[low]
            if sched is None and hint_sched:
                sched = hint_sched
        else:
            notes.append(
                f"采样器 {raw!r} 云端不支持，已用服务端默认；"
                f"可用: {', '.join(sorted(SDCPP_SAMPLE_METHODS))}"
            )

    if sched:
        low_s = sched.lower()
        if low_s in SDCPP_SCHEDULES:
            sched = low_s
        else:
            notes.append(
                f"调度器 {sched!r} 云端不支持，已省略；"
                f"可用: {', '.join(sorted(SDCPP_SCHEDULES))}"
            )
            sched = None

    return method, sched, "；".join(notes)

# `params_override` 白名单：LLM 键 → orchestration `imageGen.input` 字段名（方案 §4.2.5 定稿枚举）。
# `clipSkip` **不在**其中：云端一律不提交（§4.2.2 三处口径统一），传了会被当未知键忽略并回列。
OVERRIDE_INPUT_KEYS = {
    "sampleMethod": "sampleMethod",
    "schedule": "schedule",
    "vaeModel": "vaeModel",
    "outputFormat": "outputFormat",
    "quantity": "quantity",
}
_OVERRIDE_TARGETS = frozenset(OVERRIDE_INPUT_KEYS.values())


def normalize_params_override(raw) -> tuple[dict, list[str]]:
    """把 LLM 传来的 `params_override` 拆成（可提交的覆盖, 被忽略的键）。

    两个硬口径：
    - **R25 / §4.2.5**：未知键一律忽略并回列，绝不原样塞进请求体（那会 400）。
    - **§4.4.1**：已知键的**值原样透传**——不收窄区间、不替调用方选值、不补默认值。
      类型/枚举层面的校验交给工具 schema 声明的 `type`/`enum`。

    Args:
        raw: LLM 传来的 `params_override`（可能是任何 JSON 类型）。

    Returns:
        `(allowed, ignored)`；`allowed` 的键已换成 `imageGen.input` 字段名，
        `ignored` 是保持传入顺序的原始键名列表。空/None 输入返回 `({}, [])`。
    """
    if not raw:
        return {}, []
    if not isinstance(raw, dict):
        return {}, [f"<params_override 不是对象: {type(raw).__name__}>"]
    allowed: dict = {}
    ignored: list[str] = []
    for key, value in raw.items():
        target = OVERRIDE_INPUT_KEYS.get(key)
        if target is None:
            ignored.append(str(key))
            continue
        allowed[target] = value
    return allowed, ignored


class CloudGenError(Exception):
    """云端生图失败。"""


class OrchestrationClient:
    def __init__(self, api_key: str, timeout: int = 120):
        if not api_key:
            raise CloudGenError("未配置 Civitai API key")
        self.api_key = api_key
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update(_HEADERS)
        self._session.headers["Authorization"] = f"Bearer {api_key}"

    def close(self):
        try:
            self._session.close()
        except Exception:
            pass

    # ---------- 同步 HTTP（线程池执行） ----------

    def _submit(self, steps: list, wait: int = 0, *, declare_mature: bool = False) -> dict:
        """提交 workflow。

        Args:
            steps: 完整的 `steps[]` 数组（单步 imageGen，或 生成→放大→转格式 三段链）。
            wait: `?wait=` 参数，0 表示提交即返回。
            declare_mature: 是否显式声明成熟内容。**默认 False = 不写该键**，
                让平台判级、blue 结算（v6.2 口径）；只有调用方明确要求时才写 true。

        Returns:
            服务端返回的 workflow dict。

        Raises:
            CloudGenError: HTTP >= 400 或服务端返回 insufficientBuzz 时。
        """
        body: dict = {"steps": steps}
        # 默认路径：不带 allowMatureContent（省略该键），nsfwLevel 该传照传。
        if declare_mature:
            body["allowMatureContent"] = True
        params = {"wait": wait} if wait else {}
        r = self._session.post(
            f"{ORCH_BASE}/v2/consumer/workflows",
            params=params,
            json=body,
            timeout=self.timeout,
        )
        try:
            data = r.json()
        except Exception:
            data = {"raw": r.text[:300]}
        if r.status_code == 400 and "insufficientBuzz" in str(data):
            # 只做错误映射：不预检余额、不阻止重试。
            raise CloudGenError(
                "服务端 400 insufficientBuzz：显式声明成熟内容需要 Yellow Buzz，当前不足。"
                "改用默认路径（不声明成熟内容）可继续出图——去掉声明后直接重试即可；"
                "本地不做余额预检，也不会拦下重试。"
            )
        if r.status_code >= 400:
            # 把服务端 `errors` 明细带出来：只给 title 的话永远只知道「validation errors」，
            # 定位不到是哪个字段（2026-11-23 实测踩过：sampleMethod 传 A1111 写法）。
            msg = data.get("title") or str(data)[:300]
            errs = data.get("errors")
            if errs:
                msg = f"{msg} {json.dumps(errs, ensure_ascii=False)[:400]}"
            raise CloudGenError(f"HTTP {r.status_code}: {msg}")
        return data

    def _poll(self, workflow_id: str, max_wait: int = 300, interval: float = 1.0) -> dict:
        t0 = time.time()
        last = ""
        while time.time() - t0 < max_wait:
            r = self._session.get(
                f"{ORCH_BASE}/v2/consumer/workflows/{workflow_id}",
                timeout=30,
            )
            if r.status_code >= 400:
                raise CloudGenError(
                    f"轮询失败 HTTP {r.status_code}: {r.text[:200]}（workflow {workflow_id}）"
                )
            try:
                data = r.json()
            except Exception:
                raise CloudGenError(f"轮询返回非 JSON（workflow {workflow_id}）")
            status = data.get("status")
            last = status or last
            if status in ("succeeded", "failed", "canceled", "expired"):
                return data
            time.sleep(interval)
        raise CloudGenError(
            f"轮询超时（{max_wait}s 内未完成，最后状态 {last or '未知'}），"
            f"workflow: {workflow_id}——任务可能仍在跑，可用该 id 查结果"
        )

    # ---------- 对外接口 ----------

    async def submit(
        self,
        *,
        ecosystem: str,
        model_urn: str,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        steps: int = 25,
        cfg_scale: float = 7.0,
        seed: int | None = None,
        quantity: int = 1,
        loras: dict[str, float] | None = None,
        sampler: str | None = None,
        schedule: str | None = None,
        overrides: dict | None = None,
        engine: str = "sdcpp",
        flux_model: str | None = None,
        wait: int = 0,
        declare_mature: bool = False,
        hires_chain: bool = False,
        hires_scale: float | None = None,
        hires_denoise: float | None = None,
        hires_steps: int | None = None,
    ) -> dict:
        """提交生图任务，返回 workflow 结果 dict。

        wait=0：提交即返回（不等结果），随后由 poll 按间隔轮询。
        declare_mature=False（默认）：请求体不写 allowMatureContent，blue 可结算。
        sampler/schedule：语义层参数，落到引擎的 `sampleMethod` / `schedule`。
        overrides：`params_override` 过滤后的底层覆盖（键已换成 `imageGen.input`
            字段名）；**最后写入**，同名键以它为准（名字就叫 override）。
        hires_chain：是否启用 hires 链。云端 `imageGen` 没有 hires 字段，但 `createVariant`
            就是 img2img：链路为「正常分辨率生成 → 插值放大 → 以放大图为 init 低 denoise 重绘」，
            与本地 Forge 的 hires fix 同构。启用时**强制 quantity=1**（`$ref` 只指 `images[0]`，
            多张会被静默丢掉）。**生成侧尺寸不压缩**——压了 SDXL 会崩结构（v7 的教训）。
        hires_scale / hires_denoise / hires_steps：链路三参数，None 时取模块默认；
            调用方应从配置读（这三个键在面板上可调，**必须真的生效**）。
        """
        # ── 云端生态支持校验（防 400 / 防执行失败白扣费） ──
        if ecosystem not in CLOUD_ECOSYSTEMS:
            raise CloudGenError(
                f"云端暂不支持 {ecosystem} 生态（支持: {', '.join(sorted(CLOUD_ECOSYSTEMS))}）。"
                f"Illustrious / Pony 已统一按 sdxl 提交（实测可跑通），若仍失败请用本地 Forge Neo。"
            )
        if loras:
            # LoRA 的 URN 生态段必须与底模生态一致（官方规则：base 必须匹配）
            for urn in loras:
                seg = urn.split(":")
                lora_eco = seg[2] if len(seg) > 2 else "?"
                if lora_eco != ecosystem:
                    raise CloudGenError(
                        f"LoRA 生态不匹配: LoRA 是 {lora_eco}，底模是 {ecosystem}。"
                        f"请换同生态的底模或 LoRA。"
                    )

        inp: dict = {
            "engine": engine,
            "operation": "createImage",
            "model": model_urn,
            "prompt": prompt,
            "negativePrompt": negative_prompt,
            "width": width,
            "height": height,
            "steps": steps,
            "cfgScale": cfg_scale,
            "quantity": quantity,
        }
        # ecosystem 只接受官方枚举 sd1/sdxl/anima/flux1/flux2。
        # Illustrious / Pony 已在 favorites.base_to_eco 里归一到 sdxl，
        # 因此这里只会拿到 sdxl/anima/sd1/flux1/flux2（+flux2 走独立分支）。
        if ecosystem in ("anima", "sdxl", "sd1"):
            inp["ecosystem"] = ecosystem
        elif ecosystem in ("flux1", "flux2"):
            inp["ecosystem"] = ecosystem
        if seed is not None:
            inp["seed"] = seed
        # 语义层 → 引擎枚举键（§4.2.5：`sampler` 是语义层，`sampleMethod` 是 sdcpp 枚举层）。
        # `params_override` 里也可能给 sampleMethod / schedule，它们同样是引擎枚举，
        # 必须过**同一道**归一——否则 override 能把归一结果顶回 A1111 原文，400 原样复现。
        # override 语义上优先，所以先取出来当输入，不让它绕过 normalize_sampler。
        ov = dict(overrides or {})
        # 空串要当「没给」：`is not None` 判不出 ""，会把合法的 sampler 顶成 None（静默丢参数）。
        def _clean(v):
            if v is None:
                return None
            return str(v).strip() or None

        ov_method = _clean(ov.pop("sampleMethod", None))
        ov_sched = _clean(ov.pop("schedule", None))
        method, sched, _ = normalize_sampler(
            ov_method if ov_method is not None else sampler,
            ov_sched if ov_sched is not None else schedule,
        )
        if method:
            inp["sampleMethod"] = method
        if sched:
            inp["schedule"] = sched
        if loras:
            if engine in DICT_LORA_ENGINES:
                inp["loras"] = loras
            else:
                inp["loras"] = [{"air": k, "strength": v} for k, v in loras.items()]
        if engine == "flux2":
            inp["model"] = flux_model or "klein"
            inp.pop("ecosystem", None)
            inp["modelVersion"] = "4b"
        # `params_override` 最后落：只认白名单目标键，值原样写入（§4.4.1 不擅自改值）。
        # 注意 `ov` 里已经摘掉了 sampleMethod / schedule（上面过了归一），这里只剩安全键。
        for key, value in ov.items():
            if key in _OVERRIDE_TARGETS:
                inp[key] = value

        # ── 组装 steps[] ──
        # 云端 `imageGen.input` 里没有 hires 字段（实测），但有 `createVariant`（= img2img）。
        # 三段链 = 「正常分辨率生成 → 插值放大 → 以放大图为 init 低 denoise 重绘」，
        # 与本地 Forge 的 hires fix 同构。**生成侧尺寸不压缩**，压了会崩结构（v7 的教训）。
        # 请求本身就超过重绘总像素上限时，链必然失败 → 直接退回单步。
        if hires_chain and width * height > HIRES_MAX_PIXELS:
            hires_chain = False
        if not hires_chain:
            steps: list = [{"$type": "imageGen", "input": inp}]
        else:
            _scale = HIRES_SCALE if hires_scale is None else float(hires_scale)
            _denoise = HIRES_DENOISE if hires_denoise is None else float(hires_denoise)
            _hsteps = HIRES_STEPS if hires_steps is None else int(hires_steps)
            tw, th = hires_target_size(width, height, _scale)
            # base 尺寸也吸附到 16 的倍数：这样 `up` 的 resize 不产生缩放（只转 PNG），
            # variant 与 init 图严格同尺寸，`convertImage` 那一步就没有像素插值损失。
            inp["width"] = int(round(width / 16)) * 16 or tw
            inp["height"] = int(round(height / 16)) * 16 or th
            # `$ref` 只指 images[0]：多张会被静默丢掉，所以链上强制单张。
            inp["quantity"] = 1
            variant_inp = dict(inp)
            # width/height **必须与 init 图（`up` 的输出）逐像素一致**，否则整步 failed 且照扣费
            # （实测差 4 像素就挂）。`hires_target_size` 已保证能精确预测 resize 的输出尺寸。
            # 也不能省略——省略后服务端会退回 1024×1024 默认值。
            variant_inp.update({
                "operation": "createVariant",
                "checkpointModel": model_urn,   # variant 走 `checkpointModel`，`model` 是 createImage 的别名
                "width": tw,
                "height": th,
                "steps": _hsteps,
                "strength": _denoise,
                # 直接出 JPEG，省掉最后一步 convertImage（2026-11-23 实测生效）
                "outputFormat": "jpeg",
            })
            steps = [
                {"$type": "imageGen", "name": "base", "input": inp},
                {"$type": "convertImage", "name": "up", "input": {
                    "image": {"$ref": "base", "path": "output.images[0].url"},
                    "transforms": [{"type": "resize", "targetWidth": tw}],
                    # 中间图用 PNG：用 JPEG 当 init 会把压缩伪影固化进重绘结果
                    "output": {"format": "png"},
                }},
                {"$type": "imageGen", "name": "hires", "input": dict(
                    variant_inp,
                    image={"$ref": "up", "path": "output.blob.url"},
                )},
            ]

        return await pool_run(self._submit, steps, wait, declare_mature=declare_mature)
    async def poll(self, workflow_id: str, max_wait: int = 300,
                   interval: float = 1.0) -> dict:
        """轮询 workflow 直到终态。默认 1 秒一次（跟手）。"""
        return await pool_run(self._poll, workflow_id, max_wait, interval)

    @staticmethod
    def _step_image(step: dict) -> dict | None:
        """从单个 step 取出一张图（blob 优先，其次 images[0]）。取不到返回 None。"""
        out = step.get("output") or {}
        blob = out.get("blob")
        if isinstance(blob, dict) and blob.get("available") is not False and (blob.get("url") or blob.get("id")):
            return {
                "id": blob.get("id"),
                "url": blob.get("url"),
                "width": blob.get("width"),
                "height": blob.get("height"),
                "nsfwLevel": blob.get("nsfwLevel"),
            }
        imgs = out.get("images") or []
        return imgs[0] if imgs and isinstance(imgs[0], dict) else None

    @staticmethod
    def _pick_final(workflow: dict) -> tuple[list[dict], str]:
        """挑出最终可交付的图，并告诉调用方这批图来自哪一级。

        **按步骤名认，不按 step 类型认。** 链上有两个 `convertImage`（`up` 是插值放大的中间图、
        `final` 才是成品），按类型从后往前扫会把 `up` 当成成品交出去 —— 用户会拿到一张
        「放大了但没重绘」的糊图，而且系统还声称它是成品（2026-11-23 红方实测抓到的 v8-F1）。

        Returns:
            `(images, src)`，`src` 取值：
            - `"final"`：`final` 的成品（JPEG，最好）
            - `"variant"`：`hires` 二次重绘的产物（已是 JPEG，`final` 缺省时的最优）
            - `"gen"`：回退到 `base` 的底图（**算降级**）
            - `"single"`：单步模式（无链、无步骤名）取到的图
            - `"none"`：什么都没有
            `up` **永远不可交付**（它只是插值放大的中间图）。
        """
        steps = workflow.get("steps") or []
        by_name = {st.get("name"): st for st in steps if st.get("name")}

        for name, src in (("final", "final"), ("hires", "variant")):
            st = by_name.get(name)
            if st and st.get("status") == "succeeded":
                img = OrchestrationClient._step_image(st)
                if img:
                    return [img], src

        # 单步模式（链没开）：只有一个 step 且没名字 → 交它的**全部**图（quantity 可能 >1）
        if len(steps) == 1 and not by_name:
            st = steps[0]
            if st.get("status") == "succeeded":
                imgs = (st.get("output") or {}).get("images") or []
                if imgs:
                    return list(imgs), "single"
                img = OrchestrationClient._step_image(st)
                if img:
                    return [img], "single"

        # 名字认不出来时的兜底：**只认「带 strength 的 imageGen」当 variant**。
        # `convertImage` 在匿名时无法区分是 `final` 还是中间图 `up`，一律不认 ——
        # 宁可回退底图，也不能把「放大了但没重绘」的中间图当成品交出去。
        for st in reversed(steps):
            if st.get("status") != "succeeded":
                continue
            typ = st.get("$type")
            if typ != "imageGen":
                continue
            if "strength" not in (st.get("input") or {}):
                continue
            img = OrchestrationClient._step_image(st)
            if img:
                return [img], "variant"

        # 最后才用底图（按名字，或唯一那个 imageGen）
        base = by_name.get("base")
        if base is None:
            gens = [st for st in steps if st.get("$type") == "imageGen"]
            base = gens[0] if len(gens) == 1 else None
        if base is not None and base.get("status") == "succeeded":
            img = OrchestrationClient._step_image(base)
            if img:
                return [img], "gen"

        # 退化路径（name 与 input 同时缺失）：多 step 时**只取最后一个成功的 imageGen**，
        # 否则会把底图和成品一起交出去（红方实测能返回 2 张）。
        if len(steps) == 1:
            return ((steps[0].get("output") or {}).get("images") or []), (
                "single" if (steps[0].get("output") or {}).get("images") else "none")

        gens = [st for st in steps if st.get("$type") == "imageGen" and st.get("status") == "succeeded"]
        if gens:
            img = OrchestrationClient._step_image(gens[-1])
            if img:
                return [img], "variant" if "strength" in (gens[-1].get("input") or {}) else "gen"
        return [], "none"

    @staticmethod
    def extract_images(workflow: dict) -> list[dict]:
        """从 workflow 结果提取出**最终**的图（取不到成品时回退底图）。"""
        return OrchestrationClient._pick_final(workflow)[0]

    @staticmethod
    def extract_cost(workflow: dict) -> tuple[int, str]:
        """提取扣费 (amount, accountType)，无则 (0, '')。

        三段链会**拆成多笔 debit**（实测 384×576 链 = 3 + 2），所以必须**求和**；
        早先「遇到第一笔就 return」的写法会少报（实测少报 2）。
        **失败会退款**（实测失败单 debit 13 / credit 6），所以这里算**净额** debit − credit，
        否则失败时会多报一倍。
        """
        debit = 0
        credit = 0
        account = ""
        for tx in (workflow.get("transactions") or {}).get("list") or []:
            kind = tx.get("type")
            if kind == "debit":
                debit += int(tx.get("amount") or 0)
                if not account:
                    account = tx.get("accountType") or ""
            elif kind == "credit":
                credit += int(tx.get("amount") or 0)
        return max(0, debit - credit), account

    @staticmethod
    def download(url: str, dest: Path) -> Path:
        """下载签名 URL。同步版，调用方用 to_thread 包。

        注：2026-11-23 实测该 URL 与 `GET /v2/consumer/blobs/{id}` 拿到的字节**完全一致**
        （67,561 B vs 67,561 B，1.00x），当前版本不返回预览缩略版。
        """
        dest.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(url, timeout=60, stream=True)
        if r.status_code >= 400:
            raise CloudGenError(f"下载失败 HTTP {r.status_code}")
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
        return dest

    @staticmethod
    def download_blob(blob_id: str, dest: Path, api_key: str) -> Path:
        """GetBlob 端点下载原图（实测 2026-10-17）。

        注：2026-11-23 复测签名 URL 与 GetBlob 字节一致（1.00x），本方法保留作冗余路径。
        """
        dest.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(
            f"{ORCH_BASE}/v2/consumer/blobs/{blob_id}",
            headers={"Authorization": f"Bearer {api_key}",
                     "Accept": "application/json",
                     "User-Agent": _HEADERS["User-Agent"]},
            timeout=60, stream=True,
        )
        if r.status_code >= 400:
            raise CloudGenError(f"GetBlob 失败 HTTP {r.status_code}")
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
        return dest

    @classmethod
    async def download_async(cls, img, dest: Path, api_key: str = "") -> Path:
        """异步下载：优先 GetBlob 原图，回退签名 URL。

        img: workflow images 元素（dict，含 id/url）或 url 字符串。
        """
        blob_id = None
        url = None
        if isinstance(img, dict):
            blob_id = img.get("id")
            url = img.get("url") or img.get("previewUrl")
        else:
            url = img
        if blob_id and api_key:
            try:
                return await pool_run(cls.download_blob, blob_id, dest, api_key)
            except Exception:
                pass  # 回退签名 URL
        if not url:
            raise CloudGenError("无可用图片地址")
        return await pool_run(cls.download, url, dest)

    async def generate(self, *, poll_interval: float = 2.0, poll_max_wait: int = 300,
                       notes: list[str] | None = None,
                       **kwargs) -> tuple[list[dict], int, str]:
        """提交并按配置间隔轮询直到完成。返回 (images, cost_buzz, account)。

        Args:
            notes: 可选的收集列表；降级 / 画质链被拒 / 尺寸不符时往里 append 一句可读说明。
                **不传时行为与改前逐字节一致**。
            kwargs: 透传给 `submit()`。

        Returns:
            `(images, cost_buzz, account)` —— 返回值个数不变，两处解包无需改动。

        Raises:
            CloudGenError: 整体 `status != succeeded`，或成功但一张图都取不到。

        降级语义（链模式）：
            - `hires` 二次重绘失败 → 交 `base` 底图，`notes` 说明（**不会**静默交中间图 `up`）
            - 整条链被服务端 400 拒 → **自动退回单步再提交一次**（只重试一次），`notes` 说明
        """
        chain_on = bool(kwargs.get("hires_chain"))
        try:
            wf = await self.submit(**kwargs)
        except CloudGenError as e:
            # `createVariant` 属于半文档化接口：一旦整份 body 被服务端拒（400），
            # 不能让「画质链」把云端画图整条打死 —— 退回单步再试一次。
            if chain_on and "HTTP 400" in str(e):
                if notes is not None:
                    notes.append("画质链被服务端拒绝，已退回单次采样")
                retry = dict(kwargs)
                retry["hires_chain"] = False
                wf = await self.submit(**retry)
                chain_on = False
            else:
                raise

        wf_id = wf.get("id")
        status = wf.get("status")
        if status not in ("succeeded", "failed", "canceled", "expired") and wf_id:
            wf = await self.poll(wf_id, max_wait=poll_max_wait, interval=poll_interval)

        if wf.get("status") != "succeeded":
            # 链上某步失败时，**前面已经成功的图还在**（实测 base 已 succeeded、只挂 hires），
            # 与其抛错让用户白花钱，不如把已有的图降级交付出去。
            salvaged, s_src = self._pick_final(wf)
            if chain_on and salvaged and s_src != "none":
                if notes is not None:
                    bad = next(
                        (s.get("name") or s.get("$type") for s in (wf.get("steps") or [])
                         if s.get("status") not in (None, "succeeded")),
                        "",
                    )
                    notes.append(
                        f"二次重绘失败{f'（{bad}）' if bad else ''}，"
                        f"已交付前面生成好的图（{salvaged[0].get('width')}×{salvaged[0].get('height')}）"
                    )
                cost, account = self.extract_cost(wf)
                return salvaged, cost, account
            raise CloudGenError(f"生成失败: {wf.get('status')} {str(wf)[:200]}")

        images, src = self._pick_final(wf)
        if not images:
            raise CloudGenError("生成成功但无图片输出")

        # 护栏：整套取图按步骤名认，而「服务端会回显 name」本身没有契约保证。
        # 名字被剥掉时要让人知道取图降级了，而不是静默按类型猜。
        if chain_on and notes is not None:
            names = {s.get("name") for s in (wf.get("steps") or [])}
            if "hires" not in names:
                notes.append("服务端未回显步骤名，取图已退回类型判定")

        degraded = chain_on and src == "gen"
        if notes is not None:
            if degraded:
                bad = next(
                    (s.get("name") or s.get("$type") for s in (wf.get("steps") or [])
                     if s.get("status") not in (None, "succeeded")),
                    "",
                )
                notes.append(f"二次重绘失败{f'（{bad}）' if bad else ''}，已回退原图")
            elif chain_on and src == "final":
                # 老四步形态（final 转格式步）才会走到；新三步链正常就是 variant
                pass

        # ── 分级 xxx 的内容：二次重绘会被平台降质 ──
        # 实测（2026-11-24 01:49 单）：同一 workflow 里 base 1232×1792 = 479 KB（清晰），
        # 而 createVariant 出来的同样尺寸只有 160 KB（整张糊）。所以 xxx 内容直接交 base 的图，
        # 别让「精修」把它磨糊。
        if chain_on and not degraded and images:
            lvl = str(images[0].get("nsfwLevel") or "").strip().lower()
            if lvl in ("xxx", "x"):
                by_name = {s.get("name"): s for s in (wf.get("steps") or []) if s.get("name")}
                base_st = by_name.get("base")
                base_img = self._step_image(base_st) if base_st else None
                if base_img and (base_img.get("width") or 0) >= (images[0].get("width") or 0) * 0.9:
                    images = [base_img]
                    degraded = False
                    if notes is not None:
                        notes.append("分级 xxx：二次重绘会被平台降质（实测 479KB→160KB），已改用首轮生成的图")

        # 先判降级、再判尺寸：降级时拿到的是底图，宽度必然小于目标，不该再报「尺寸不符」。
        if not degraded and chain_on:
            w = images[0].get("width") or 0
            h = images[0].get("height") or 0
            req_w = int(kwargs.get("width") or 1024)
            req_h = int(kwargs.get("height") or 1024)
            scale_used = float(kwargs.get("hires_scale") or HIRES_SCALE)
            tw, th = hires_target_size(req_w, req_h, scale_used)
            want = int(round(req_w * scale_used / 16)) * 16
            # 只有在「本来想放大、被上限吃掉了」时才提示；scale<=1.0 是设计上的同尺寸精修，不该报警。
            if notes is not None and want > tw:
                notes.append(
                    f"二次重绘有总像素上限（{HIRES_MAX_PIXELS / 1e6:.1f} MP），"
                    f"放大已从 {want} 收到 {tw}（实际输出 {w}×{h}）"
                )
            if w and w < req_w and notes is not None:
                notes.append(f"实际输出 {w}×{h}，比请求的 {req_w}×{req_h} 还小")

        cost, account = self.extract_cost(wf)
        return images, cost, account


def format_task_summary(
    *,
    sent: int,
    ckpt_name: str,
    lora_report: str,
    images: list[dict],
    cost: int,
    account: str,
    notes: str = "",
) -> str:
    """组一条给 LLM 的出图摘要（纯函数，含每张图的分级回显）。

    Args:
        sent: 已通过内部通道发出的张数。
        ckpt_name: 实际使用的底模名。
        lora_report: LoRA 摘要串（调用方已格式化）。
        images: `extract_images` 返回的图片列表，每项原样带 `nsfwLevel`。
        cost: 本次实际扣费数值。
        account: 扣费账户（blue/green/yellow，可能为空串）。
        notes: 可选补充行（底模兜底说明、`params_override` 被忽略的键等）。
            空串时输出与不加该参数时逐字相同。

    Returns:
        单行摘要：张数 + 分级回显 + 底模 + LoRA + 扣费 + 收尾提示。
        分级**只回显服务端返回的 nsfwLevel**，不做任何「保证 SFW / 保证 R」的承诺。
    """
    levels = [str((img or {}).get("nsfwLevel") or "未标注") for img in (images or [])]
    grade = ", ".join(levels) if levels else "未标注"
    head = (
        f"✅ 已生成并通过内部通道发送给用户（{sent} 张，分级：{grade}）。"
        f"底模 {ckpt_name} | LoRA {lora_report} | 消耗 {cost} {account or 'buzz'}。"
    )
    extra = str(notes or "").strip()
    if extra:
        head += f"\n{extra}"
    return head + "请直接用角色口吻回应用户，无需复述参数。"
