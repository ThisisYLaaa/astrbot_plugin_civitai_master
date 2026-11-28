"""推荐参数解析（`model_params.py`）：把 Civitai 的 HTML 说明与示例图 meta 读成可传参数。

口径（方案 §4.4.1）：
- 优先级：版本 description → 模型 description → `images[].meta` 众数 → `default_*`（只在
  width/height/steps/cfg 四项兜底）→ 省略该键（**省略不等于猜值**）。
- 区间值不擅自选：`Steps: 20-30` → 返回原文区间、标记 `source=description_range`，
  建议值留空，由 `default_*` 兜底（U3 已定稿）。
- `clip_skip` 只解析展示，云端不提交。
"""
from __future__ import annotations

import json
import re
from typing import Any

import requests

from .civitai_client import RED_API_V1
from .netpool import pool_run

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"
)

_RE_STEPS = re.compile(r"Steps:\s*(\d+)(?:\s*[-–~]\s*(\d+))?", re.I)
_RE_CFG = re.compile(r"CFG(?:\s*scale)?:\s*([\d.]+)(?:\s*[-–~]\s*([\d.]+))?", re.I)
_RE_SAMPLER = re.compile(r"Sampler:\s*([^\n<]+)", re.I)
_RE_SCHEDULE = re.compile(r"Schedule:\s*([^\n<]+)", re.I)
_RE_CLIP_SKIP = re.compile(r"clip\s*skip\s*[:=]?\s*(\d+)", re.I)
_RE_SIZE = re.compile(r"(\d{3,4})\s*[x×]\s*(\d{3,4})", re.I)
_RE_NEGATIVE = re.compile(r"Negative prompt:\s*([^\n<]+)", re.I)


def html_to_text(raw: str) -> str:
    """HTML → 纯文本；优先复用 AutoCivitai 的同名实现。

    Args:
        raw: HTML fragment from a Civitai description.

    Returns:
        Plain text (empty string for empty input).
    """
    if not raw:
        return ""
    try:
        from .netpool import ensure_civitai_api
        fn = getattr(ensure_civitai_api(), "_html_to_text", None)
        if callable(fn):
            return fn(raw)
    except Exception:
        pass
    import html as _html
    text = re.sub(r"<br\s*/?>", "\n", raw)
    text = re.sub(r"</(p|div|h\d|li|ul|ol)>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = _html.unescape(text)
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join([ln for ln in lines if ln])[:20000]


def _range_or_value(match: re.Match, cast) -> tuple[Any, str]:
    """Turn a 1-or-2-group regex match into (value, raw fragment).

    Args:
        match: Regex match with one value and an optional upper bound.
        cast: int or float conversion.

    Returns:
        (concrete value or None, raw text). A range yields (None, "20-30").
    """
    if match.group(2):
        return None, match.group(0).strip()
    try:
        return cast(match.group(1)), match.group(0).strip()
    except (TypeError, ValueError):
        return None, match.group(0).strip()


def _meta_mode(images: list[dict], key: str) -> Any:
    """Mode (most common value) of one meta key across example images.

    Args:
        images: `modelVersions[i].images` list.
        key: Meta key to aggregate.

    Returns:
        The most common non-empty value, or None.
    """
    tally: dict[str, int] = {}
    for img in images or []:
        meta = (img or {}).get("meta") or {}
        value = meta.get(key)
        if value in (None, ""):
            continue
        token = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value).strip()
        if token:
            tally[token] = tally.get(token, 0) + 1
    if not tally:
        return None
    best = sorted(tally.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    try:
        return json.loads(best)
    except Exception:
        return best


def parse_recommended_params(
    *,
    description: str = "",
    images: list[dict] | None = None,
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Parse recommended generation parameters for one model version.

    Args:
        description: Version/model description HTML (already concatenated by caller).
        images: `modelVersions[i].images`, used as a fallback source of meta.
        defaults: Plugin `default_*` config (only width/height/steps/cfg are used).

    Returns:
        Dict with `steps`, `cfg_scale`, `sampler`, `schedule`, `width`, `height`,
        `clip_skip`, `negative_prompt`, `source`, `raw_excerpt` and `notes`.
        Values that could not be resolved are None (caller omits those keys).
    """
    defaults = defaults or {}
    text = html_to_text(description)
    out: dict[str, Any] = {
        "steps": None,
        "cfg_scale": None,
        "sampler": None,
        "schedule": None,
        "width": None,
        "height": None,
        "clip_skip": None,
        "negative_prompt": None,
        "source": "none",
        "raw_excerpt": "",
        "notes": [],
    }
    excerpt: list[str] = []

    m = _RE_STEPS.search(text)
    if m:
        out["steps"], raw = _range_or_value(m, int)
        excerpt.append(raw)
        if out["steps"] is None:
            out["notes"].append(f"步数只给了区间（{raw}），按 U3 不擅自取值，用默认步数")
    m = _RE_CFG.search(text)
    if m:
        out["cfg_scale"], raw = _range_or_value(m, float)
        excerpt.append(raw)
        if out["cfg_scale"] is None:
            out["notes"].append(f"CFG 只给了区间（{raw}），按 U3 不擅自取值，用默认 CFG")
    m = _RE_SAMPLER.search(text)
    if m:
        out["sampler"] = m.group(1).strip()
        excerpt.append(m.group(0).strip())
    m = _RE_SCHEDULE.search(text)
    if m:
        out["schedule"] = m.group(1).strip()
        excerpt.append(m.group(0).strip())
    m = _RE_CLIP_SKIP.search(text)
    if m:
        out["clip_skip"] = int(m.group(1))
        out["notes"].append("clip_skip 仅供参考（本地 Forge 用），云端不提交")
    m = _RE_SIZE.search(text)
    if m:
        out["width"], out["height"] = int(m.group(1)), int(m.group(2))
        excerpt.append(m.group(0).strip())
    m = _RE_NEGATIVE.search(text)
    if m:
        out["negative_prompt"] = m.group(1).strip()
        excerpt.append(m.group(0).strip()[:120])

    if excerpt:
        out["source"] = "description_range" if any("区间" in n for n in out["notes"]) else "description"
        out["raw_excerpt"] = " | ".join(excerpt)[:400]

    # 说明里没读到的，退到示例图 meta（标注非官方推荐）
    if out["steps"] is None or out["cfg_scale"] is None or out["sampler"] is None:
        meta_steps = _meta_mode(images or [], "steps")
        meta_cfg = _meta_mode(images or [], "cfgScale") or _meta_mode(images or [], "cfg_scale")
        meta_sampler = _meta_mode(images or [], "sampler") or _meta_mode(images or [], "Sampler")
        meta_schedule = _meta_mode(images or [], "schedule")
        meta_size = _meta_mode(images or [], "Size") or _meta_mode(images or [], "size")
        meta_neg = _meta_mode(images or [], "negativePrompt")
        filled = False
        if out["steps"] is None and meta_steps not in (None, ""):
            try:
                out["steps"] = int(meta_steps)
                filled = True
            except (TypeError, ValueError):
                pass
        if out["cfg_scale"] is None and meta_cfg not in (None, ""):
            try:
                out["cfg_scale"] = float(meta_cfg)
                filled = True
            except (TypeError, ValueError):
                pass
        if out["sampler"] is None and meta_sampler:
            out["sampler"] = str(meta_sampler).strip()
            filled = True
        if out["schedule"] is None and meta_schedule:
            out["schedule"] = str(meta_schedule).strip()
            filled = True
        if (out["width"] is None or out["height"] is None) and meta_size:
            size_match = _RE_SIZE.search(str(meta_size))
            if size_match:
                out["width"], out["height"] = int(size_match.group(1)), int(size_match.group(2))
                filled = True
        if out["negative_prompt"] is None and meta_neg:
            out["negative_prompt"] = str(meta_neg).strip()[:400]
            filled = True
        if filled:
            out["source"] = "images_meta"
            out["notes"].append("示例图参数，非官方推荐")

    # 最后才用 default_*（只覆盖 width/height/steps/cfg 四项）
    for key, cfg_key, cast in (
        ("width", "default_width", int),
        ("height", "default_height", int),
        ("steps", "default_steps", int),
        ("cfg_scale", "default_cfg", float),
    ):
        if out[key] is None and defaults.get(cfg_key) not in (None, ""):
            try:
                out[key] = cast(defaults[cfg_key])
                if out["source"] == "none":
                    out["source"] = "default_config"
            except (TypeError, ValueError):
                pass

    out["applied"] = {
        key: out[key]
        for key in ("steps", "cfg_scale", "sampler", "schedule", "width", "height", "negative_prompt")
        if out[key] not in (None, "")
    }
    return out


def _version_detail_sync(version_id: int, timeout: float) -> dict[str, Any]:
    """Blocking `GET /api/v1/model-versions/{id}`.

    Args:
        version_id: Civitai model-version id.
        timeout: Request timeout in seconds.

    Returns:
        Parsed JSON object, or `{}` on any failure.
    """
    try:
        resp = requests.get(
            f"{RED_API_V1}/model-versions/{int(version_id)}",
            headers={"User-Agent": _UA, "Accept": "application/json"},
            timeout=timeout,
        )
        if resp.status_code >= 400:
            return {}
        data = resp.json()
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


async def fetch_version_detail(version_id: int, *, timeout: float = 30.0) -> dict[str, Any]:
    """Fetch one model-version detail (anonymous endpoint, read-only).

    Args:
        version_id: Civitai model-version id.
        timeout: Request timeout in seconds.

    Returns:
        Version payload (`baseModel`, `trainedWords`, `air`, `images`, ...) or `{}`.
    """
    try:
        return await pool_run(_version_detail_sync, int(version_id), float(timeout))
    except Exception:
        return {}
