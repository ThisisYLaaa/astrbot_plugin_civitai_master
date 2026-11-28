"""插件专用线程池与公共基础设施桥接。

转发自 `AutoCivitai/civ_shared.py`，保持与 `astrbot_plugin_sd_webui` 完全一致的
`pool_run` / `pool_stats` / `resolve_autocivitai_dir` / `ensure_civitai_api` 接口。
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path


def resolve_autocivitai_dir() -> Path:
    if os.environ.get("AUTOCIVITAI_DIR", "").strip():
        return Path(os.environ["AUTOCIVITAI_DIR"].strip())
    cand = Path(__file__).resolve().parents[3] / "AutoCivitai"
    if cand.is_dir():
        return cand
    return Path.home() / "AutoCivitai"


def ensure_civ_shared():
    d = resolve_autocivitai_dir()
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    import civ_shared
    # 同 sd_webui：civ_shared 在插件热重载边界之外，强制刷新才吃得到最新改动
    return importlib.reload(civ_shared)


_shared = ensure_civ_shared()
pool_run = _shared.pool_run
pool_stats = _shared.pool_stats
ensure_civitai_api = _shared.ensure_civitai_api
to_thread = pool_run  # 内部旧调用兼容别名
