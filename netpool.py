"""插件专用线程池与公共基础设施桥接。

转发自 `AutoCivitai/civ_shared.py`，保持与 `astrbot_plugin_sd_webui` 完全一致的
`pool_run` / `pool_stats` / `resolve_autocivitai_dir` / `ensure_civitai_api` 接口。

`civ_shared.py` / `civitai_api.py` 自带一份快照在 `vendor/`：外部 `AutoCivitai`
（`AUTOCIVITAI_DIR` 或自动探测）里确实有这模块时优先用它，找不到时退回仓库内
快照 —— 单独安装本插件也能加载，不再强依赖外部目录。
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path


def resolve_autocivitai_dir() -> Path:
    """外部 AutoCivitai 目录（找不到就返回最可能的位置，不保证存在）。"""
    if os.environ.get("AUTOCIVITAI_DIR", "").strip():
        return Path(os.environ["AUTOCIVITAI_DIR"].strip())
    candidates: list[Path] = []
    try:
        from astrbot.core.utils.astrbot_path import get_astrbot_data_path

        data_path = Path(get_astrbot_data_path())
        candidates.append(data_path / "AutoCivitai")
        # AstrBot 环境根目录下的 AutoCivitai：<env_root>/AutoCivitai
        candidates.append(data_path.parent / "AutoCivitai")
        candidates.append(data_path.parent.parent / "AutoCivitai")
    except Exception:
        pass
    here = Path(__file__).resolve().parent
    candidates.extend(
        [
            here.parents[3] / "AutoCivitai",
            here.parents[2] / "AutoCivitai",
            Path.home() / "AutoCivitai",
            Path.home() / "AstrBot" / "AutoCivitai",
        ]
    )
    for c in candidates:
        try:
            if c.is_dir():
                return c
        except Exception:
            continue
    return Path.home() / "AutoCivitai"


def resolve_civ_shared_dir() -> Path:
    """`civ_shared.py` / `civitai_api.py` 所在目录。

    外部 AutoCivitai 里确实有这个模块时优先用它，否则退回插件自带的 `vendor/`。
    """
    ext = resolve_autocivitai_dir()
    try:
        if (ext / "civ_shared.py").is_file():
            return ext
    except Exception:
        pass
    vendored = Path(__file__).resolve().parent / "vendor"
    if (vendored / "civ_shared.py").is_file():
        return vendored
    return ext


def ensure_civ_shared():
    d = resolve_civ_shared_dir()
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
