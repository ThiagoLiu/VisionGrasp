"""配置加载：读 config/system.yaml，再用 config/local.yaml（如果有）覆盖同名项。

用法::
    from app.config import cfg, ROOT
    cfg["robot"]["host"]
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent     # 项目根目录
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
RESOURCE_DIR = ROOT / "resources"


def _merge(base: dict, override: dict) -> dict:
    """递归合并字典：override 里有的项覆盖 base。"""
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load() -> dict:
    with open(CONFIG_DIR / "system.yaml", encoding="utf-8") as f:
        conf = yaml.safe_load(f) or {}
    local = CONFIG_DIR / "local.yaml"
    if local.exists():
        with open(local, encoding="utf-8") as f:
            _merge(conf, yaml.safe_load(f) or {})
    return conf


def save_local(changes: dict) -> None:
    """把界面上修改的设置写进 local.yaml（只保存改动的部分）。"""
    local = CONFIG_DIR / "local.yaml"
    current = {}
    if local.exists():
        with open(local, encoding="utf-8") as f:
            current = yaml.safe_load(f) or {}
    _merge(current, changes)
    with open(local, "w", encoding="utf-8") as f:
        yaml.safe_dump(current, f, allow_unicode=True, sort_keys=False)
    _merge(cfg, changes)


cfg: dict = load()
