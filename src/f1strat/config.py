"""Configuration loading.

The config is a plain nested dict loaded from YAML. ``load_config`` merges an
optional user file over ``configs/default.yaml`` and then applies dotted
overrides such as ``{"race.year": 2023, "agent.provider": "anthropic"}``.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def _deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, val in extra.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            node[k] = {}
        node = node[k]
    node[keys[-1]] = value


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict:
    """Load the default config, merge ``path`` over it, then apply dotted overrides."""
    with open(DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    if path is not None:
        with open(path) as f:
            cfg = _deep_merge(cfg, yaml.safe_load(f) or {})
    for dotted, value in (overrides or {}).items():
        if value is not None:
            _set_dotted(cfg, dotted, value)
    return cfg


def parse_override(text: str) -> tuple[str, Any]:
    """Parse ``key.path=value`` from the CLI; the value is YAML-decoded (so 3 -> int, true -> bool)."""
    if "=" not in text:
        raise ValueError(f"override must look like key.path=value, got {text!r}")
    key, raw = text.split("=", 1)
    return key.strip(), yaml.safe_load(raw)
