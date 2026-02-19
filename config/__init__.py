from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# Auto-load .env from project root
load_dotenv(Path(__file__).parent.parent / ".env")


_CONFIG_CACHE: dict[str, Any] | None = None


def _resolve_env_vars(value: Any) -> Any:
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        env_key = value[2:-1]
        resolved = os.environ.get(env_key, "")
        if not resolved:
            raise EnvironmentError(
                f"Environment variable {env_key} is not set. "
                f"Please export it before running."
            )
        return resolved
    if isinstance(value, dict):
        return {k: _resolve_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_env_vars(v) for v in value]
    return value


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None:
        return _CONFIG_CACHE

    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    else:
        config_path = Path(config_path)

    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)

    _CONFIG_CACHE = _resolve_env_vars(raw)
    return _CONFIG_CACHE


def get_config(key: str, default: Any = None) -> Any:
    cfg = load_config()
    keys = key.split(".")
    current = cfg
    for k in keys:
        if isinstance(current, dict) and k in current:
            current = current[k]
        else:
            return default
    return current
