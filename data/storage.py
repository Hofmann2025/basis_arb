from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import get_config


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _base_dir() -> Path:
    return Path(get_config("storage.data_dir", "data/store"))


def save_parquet(df: pd.DataFrame, category: str, filename: str) -> Path:
    directory = _ensure_dir(_base_dir() / category)
    filepath = directory / f"{filename}.parquet"
    df.to_parquet(filepath, index=True)
    return filepath


def load_parquet(category: str, filename: str) -> pd.DataFrame | None:
    filepath = _base_dir() / category / f"{filename}.parquet"
    if not filepath.exists():
        return None
    return pd.read_parquet(filepath)


def parquet_exists(category: str, filename: str) -> bool:
    filepath = _base_dir() / category / f"{filename}.parquet"
    return filepath.exists()


def get_latest_date(category: str, filename: str, date_col: str = "timestamp") -> pd.Timestamp | None:
    df = load_parquet(category, filename)
    if df is None or df.empty:
        return None
    if date_col in df.columns:
        return pd.Timestamp(df[date_col].max())
    if isinstance(df.index, pd.DatetimeIndex):
        return pd.Timestamp(df.index.max())
    return None


def list_parquet_files(category: str) -> list[str]:
    directory = _base_dir() / category
    if not directory.exists():
        return []
    return [f.stem for f in directory.glob("*.parquet")]
