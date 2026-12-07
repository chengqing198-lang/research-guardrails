"""Validated tabular inputs and bounded-memory great-circle calculations."""

from pathlib import Path

import numpy as np
import pandas as pd

from ._io import AuditInputError

EARTH_RADIUS_KM = 6371.0088


def read_table(path, *, text_columns=()):
    path = Path(path)
    try:
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path, dtype={column: "string" for column in text_columns})
        if path.suffix.lower() in {".parquet", ".pq"}:
            return pd.read_parquet(path)
    except ImportError as exc:
        raise AuditInputError("Parquet requires an installed pandas Parquet engine") from exc
    except (ValueError, TypeError) as exc:
        raise AuditInputError(f"cannot read {path}: {exc}") from exc
    raise AuditInputError(f"unsupported table format: {path.suffix}")


def column(frame, name):
    if name not in frame.columns:
        raise AuditInputError(f"missing column: {name}")
    values = frame[name]
    if not isinstance(values, pd.Series):
        raise AuditInputError(f"column name is ambiguous: {name}")
    if values.isna().any():
        raise AuditInputError(f"column contains missing values: {name}")
    return values


def complete_rows(data, names, *, text_columns=()):
    """Select complete cases for one check, preserving literal CSV identifiers."""
    frame = data if isinstance(data, pd.DataFrame) else read_table(data, text_columns=text_columns)
    names = list(dict.fromkeys(name for name in names if name is not None))
    for name in names:
        if name not in frame or not isinstance(frame[name], pd.Series):
            raise AuditInputError(f"missing or ambiguous column: {name}")
    selected = frame[names].dropna().reset_index(drop=True)
    if selected.empty:
        raise AuditInputError("no complete rows for the requested check")
    return selected


def proportion(name, value):
    value = finite_minimum(name, value)
    if value > 1:
        raise AuditInputError(f"{name} must be in [0, 1]")
    return value


def count_limit(name, value, minimum=0):
    if not isinstance(value, (int, np.integer)) or value < minimum:
        raise AuditInputError(f"{name} must be an integer >= {minimum}")
    return int(value)


def numeric_column(frame, name):
    values = pd.to_numeric(column(frame, name), errors="coerce")
    if np.iscomplexobj(values):
        raise AuditInputError(f"column must contain real numbers: {name}")
    values = values.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise AuditInputError(f"column must contain finite numbers: {name}")
    return values


def coordinates(frame, lat_col, lon_col):
    lat = numeric_column(frame, lat_col)
    lon = numeric_column(frame, lon_col)
    if np.any(np.abs(lat) > 90) or np.any(np.abs(lon) > 180):
        raise AuditInputError("latitude must be in [-90, 90] and longitude in [-180, 180]")
    lon = np.where(lon == 180, -180, lon)
    lon = np.where(np.abs(lat) == 90, 0, lon)
    return np.deg2rad(np.column_stack((lat, lon)))


def haversine_matrix(first, second):
    lat1, lon1 = first.T
    lat2, lon2 = second.T
    half_lat = (lat2[None, :] - lat1[:, None]) / 2
    delta_lon = lon2[None, :] - lon1[:, None]
    half_lon = np.where(np.abs(delta_lon) > np.pi,
                        delta_lon - np.copysign(2 * np.pi, delta_lon), delta_lon) / 2
    hav = np.sin(half_lat) ** 2 + np.cos(lat1[:, None]) * np.cos(lat2[None, :]) * np.sin(half_lon) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(hav, 0, 1)))


def chunk_size(value):
    if not isinstance(value, int) or not 1 <= value <= 4096:
        raise AuditInputError("chunk size must be an integer from 1 to 4096")
    return value


def finite_minimum(name, value, minimum=0, *, inclusive=True):
    if not np.isfinite(value) or value < minimum or (value == minimum and not inclusive):
        operator = ">=" if inclusive else ">"
        raise AuditInputError(f"{name} must be finite and {operator} {minimum}")
    return float(value)
