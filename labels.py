"""Label names and per-label volumes, independent of any segmentation model."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd


def parse_lut(text: str) -> dict[int, str]:
    """A FreeSurfer colour table (``id name R G B A`` per line) as id -> name."""
    names: dict[int, str] = {}
    for line in text.splitlines():
        fields = line.split("#", 1)[0].split()
        if len(fields) >= 2 and fields[0].isdigit():
            names[int(fields[0])] = fields[1]
    return names


def read_lut(home: Path) -> dict[int, str]:
    path = home / "FreeSurferColorLUT.txt"
    return parse_lut(path.read_text()) if path.is_file() else {}


def parse_names(entries: Iterable[str] | None) -> dict[int, str]:
    """``["1=NETC", "2=SNFH"]`` as {1: "NETC", 2: "SNFH"}."""
    names: dict[int, str] = {}
    for entry in entries or ():
        value, sep, name = entry.partition("=")
        if not sep or not value.strip().lstrip("-").isdigit() or not name.strip():
            raise ValueError(f"Label name {entry!r} is not 'value=name'")
        names[int(value)] = name.strip()
    return names


def label_volumes(labels: np.ndarray, voxel_mm3: float, names: Mapping[int, str]) -> pd.DataFrame:
    """Voxels, mm³ and mL per non-zero label (FSL's ``fslstats -V``, per label)."""
    if not np.issubdtype(labels.dtype, np.integer):
        if not np.array_equal(labels, np.round(labels)):
            raise ValueError("The labels are not whole numbers")
        labels = labels.astype(np.int64)
    values, counts = np.unique(labels[labels != 0], return_counts=True)
    volume = counts * voxel_mm3
    return pd.DataFrame(
        {
            "label": values.astype(np.int64),
            "name": [names.get(int(v), f"label {int(v)}") for v in values],
            "voxels": counts.astype(np.int64),
            "volume_mm3": volume.astype(np.float64),
            "volume_ml": (volume / 1000.0).astype(np.float64),
        }
    )
