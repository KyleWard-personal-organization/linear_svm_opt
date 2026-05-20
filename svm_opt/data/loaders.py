from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np


@dataclass
class DatasetBundle:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    cache_path: Path
    metadata: Dict[str, Any] = field(default_factory=dict)


def load_dataset(
    dataset_name: str,
    data_dir: Union[str, Path] = "data_cache",
    force_refresh: bool = False,
    config: Optional[Dict[str, Any]] = None,
    quiet: bool = False,
) -> DatasetBundle:
    from . import get_dataset

    loader = get_dataset(dataset_name)
    return loader(
        data_dir=Path(data_dir),
        force_refresh=force_refresh,
        config=config or {},
        quiet=quiet,
    )
