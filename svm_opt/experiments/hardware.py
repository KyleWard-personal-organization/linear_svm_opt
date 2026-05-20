from __future__ import annotations

import json
import os
import platform
from pathlib import Path


def collect_hardware_info():
    memory_gb = None
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            memory_gb = pages * page_size / (1024**3)
        except (OSError, ValueError):
            memory_gb = None

    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "memory_gb": memory_gb,
    }


def save_hardware_info(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "hardware.json"
    with path.open("w") as handle:
        json.dump(collect_hardware_info(), handle, indent=2)
    return path
