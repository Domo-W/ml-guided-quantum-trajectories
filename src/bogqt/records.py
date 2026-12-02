"""Run metadata and JSON records saved beside every result."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import psutil

_TRACKED_PACKAGES = (
    "numpy",
    "scipy",
    "scikit-learn",
    "qutip",
    "matplotlib",
    "pandas",
    "pyyaml",
    "tqdm",
    "psutil",
    "torch",
    "pytest",
    "ruff",
    "bogqt",
)


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (complex, np.complexfloating)):
        return {"real": float(value.real), "imag": float(value.imag)}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def save_json(path: str | Path, payload: Any) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(to_jsonable(payload), indent=2), encoding="utf-8")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in _TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def _git_metadata() -> dict[str, str | bool | None]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return {"commit": None, "dirty": None}
    if commit.returncode != 0:
        return {"commit": None, "dirty": None}
    return {
        "commit": commit.stdout.strip() or None,
        "dirty": bool(status.stdout.strip()),
    }


def _torch_metadata() -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"available": False}
    cuda_available = bool(torch.cuda.is_available())
    info: dict[str, Any] = {
        "available": True,
        "version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "cpu_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
    }
    if cuda_available:
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()
    return info


def collect_environment() -> dict[str, Any]:
    memory = psutil.virtual_memory()
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": psutil.cpu_count(logical=True),
        "cpu_physical": psutil.cpu_count(logical=False),
        "ram_bytes": int(memory.total),
        "packages": _package_versions(),
        "torch": _torch_metadata(),
        "git": _git_metadata(),
    }


def complex_smoke(device: str = "cpu") -> dict[str, Any]:
    """Small complex matmul used to check the selected device before any study run."""
    import torch

    resolved = torch.device(device)
    left = torch.tensor([[1 + 1j, 0], [0, 1 - 1j]], dtype=torch.complex128, device=resolved)
    right = torch.tensor([[1j, 0], [0, -1j]], dtype=torch.complex128, device=resolved)
    product = left @ right
    expected = torch.tensor([[-1 + 1j, 0], [0, -1 - 1j]], dtype=torch.complex128)
    actual = product.detach().cpu()
    return {
        "device": str(resolved),
        "matches_expected": bool(torch.allclose(actual, expected)),
        "result": actual.numpy().tolist(),
    }


def memory_snapshot(device: str | torch_device = "cpu") -> dict[str, int | None]:
    import torch

    resolved = torch.device(device)
    rss = int(psutil.Process().memory_info().rss)
    allocated = None
    reserved = None
    if resolved.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(resolved)
        allocated = int(torch.cuda.max_memory_allocated(resolved))
        reserved = int(torch.cuda.max_memory_reserved(resolved))
    return {
        "rss_bytes": rss,
        "gpu_max_allocated_bytes": allocated,
        "gpu_max_reserved_bytes": reserved,
    }


def reset_peak_memory(device: str | torch_device = "cpu") -> None:
    import torch

    resolved = torch.device(device)
    if resolved.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(resolved)


# A loose alias so annotations stay valid if torch was not imported yet.
torch_device = Any
