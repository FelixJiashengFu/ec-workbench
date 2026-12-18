"""Pure-stdlib system probes, path/SVG helpers, and thread-safe TTL cache.

Extracted from ``app/server.py`` so these utilities can be tested and reused
without importing heavy ML or web-framework dependencies.
"""

from __future__ import annotations

import ctypes
import html
import os
import platform
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

IS_WINDOWS = platform.system() == "Windows"
IS_MACOS = platform.system() == "Darwin"
IS_LINUX = platform.system() == "Linux"


def env_positive_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return val if val >= 1 else default
    except ValueError:
        return default


def to_wsl_path(win_path: Path) -> str:
    resolved = win_path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    rest = resolved.as_posix().split(":", 1)[1]
    return f"/mnt/{drive}{rest}"


def safe_filename(name: str, default: str = "zao_output") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.\-\u4e00-\u9fff]+", "_", name.strip()).strip("_.")
    return cleaned or default


def get_ram_info_windows() -> dict[str, float]:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    return {
        "total_gb": round(stat.ullTotalPhys / (1024 ** 3), 2),
        "avail_gb": round(stat.ullAvailPhys / (1024 ** 3), 2),
        "used_percent": float(stat.dwMemoryLoad),
    }


def get_ram_info_macos() -> dict[str, float]:
    page_size = os.sysconf("SC_PAGE_SIZE")
    total_bytes = os.sysconf("SC_PHYS_PAGES") * page_size
    free_pages = 0
    try:
        out = subprocess.check_output(["vm_stat"], text=True, timeout=3)
        stats = {}
        for line in out.splitlines():
            if ":" not in line:
                continue
            key, _, val = line.partition(":")
            stats[key.strip()] = val.strip().rstrip(".")
        free_pages = int(stats.get("Pages free", "0") or 0) + int(stats.get("Pages inactive", "0") or 0)
    except Exception:
        pass
    avail_bytes = free_pages * page_size
    total_gb = total_bytes / (1024 ** 3)
    avail_gb = avail_bytes / (1024 ** 3)
    used_percent = 100.0 * (1 - avail_gb / total_gb) if total_gb else 0.0
    return {
        "total_gb": round(total_gb, 2),
        "avail_gb": round(avail_gb, 2),
        "used_percent": round(used_percent, 1),
    }


def get_ram_info_linux() -> dict[str, float]:
    info = {}
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                key, _, val = line.partition(":")
                info[key.strip()] = int(val.strip().split()[0])  # kB
    except Exception:
        pass
    total_kb = info.get("MemTotal", 0)
    avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
    total_gb = total_kb / (1024 ** 2)
    avail_gb = avail_kb / (1024 ** 2)
    used_percent = 100.0 * (1 - avail_gb / total_gb) if total_gb else 0.0
    return {
        "total_gb": round(total_gb, 2),
        "avail_gb": round(avail_gb, 2),
        "used_percent": round(used_percent, 1),
    }


class TTLCache:
    """Thread-safe in-memory TTL cache for expensive system probes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[Any, tuple[float, Any]] = {}

    def get_or_set(self, key: Any, ttl_sec: float, loader, *, force: bool = False):
        now = time.monotonic()
        if not force:
            with self._lock:
                entry = self._entries.get(key)
                if entry is not None and (now - entry[0]) < ttl_sec:
                    return entry[1]
        value = loader()
        with self._lock:
            self._entries[key] = (time.monotonic(), value)
        return value

    def invalidate(self, key: Any = None) -> None:
        with self._lock:
            if key is None:
                self._entries.clear()
            else:
                self._entries.pop(key, None)

    def invalidate_prefix(self, prefix: str) -> None:
        with self._lock:
            to_drop = [k for k in self._entries if isinstance(k, tuple) and k and k[0] == prefix]
            for k in to_drop:
                self._entries.pop(k, None)


_SVG_OPEN_RE = re.compile(r"<svg\b[^>]*>", re.IGNORECASE)
_SVG_LEADING_TITLE_RE = re.compile(r"\s*<title>.*?</title>", re.IGNORECASE | re.DOTALL)


def annotate_svg_label(svg_text: str, label: str | None = None) -> str:
    """Inject accessible role, aria-label, and <title> onto the root <svg> element."""
    if not svg_text or not label or not label.strip():
        return svg_text
    escaped = html.escape(label.strip(), quote=True)
    match = _SVG_OPEN_RE.search(svg_text)
    if not match:
        return svg_text
    open_tag = match.group(0)
    open_tag = re.sub(r'\s+(?:role|aria-label)\s*=\s*"[^"]*"', "", open_tag, flags=re.IGNORECASE)
    open_tag = open_tag[:-1] + f' role="img" aria-label="{escaped}">'
    rest = _SVG_LEADING_TITLE_RE.sub("", svg_text[match.end():], count=1)
    return f"{svg_text[:match.start()]}{open_tag}<title>{escaped}</title>{rest}"
