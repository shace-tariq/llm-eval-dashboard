"""Tiny .env loader (KEY=value lines), so the project needs no extra dependency."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_env(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if v.strip():  # an empty value must not blank out a real environment variable
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
