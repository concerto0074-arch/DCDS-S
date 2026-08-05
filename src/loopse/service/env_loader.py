"""Small environment loader for local development secrets."""

import os
from pathlib import Path


def load_project_env(project_root: str | Path | None = None) -> None:
    root = Path(project_root) if project_root is not None else Path.cwd()
    env_path = root / "env"
    if not env_path.exists() or not env_path.is_file():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value:
            os.environ[key] = value
