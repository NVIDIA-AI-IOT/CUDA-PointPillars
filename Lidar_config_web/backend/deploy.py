"""Backup + password-gated deploy of config-inno.json."""
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from . import config_io
from .password import verify_password


PASSWORD_FILE = Path(__file__).resolve().parents[1] / "deploy_password.bin"


def list_backups() -> list[dict[str, str]]:
    config_io.BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, str]] = []
    if config_io.DRAFT_INNO.is_file():
        items.append(
            {
                "name": "__draft__",
                "label": "当前草稿 (data/drafts/config-inno.json)",
                "path": str(config_io.DRAFT_INNO),
            }
        )
    for p in sorted(config_io.BACKUP_DIR.glob("config-inno.*.json"), reverse=True):
        items.append({"name": p.name, "label": p.name, "path": str(p)})
    return items


def backup_deployed() -> Path | None:
    config_io.BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    if not config_io.DEPLOY_INNO.is_file():
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = config_io.BACKUP_DIR / f"config-inno.{stamp}.json"
    shutil.copy2(config_io.DEPLOY_INNO, dest)
    # side-car .bak next to live file
    bak = config_io.DEPLOY_INNO.with_suffix(".json.bak")
    shutil.copy2(config_io.DEPLOY_INNO, bak)
    return dest


def deploy_inno(password: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
    if not verify_password(PASSWORD_FILE, password):
        raise PermissionError("password mismatch")
    if data is None:
        data = config_io.get_draft_inno()
    else:
        config_io.save_draft_inno(data)

    backup = backup_deployed()
    config_io.DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
    # atomic write into deploy path
    tmp = config_io.DEPLOY_INNO.with_suffix(".json.tmp")
    import json

    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    tmp.replace(config_io.DEPLOY_INNO)
    return {
        "ok": True,
        "deployed_to": str(config_io.DEPLOY_INNO),
        "backup": str(backup) if backup else None,
    }


def restore_backup_to_draft(name: str) -> dict[str, Any]:
    if ".." in name or "/" in name or "\\" in name:
        raise FileNotFoundError(name)
    if name == "__draft__":
        return config_io.get_draft_inno()
    path = config_io.BACKUP_DIR / name
    if not path.is_file():
        raise FileNotFoundError(name)
    import json

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return config_io.save_draft_inno(data)
