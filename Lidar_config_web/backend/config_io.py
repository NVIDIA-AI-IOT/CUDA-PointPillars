"""Config draft / deploy-path IO for Inno (and Hesai placeholder)."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DRAFT_INNO = ROOT / "data" / "drafts" / "config-inno.json"
BACKUP_DIR = ROOT / "data" / "backups"
DEPLOY_JSON = ROOT / "deploy.json"


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_profile() -> tuple[str, dict[str, Any]]:
    """平台与路径来自项目根的 deploy.json（发布脚本发布前会写入当前平台）。"""
    cfg: dict[str, Any] = {}
    if DEPLOY_JSON.is_file():
        try:
            cfg = _load_json(DEPLOY_JSON)
        except (OSError, json.JSONDecodeError):
            cfg = {}
    platform = os.environ.get("LIDAR_PLATFORM") or cfg.get("platform") or "nvidia"
    profiles = cfg.get("platforms") or {}
    return platform, profiles.get(platform) or profiles.get("nvidia") or {}


PLATFORM, _PROFILE = _load_profile()
DEPLOY_DIR = Path(
    _PROFILE.get("config_dir") or "/home/nvidia/zser/point_cloud_detect/config"
)
DEPLOY_INNO = DEPLOY_DIR / "config-inno.json"
_SOURCE = _PROFILE.get("source_inno") or ""
SOURCE_INNO: Path | None = Path(_SOURCE) if _SOURCE else None


def _dump_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    tmp.replace(path)


def _deep_merge_missing(base: dict[str, Any], overlay: dict[str, Any]) -> bool:
    """Copy keys present in overlay but missing in base (recursive for dicts). Returns True if changed."""
    changed = False
    for k, v in overlay.items():
        if k not in base:
            base[k] = v
            changed = True
        elif isinstance(v, dict) and isinstance(base.get(k), dict):
            if _deep_merge_missing(base[k], v):
                changed = True
    return changed


def ensure_draft_inno() -> dict[str, Any]:
    if not DRAFT_INNO.is_file():
        for candidate in (DEPLOY_INNO, SOURCE_INNO):
            if candidate and candidate.is_file():
                DRAFT_INNO.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(candidate, DRAFT_INNO)
                return _load_json(DRAFT_INNO)
        raise FileNotFoundError("no seed config-inno.json found")

    draft = _load_json(DRAFT_INNO)
    # Keep draft, but pull any keys that exist on the live deploy file and are missing here
    # (e.g. speed_line added later on the device).
    if DEPLOY_INNO.is_file():
        live = _load_json(DEPLOY_INNO)
        if _deep_merge_missing(draft, live):
            _dump_json(DRAFT_INNO, draft)
    return draft


def get_draft_inno() -> dict[str, Any]:
    return ensure_draft_inno()


def save_draft_inno(data: dict[str, Any]) -> dict[str, Any]:
    # Never persist client-attached metadata into the draft file.
    clean = {k: v for k, v in data.items() if not str(k).startswith("__")}
    _dump_json(DRAFT_INNO, clean)
    return clean


def get_local_inno() -> dict[str, Any]:
    """Always load point_cloud_detect live config — never the web draft."""
    if not DEPLOY_INNO.is_file():
        raise FileNotFoundError(f"local config not found: {DEPLOY_INNO}")
    # Resolve to real path so symlink/hardlink quirks are visible in callers.
    return _load_json(DEPLOY_INNO.resolve())


def get_deployed_inno() -> dict[str, Any] | None:
    if DEPLOY_INNO.is_file():
        return _load_json(DEPLOY_INNO)
    return None
