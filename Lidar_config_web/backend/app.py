"""FastAPI entry for Lidar Config Web."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from . import config_io, deploy, lidar_frames
from .password import ensure_password_file

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
PASSWORD_FILE = ROOT / "deploy_password.bin"

app = FastAPI(title="Lidar Config Web", version="0.1.0")


class _NoStoreStaticMiddleware(BaseHTTPMiddleware):
    """Avoid stale app.js after UI logic changes (e.g. 载入本地配置)."""

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        path = request.url.path
        if path == "/" or path.endswith(".html") or path.endswith(".js"):
            response.headers["Cache-Control"] = "no-store, max-age=0"
            response.headers["Pragma"] = "no-cache"
        return response


app.add_middleware(_NoStoreStaticMiddleware)

# 初始配置缺失时不让服务崩溃，只记录提示并在页面上展示
SEED_ERROR: str | None = None


@app.on_event("startup")
def _startup() -> None:
    global SEED_ERROR
    ensure_password_file(PASSWORD_FILE)
    (ROOT / "data" / "frames").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "drafts").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "backups").mkdir(parents=True, exist_ok=True)
    try:
        config_io.ensure_draft_inno()
        SEED_ERROR = None
    except FileNotFoundError:
        SEED_ERROR = (
            f"未找到初始配置：线上配置 {config_io.DEPLOY_INNO} 与草稿 "
            f"{config_io.DRAFT_INNO} 都不存在。页面仍可使用——手工填写后点「保存草稿」"
            "即可创建草稿；或把 config-inno.json 拷到线上配置目录后刷新页面。"
        )


class SourceBody(BaseModel):
    mode: Literal["live", "file"]
    ip: str | None = None
    path: str | None = None
    frame_count: int | None = Field(default=None, ge=1, le=200)


class CaptureBody(BaseModel):
    frame_count: int | None = Field(default=None, ge=1, le=200)


class ConfigBody(BaseModel):
    config: dict[str, Any]


class DeployBody(BaseModel):
    password: str
    config: dict[str, Any] | None = None


class RestoreBody(BaseModel):
    name: str


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/config/inno/status")
def inno_status() -> dict[str, Any]:
    """报告初始配置是否就绪，供页面提示（缺失时不阻断服务）。"""
    return {
        "ready": SEED_ERROR is None,
        "message": SEED_ERROR or "",
        "deploy_path": str(config_io.DEPLOY_INNO),
        "draft_path": str(config_io.DRAFT_INNO),
    }


@app.get("/api/config/inno")
def get_inno() -> dict[str, Any]:
    try:
        return config_io.get_draft_inno()
    except FileNotFoundError as e:
        raise HTTPException(409, str(e)) from e


@app.get("/api/config/inno/local")
def get_inno_local() -> JSONResponse:
    try:
        data = config_io.get_local_inno()
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    # Explicit path so clients never confuse this with the draft file.
    return JSONResponse(
        content=data,
        headers={
            "Cache-Control": "no-store",
            "X-Config-Path": str(config_io.DEPLOY_INNO.resolve()),
        },
    )


@app.put("/api/config/inno")
def put_inno(body: ConfigBody) -> dict[str, Any]:
    global SEED_ERROR
    data = config_io.save_draft_inno(body.config)
    # 手工保存草稿后，初始配置缺失的提示不再成立
    SEED_ERROR = None
    return data


@app.get("/api/config/hsai")
def get_hsai() -> dict[str, Any]:
    return {"enabled": False, "message": "Hesai 配置下发即将支持"}


@app.get("/api/source")
def get_source() -> dict[str, Any]:
    return lidar_frames.get_source()


@app.post("/api/source")
def post_source(body: SourceBody) -> dict[str, Any]:
    return lidar_frames.set_source(body.mode, body.ip, body.path, body.frame_count)


@app.post("/api/frames/capture")
def capture(body: CaptureBody | None = None) -> dict[str, Any]:
    try:
        n = body.frame_count if body else None
        return lidar_frames.capture_frames(n)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except RuntimeError as e:
        raise HTTPException(500, str(e)) from e


@app.get("/api/frames")
def frames() -> dict[str, Any]:
    return {"frames": lidar_frames.list_frames()}


@app.post("/api/frames/{frame_id}/select")
def select_frame(frame_id: int) -> dict[str, Any]:
    try:
        return lidar_frames.select_frame(frame_id)
    except KeyError as e:
        raise HTTPException(404, str(e)) from e


@app.get("/api/frames/{frame_id}/points")
def frame_points(frame_id: int) -> Response:
    try:
        path = lidar_frames.frame_bin_path(frame_id)
    except (KeyError, FileNotFoundError) as e:
        raise HTTPException(404, str(e)) from e
    data = path.read_bytes()
    return Response(content=data, media_type="application/octet-stream")


@app.post("/api/deploy/inno")
def deploy_inno(body: DeployBody) -> dict[str, Any]:
    try:
        return deploy.deploy_inno(body.password, body.config)
    except PermissionError as e:
        raise HTTPException(403, str(e)) from e
    except Exception as e:
        raise HTTPException(500, str(e)) from e


@app.get("/api/backup/list")
def backup_list() -> dict[str, Any]:
    return {"backups": deploy.list_backups()}


@app.post("/api/backup/restore")
def backup_restore(body: RestoreBody) -> dict[str, Any]:
    try:
        return deploy.restore_backup_to_draft(body.name)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e


@app.get("/")
def index() -> FileResponse:
    return FileResponse(FRONTEND / "index.html")


app.mount("/static", StaticFiles(directory=str(FRONTEND / "static")), name="static")
