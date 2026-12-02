"""Capture / convert Inno frames via get_pcd binary."""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

ROOT = Path(__file__).resolve().parents[1]
FRAMES_DIR = ROOT / "data" / "frames"
STATE_FILE = ROOT / "data" / "frames" / "state.json"

# Bundled under Lidar_config_web (no CUDA-PointPillars / Docker dependency)
TOOLS_GET_PCD_DIR = ROOT / "tools" / "get_pcd"
HOST_GET_PCD = TOOLS_GET_PCD_DIR / "get_pcd"
GET_PCD_LIB_DIR = TOOLS_GET_PCD_DIR / "lib"
DEFAULT_FILE = TOOLS_GET_PCD_DIR / "2.inno_pc"

Mode = Literal["live", "file"]


@dataclass
class SourceState:
    mode: Mode = "live"
    ip: str = "10.168.1.62"
    path: str = str(DEFAULT_FILE)
    frame_count: int = 10
    selected_id: int | None = None
    frames: list[dict[str, Any]] = field(default_factory=list)


_lock = threading.RLock()
_state = SourceState()


def _get_pcd_env() -> dict[str, str]:
    env = os.environ.copy()
    lib = str(GET_PCD_LIB_DIR)
    prev = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{lib}:{prev}" if prev else lib
    return env


def _run_get_pcd(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Run bundled get_pcd with local lib/ on LD_LIBRARY_PATH."""
    host_bin = HOST_GET_PCD
    if not host_bin.is_file() or not os.access(host_bin, os.X_OK):
        raise RuntimeError(
            f"get_pcd missing or not executable: {host_bin} "
            "(expected under Lidar_config_web/tools/get_pcd/)"
        )
    return subprocess.run(
        [str(host_bin), *args],
        cwd=str(cwd or ROOT),
        capture_output=True,
        text=True,
        timeout=300,
        env=_get_pcd_env(),
    )


def _save_state() -> None:
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "mode": _state.mode,
        "ip": _state.ip,
        "path": _state.path,
        "frame_count": _state.frame_count,
        "selected_id": _state.selected_id,
        "frames": _state.frames,
    }
    STATE_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_state() -> None:
    global _state
    if not STATE_FILE.is_file():
        return
    data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    path = data.get("path", str(DEFAULT_FILE))
    # migrate legacy CUDA-PointPillars / docker paths
    if "CUDA-PointPillars" in path or path.startswith("/home/zser/"):
        path = str(DEFAULT_FILE)
    if not Path(path).is_file():
        path = str(DEFAULT_FILE)
    _state = SourceState(
        mode=data.get("mode", "live"),
        ip=data.get("ip", "10.168.1.62"),
        path=path,
        frame_count=int(data.get("frame_count", 10)),
        selected_id=data.get("selected_id"),
        frames=list(data.get("frames") or []),
    )


def get_source() -> dict[str, Any]:
    with _lock:
        _load_state()
        return {
            "mode": _state.mode,
            "ip": _state.ip,
            "path": _state.path,
            "frame_count": _state.frame_count,
            "selected_id": _state.selected_id,
            "frames": _state.frames,
            "default_file": str(DEFAULT_FILE),
        }


def set_source(
    mode: Mode,
    ip: str | None = None,
    path: str | None = None,
    frame_count: int | None = None,
) -> dict[str, Any]:
    with _lock:
        _load_state()
        _state.mode = mode
        if ip is not None:
            _state.ip = ip
        if path is not None:
            _state.path = path
        if frame_count is not None:
            _state.frame_count = max(1, min(int(frame_count), 200))
        _save_state()
        return get_source()


def _parse_pcd(path: Path, stride: int = 5) -> tuple[list[float], int]:
    """Parse PCD (ascii or binary) into xyz+intensity floats. stride downsamples for web."""
    stride = max(1, int(stride))
    raw = path.read_bytes()
    header_end = raw.find(b"DATA")
    if header_end < 0:
        raise ValueError(f"invalid PCD (no DATA): {path}")
    nl = raw.find(b"\n", header_end)
    if nl < 0:
        raise ValueError(f"invalid PCD header: {path}")
    header = raw[: nl + 1].decode("ascii", errors="ignore")
    payload = raw[nl + 1 :]

    fields: list[str] = []
    sizes: list[int] = []
    types: list[str] = []
    points = 0
    data_mode = "ascii"
    for line in header.splitlines():
        if line.startswith("FIELDS"):
            fields = line.split()[1:]
        elif line.startswith("SIZE"):
            sizes = [int(x) for x in line.split()[1:]]
        elif line.startswith("TYPE"):
            types = line.split()[1:]
        elif line.startswith("POINTS"):
            points = int(line.split()[1])
        elif line.startswith("DATA"):
            data_mode = line.split()[1].strip().lower()

    if "x" not in fields or "y" not in fields or "z" not in fields:
        raise ValueError(f"PCD missing xyz: {fields}")
    ix, iy, iz = fields.index("x"), fields.index("y"), fields.index("z")
    intens_i = -1
    for name in ("intensity", "reflectance", "i"):
        if name in fields:
            intens_i = fields.index(name)
            break

    out: list[float] = []
    kept = 0

    if data_mode.startswith("ascii"):
        text = payload.decode("utf-8", errors="ignore")
        count = 0
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            if count % stride != 0:
                count += 1
                continue
            parts = line.replace(",", " ").split()
            if len(parts) <= max(ix, iy, iz):
                count += 1
                continue
            try:
                x = float(parts[ix])
                y = float(parts[iy])
                z = float(parts[iz])
                inten = float(parts[intens_i]) if intens_i >= 0 and intens_i < len(parts) else 0.0
            except ValueError:
                count += 1
                continue
            out.extend((x, y, z, inten))
            kept += 1
            count += 1
        return out, kept

    # binary little-endian packed by SIZE/TYPE
    if len(sizes) != len(fields) or len(types) != len(fields):
        raise ValueError("SIZE/TYPE/FIELDS length mismatch")
    point_size = sum(sizes)
    if points > 0:
        need = points * point_size
        if len(raw) >= need:
            # get_pcd may pad header; prefer trailing payload of exact size
            payload = raw[len(raw) - need :]
    if points <= 0:
        points = len(payload) // point_size
    offsets = []
    acc = 0
    for s in sizes:
        offsets.append(acc)
        acc += s

    def _read_num(buf: bytes, off: int, size: int, typ: str) -> float:
        typ = typ.upper()
        if typ == "F":
            fmt = {4: "<f", 8: "<d"}[size]
            return float(struct.unpack_from(fmt, buf, off)[0])
        if typ == "U":
            fmt = {1: "<B", 2: "<H", 4: "<I", 8: "<Q"}[size]
            return float(struct.unpack_from(fmt, buf, off)[0])
        if typ == "I":
            fmt = {1: "<b", 2: "<h", 4: "<i", 8: "<q"}[size]
            return float(struct.unpack_from(fmt, buf, off)[0])
        raise ValueError(f"unsupported TYPE {typ}")

    for i in range(points):
        if i % stride != 0:
            continue
        base = i * point_size
        if base + point_size > len(payload):
            break
        x = _read_num(payload, base + offsets[ix], sizes[ix], types[ix])
        y = _read_num(payload, base + offsets[iy], sizes[iy], types[iy])
        z = _read_num(payload, base + offsets[iz], sizes[iz], types[iz])
        inten = 0.0
        if intens_i >= 0:
            inten = _read_num(payload, base + offsets[intens_i], sizes[intens_i], types[intens_i])
        out.extend((x, y, z, inten))
        kept += 1
    return out, kept


def _write_bin(path: Path, floats: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # chunk pack to avoid huge single format string
    with path.open("wb") as f:
        chunk = 1024
        for i in range(0, len(floats), chunk):
            part = floats[i : i + chunk]
            f.write(struct.pack(f"<{len(part)}f", *part))


def _clear_frames() -> None:
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    for p in FRAMES_DIR.glob("frame_*"):
        if p.is_file():
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p)
    _state.frames = []
    _state.selected_id = None


def capture_frames(frame_count: int | None = None) -> dict[str, Any]:
    with _lock:
        _load_state()
        n = frame_count if frame_count is not None else _state.frame_count
        n = max(1, min(int(n), 200))
        _state.frame_count = n
        _clear_frames()

        work = FRAMES_DIR / "_work"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True, exist_ok=True)
        out_stem = work / "cap"

        if _state.mode == "file":
            src = Path(_state.path)
            if not src.is_file():
                raise FileNotFoundError(f"inno_pc not found: {src}")
            args = [
                "--inno-pc-filename",
                str(src),
                "--frame-start",
                "0",
                "--frame-number",
                str(n),
                "--file-number",
                str(n),
                "--output-filename",
                str(out_stem) + ".pcd",
            ]
        else:
            args = [
                "--lidar-ip",
                _state.ip,
                "--lidar-port",
                "8010",
                "--lidar-udp-port",
                "8010",
                "--frame-number",
                str(n),
                "--file-number",
                str(n),
                "--output-filename",
                str(out_stem) + ".pcd",
            ]

        proc = _run_get_pcd(args)
        if proc.returncode != 0:
            raise RuntimeError(
                f"get_pcd failed ({proc.returncode}): {proc.stderr or proc.stdout}"
            )

        produced = sorted(work.glob("cap-*.pcd"))
        if not produced:
            single = work / "cap.pcd"
            if single.is_file():
                produced = [single]
            else:
                produced = sorted(work.glob("*.pcd"))

        frames: list[dict[str, Any]] = []
        if len(produced) == 1 and n > 1 and _state.mode == "file":
            for i in range(n):
                one = work / f"one_{i}.pcd"
                a = [
                    "--inno-pc-filename",
                    str(Path(_state.path)),
                    "--frame-start",
                    str(i),
                    "--frame-number",
                    "1",
                    "--output-filename",
                    str(one),
                ]
                p = _run_get_pcd(a)
                # get_pcd may write one.pcd or one-0.pcd
                produced_i = one if one.is_file() else work / f"one_{i}-0.pcd"
                if p.returncode != 0 or not produced_i.is_file():
                    # also try stem without index
                    alt = work / "one.pcd"
                    if alt.is_file():
                        produced_i = alt
                    else:
                        continue
                floats, count = _parse_pcd(produced_i)
                bin_path = FRAMES_DIR / f"frame_{i:04d}.bin"
                _write_bin(bin_path, floats)
                frames.append(
                    {
                        "id": i,
                        "path": str(bin_path),
                        "points": count,
                        "bytes": bin_path.stat().st_size,
                    }
                )
        else:
            for i, pcd in enumerate(produced[:n]):
                floats, count = _parse_pcd(pcd)
                bin_path = FRAMES_DIR / f"frame_{i:04d}.bin"
                _write_bin(bin_path, floats)
                frames.append(
                    {
                        "id": i,
                        "path": str(bin_path),
                        "points": count,
                        "bytes": bin_path.stat().st_size,
                    }
                )

        if work.exists():
            shutil.rmtree(work, ignore_errors=True)

        _state.frames = frames
        if frames:
            _state.selected_id = frames[0]["id"]
        _save_state()
        return {"frames": frames, "count": len(frames), "mode": _state.mode}


def list_frames() -> list[dict[str, Any]]:
    with _lock:
        _load_state()
        return list(_state.frames)


def select_frame(frame_id: int) -> dict[str, Any]:
    with _lock:
        _load_state()
        ids = {f["id"] for f in _state.frames}
        if frame_id not in ids:
            raise KeyError(f"frame {frame_id} not found")
        _state.selected_id = frame_id
        _save_state()
        return {"selected_id": frame_id}


def frame_bin_path(frame_id: int) -> Path:
    with _lock:
        _load_state()
        for f in _state.frames:
            if f["id"] == frame_id:
                p = Path(f["path"])
                if not p.is_file():
                    raise FileNotFoundError(p)
                return p
        raise KeyError(f"frame {frame_id} not found")


# load persisted state on import
_load_state()
