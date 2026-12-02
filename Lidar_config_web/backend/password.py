"""Binary deploy-password helpers.

File format: magic(4)='LCPW' + uint16_le length + UTF-8 password bytes.
"""
from __future__ import annotations

import hmac
import struct
from pathlib import Path

MAGIC = b"LCPW"
DEFAULT_PASSWORD = "3edcVFR$"


def write_password(path: Path, password: str = DEFAULT_PASSWORD) -> None:
    raw = password.encode("utf-8")
    if len(raw) > 0xFFFF:
        raise ValueError("password too long")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(MAGIC + struct.pack("<H", len(raw)) + raw)


def read_password(path: Path) -> str:
    data = path.read_bytes()
    if len(data) < 6 or data[:4] != MAGIC:
        raise ValueError(f"invalid password file: {path}")
    (n,) = struct.unpack("<H", data[4:6])
    payload = data[6 : 6 + n]
    if len(payload) != n:
        raise ValueError(f"truncated password file: {path}")
    return payload.decode("utf-8")


def ensure_password_file(path: Path, default: str = DEFAULT_PASSWORD) -> None:
    if not path.is_file():
        write_password(path, default)


def verify_password(path: Path, candidate: str) -> bool:
    expected = read_password(path)
    return hmac.compare_digest(expected.encode("utf-8"), candidate.encode("utf-8"))
