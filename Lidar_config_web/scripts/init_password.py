#!/usr/bin/env python3
"""Write deploy_password.bin (default 3edcVFR$)."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.password import write_password, DEFAULT_PASSWORD  # noqa: E402

path = ROOT / "deploy_password.bin"
pwd = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PASSWORD
write_password(path, pwd)
print(f"wrote {path}")
