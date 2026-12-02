#!/usr/bin/env bash
# Lidar_config_web 发布脚本（nvidia / 3403 通用）
#
# 用法：
#   bash scripts/deploy_remote.sh                  # 使用 deploy.json 里的当前平台
#   bash scripts/deploy_remote.sh --platform 3403  # 发布到海思 3403 板
#   bash scripts/deploy_remote.sh --platform nvidia
#
# 说明：
#   - 平台、发布目录、配置下发目录统一记录在项目根 deploy.json；
#     脚本发布前会把当前平台写回 deploy.json，后端启动时据此决定下发路径
#   - 脚本内不含任何密码：运行时跳板机、目标机各提示输入一次（SSH ControlMaster 复用连接）
#   - 传输不依赖远端 rsync，改用 tar 流，兼容精简系统的板子
#   - sync_venv=true（nvidia）时同步本机 .venv；false（3403）时远端自建 venv 并 pip 安装，
#     若本机存在 wheels/ 目录则离线安装

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG="$ROOT/deploy.json"
PLATFORM=""

usage() { sed -n '2,16p' "$0"; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --platform) PLATFORM="${2:?--platform 需要参数}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "未知参数: $1" >&2; usage; exit 1 ;;
  esac
done

[[ -f "$CONFIG" ]] || { echo "错误: 缺少 $CONFIG" >&2; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "错误: 本机需要 python3" >&2; exit 1; }

json_get() {
  python3 - "$CONFIG" "$PLATFORM" "$1" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
prof = cfg["platforms"][sys.argv[2]]
cur = prof
for key in sys.argv[3].split("."):
    cur = cur[key]
print(cur)
PY
}

[[ -n "$PLATFORM" ]] || PLATFORM="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1],encoding="utf-8")).get("platform","nvidia"))' "$CONFIG")"

# 发布前把平台写入 deploy.json（后端据此读取下发目录）
python3 - "$CONFIG" "$PLATFORM" <<'PY'
import json, sys
path, platform = sys.argv[1], sys.argv[2]
cfg = json.load(open(path, encoding="utf-8"))
if platform not in (cfg.get("platforms") or {}):
    sys.exit(f"deploy.json 中没有平台: {platform}")
cfg["platform"] = platform
with open(path, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2, ensure_ascii=False)
    f.write("\n")
print(f"[deploy] deploy.json -> platform={platform}")
PY

REMOTE_DIR="$(json_get remote_dir)"
CONFIG_DIR="$(json_get config_dir)"
APP_PORT="$(json_get app_port)"
SERVICE_NAME="$(json_get service_name)"
SYNC_VENV="$(json_get sync_venv)"
JUMP_HOST="$(json_get ssh.jump.host)"; JUMP_PORT="$(json_get ssh.jump.port)"; JUMP_USER="$(json_get ssh.jump.user)"
T_HOST="$(json_get ssh.target.host)";   T_PORT="$(json_get ssh.target.port)";   T_USER="$(json_get ssh.target.user)"

TARGET="${T_USER}@${T_HOST}"
JUMP="${JUMP_USER}@${JUMP_HOST}:${JUMP_PORT}"

echo "[deploy] 平台     : $PLATFORM"
echo "[deploy] 发布目录 : $REMOTE_DIR"
echo "[deploy] 配置下发 : ${CONFIG_DIR}/config-inno.json"
echo "[deploy] 跳板机   : $JUMP"
echo "[deploy] 目标机   : $TARGET:$T_PORT"

STAGING="$(mktemp -d /tmp/lcw_release.XXXXXX)"
SOCK="$(mktemp -u /tmp/lcw_ssh.XXXXXX)"
cleanup() { rm -rf "$STAGING"; }
trap cleanup EXIT

echo "==> 1/5 组装发布包"
if command -v rsync >/dev/null 2>&1; then
  rsync -a \
    --exclude '.venv/' --exclude '__pycache__/' --exclude '*.pyc' \
    --exclude '.git/' --exclude 'data/frames/' --exclude 'data/backups/' \
    --exclude '*.log' \
    "$ROOT/" "$STAGING/"
else
  tar -C "$ROOT" \
    --exclude=.venv --exclude=__pycache__ --exclude='*.pyc' \
    --exclude=.git --exclude=data/frames --exclude=data/backups \
    --exclude='*.log' -cf - . | tar -C "$STAGING" -xf -
fi
mkdir -p "$STAGING/data/frames" "$STAGING/data/drafts" "$STAGING/data/backups"

cat > "$STAGING/scripts/${SERVICE_NAME}.service" <<EOF
[Unit]
Description=Lidar Config Web
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=${REMOTE_DIR}
Environment=PYTHONUNBUFFERED=1
Environment=PORT=${APP_PORT}
ExecStart=/bin/bash ${REMOTE_DIR}/scripts/run_server.sh
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

echo "==> 2/5 建立 SSH 连接（跳板机、目标机各输入一次密码）"
ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 \
    -o ControlMaster=yes -o ControlPath="$SOCK" -o ControlPersist=15m \
    -fN -p "$T_PORT" -J "$JUMP" "$TARGET"
trap 'ssh -o ControlPath="$SOCK" -O exit "$TARGET" >/dev/null 2>&1 || true; cleanup' EXIT
RSSH=(ssh -o ControlPath="$SOCK" -o ConnectTimeout=20 -p "$T_PORT" "$TARGET")

echo "==> 3/5 同步代码到 ${TARGET}:${REMOTE_DIR}"
"${RSSH[@]}" "mkdir -p '$REMOTE_DIR' '$CONFIG_DIR'"
tar -C "$STAGING" -czf - . | "${RSSH[@]}" "tar -xzf - -C '$REMOTE_DIR'"

echo "==> 4/5 准备 Python 运行环境"
if [[ "$SYNC_VENV" == "True" || "$SYNC_VENV" == "true" ]]; then
  [[ -x "$ROOT/.venv/bin/uvicorn" ]] || { echo "错误: 本机 .venv 不可用，无法同步" >&2; exit 1; }
  tar -C "$ROOT" -czf - .venv | "${RSSH[@]}" "mkdir -p '$REMOTE_DIR/.venv' && tar -xzf - -C '$REMOTE_DIR/.venv' --strip-components=1"
  "${RSSH[@]}" "cd '$REMOTE_DIR' && .venv/bin/python -c 'import fastapi,uvicorn;print(\"remote venv ok\")'"
else
  "${RSSH[@]}" "REMOTE_DIR='$REMOTE_DIR' bash -s" <<'RVENV'
set -euo pipefail
cd "$REMOTE_DIR"
ok=0
if [[ -x .venv/bin/python ]] && .venv/bin/python -c 'import fastapi,uvicorn' >/dev/null 2>&1; then
  ok=1
  echo "远端 .venv 已可用"
elif command -v python3 >/dev/null 2>&1 && python3 -m venv .venv >/dev/null 2>&1; then
  if [[ -d wheels ]]; then
    echo "使用离线 wheels 安装（无需板子联网）"
    .venv/bin/pip install --no-index --find-links wheels -r requirements.txt >/dev/null
  else
    .venv/bin/pip install -r requirements.txt >/dev/null
  fi
  .venv/bin/python -c 'import fastapi,uvicorn' >/dev/null 2>&1 && ok=1
fi

if [[ $ok -ne 1 ]]; then
  echo "[warn] venv 不可用（板上缺 ensurepip 或安装失败），改用 vendor 方式"
  rm -rf .venv vendor
  if [[ ! -d wheels ]]; then
    echo "错误: 既无法建 venv，也没有 wheels/ 目录可离线装载" >&2
    exit 1
  fi
  mkdir -p vendor
  for w in wheels/*.whl; do python3 -m zipfile -e "$w" vendor; done
  PYTHONPATH=vendor python3 -c 'import fastapi,uvicorn,uvloop;print("vendor 依赖就绪")'
fi
RVENV
fi

echo "==> 5/5 初始化数据 + 注册服务"
"${RSSH[@]}" "REMOTE_DIR='$REMOTE_DIR' CONFIG_DIR='$CONFIG_DIR' SERVICE='$SERVICE_NAME' PORT='$APP_PORT' HOSTIP='$T_HOST' bash -s" <<'RSTART'
set -euo pipefail
cd "$REMOTE_DIR"
mkdir -p data/frames data/drafts data/backups "$CONFIG_DIR"

if [[ ! -f deploy_password.bin ]]; then
  if [[ -x .venv/bin/python ]]; then
    .venv/bin/python scripts/init_password.py
  else
    PYTHONPATH=vendor python3 scripts/init_password.py
  fi
  echo "已生成 deploy_password.bin"
fi

if [[ ! -f "$CONFIG_DIR/config-inno.json" && -f config-inno.json ]]; then
  cp config-inno.json "$CONFIG_DIR/config-inno.json"
  echo "已下发初始配置 -> $CONFIG_DIR/config-inno.json"
fi

if command -v systemctl >/dev/null 2>&1; then
  UNIT="/etc/systemd/system/${SERVICE}.service"
  cp "scripts/${SERVICE}.service" "$UNIT"
  systemctl daemon-reload
  systemctl enable "${SERVICE}.service" >/dev/null 2>&1 || true
  systemctl restart "${SERVICE}.service"
  systemctl --no-pager -l status "${SERVICE}.service" | head -n 15 || true
else
  echo "远端无 systemd，改用 nohup 启动"
  pkill -f 'uvicorn backend.app:app' >/dev/null 2>&1 || true
  PORT="$PORT" nohup bash scripts/run_server.sh > data/web.log 2>&1 &
fi
echo "访问: http://${HOSTIP}:${PORT}/"
RSTART

echo "[deploy] 完成: $PLATFORM -> ${TARGET}:${REMOTE_DIR}"
