# Lidar Config Web

Inno 激光雷达 `config-inno.json` 可视化编辑与下发工具。

## 启动

```bash
cd /home/nvidia/zser/Lidar_config_web
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/init_password.py   # 默认密码 3edcVFR$
.venv/bin/uvicorn backend.app:app --host 0.0.0.0 --port 8787
```

浏览器打开：`http://<host>:8787/`

## 发布

把代码同步到板端、注册并重启 systemd 服务：

```bash
cd /home/md/zser/CUDA-PointPillars/Lidar_config_web
bash scripts/deploy_remote.sh --platform 3403
```

- `--platform 3403`：发布到 `/opt/Lidar_config_web`，配置下发目录 `/opt/point_cloud_detect/config`
- `--platform nvidia`：发布到 `/home/nvidia/zser/Lidar_config_web`
- 运行时会依次提示跳板机、目标机的 SSH 密码；不带 `--platform` 时使用 `deploy.json` 里的 `platform`
- 发布完成后访问 `http://<板端IP>:8787/`

## 功能

- 数据源：在线 Inno（UDP 8010）或本地 `.inno_pc`
- 抽帧后可 **1 FPS** 播放点云序列，选定标准帧
- 3D 编辑 ROI / 车道线 / 测速线 / 外参 / 地平面
- 下发到 `/home/nvidia/zser/point_cloud_detect/config/config-inno.json`（需密码，自动备份）
- Hesai 页签仅占位

## 密码

二进制文件 `deploy_password.bin`（`LCPW` + 长度 + UTF-8）。修改：

```bash
.venv/bin/python scripts/init_password.py '新密码'
```

## 离线依赖（wheels）

板子无外网时，依赖以 wheel 形式随发布包下发，存放在 `Lidar_config_web/wheels/`。
该目录已被 `.gitignore` 忽略，换机器或重装需要按下面的列表重新下载。

发布脚本会优先建 `.venv` 并离线安装；板上缺 `python3-venv`（ensurepip）时自动降级为
解压 wheels 到 `vendor/`，用 `PYTHONPATH=vendor python3 -m uvicorn` 启动。

### 3403 平台（aarch64 / Python 3.10.12）

重新下载：

```bash
cd Lidar_config_web && mkdir -p wheels
python3 -m pip download --only-binary=:all: \
  --python-version 3.10 --implementation cp --abi cp310 \
  --platform manylinux2014_aarch64 \
  --platform manylinux_2_17_aarch64 \
  --platform manylinux_2_28_aarch64 \
  -r requirements.txt -d wheels

# pip 按“本机”Python 版本求值环境标记，py<3.11 的 exceptiongroup 会漏掉，单独补：
python3 -m pip download --only-binary=:all: \
  --python-version 3.10 --implementation cp --abi cp310 \
  --platform manylinux2014_aarch64 \
  --platform manylinux_2_17_aarch64 \
  --platform manylinux_2_28_aarch64 \
  "exceptiongroup>=1.0.2" -d wheels
```

清单（22 个，版本为 2026-12 实测）：

| 包 | wheel 文件 |
|---|---|
| fastapi | fastapi-0.162.5-py3-none-any.whl |
| starlette | starlette-1.7.0-py3-none-any.whl |
| pydantic | pydantic-2.14.4-py3-none-any.whl |
| pydantic-core | pydantic_core-2.50.5-cp310-cp310-manylinux2014_aarch64.manylinux_2_17_aarch64.whl |
| annotated-types | annotated_types-0.8.0-py3-none-any.whl |
| annotated-doc | annotated_doc-0.0.6-py3-none-any.whl |
| typing-extensions | typing_extensions-4.16.0-py3-none-any.whl |
| typing-inspection | typing_inspection-0.4.5-py3-none-any.whl |
| anyio | anyio-4.16.0-py3-none-any.whl |
| idna | idna-3.20-py3-none-any.whl |
| exceptiongroup | exceptiongroup-1.3.2-py3-none-any.whl |
| opentelemetry-api | opentelemetry_api-1.45.2-py3-none-any.whl |
| uvicorn | uvicorn-0.54.0-py3-none-any.whl |
| click | click-8.5.1-py3-none-any.whl |
| h11 | h11-0.16.0-py3-none-any.whl |
| uvloop | uvloop-0.23.0-cp310-cp310-manylinux2014_aarch64.manylinux_2_17_aarch64.manylinux_2_28_aarch64.whl |
| httptools | httptools-0.9.0-cp310-cp310-manylinux2014_aarch64.manylinux_2_17_aarch64.manylinux_2_28_aarch64.whl |
| websockets | websockets-16.1.1-cp310-cp310-manylinux2014_aarch64.manylinux_2_17_aarch64.manylinux_2_28_aarch64.whl |
| watchfiles | watchfiles-1.3.0-cp310-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl |
| pyyaml | pyyaml-6.0.4-cp310-cp310-manylinux2014_aarch64.manylinux_2_17_aarch64.manylinux_2_28_aarch64.whl |
| python-dotenv | python_dotenv-1.2.4-py3-none-any.whl |
| python-multipart | python_multipart-0.0.32-py3-none-any.whl |

### nvidia 平台

暂不提供 wheels 清单：`deploy.json` 中 nvidia 的 `sync_venv=true`，发布时直接同步本机
已装好的 `.venv`，无需在板上安装依赖。（如需改为离线 wheels 方式，再按上面的命令
以目标板 Python 版本下载后补到本节。）

