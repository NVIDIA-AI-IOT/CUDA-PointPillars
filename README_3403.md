# 基于海思 3403 (SVP-NPU) 的 PointPillars 推理

> 面向 NVIDIA Jetson（CUDA + TensorRT）的版本见 [README.md](./README.md)，本文件为海思 SS928V100（3403）交叉编译版本。

本仓库面向海思 SS928V100（3403）平台，通过 CMake 编译器名自动识别交叉编译环境，一条命令即可完成构建。

推理流程概览（3403 版）：

- CPU 将点云体素化为 10 通道特征，写入 `voxels` / `voxel_idxs` / `voxel_num` 三个输入
- NPU 运行单个 `pointpillar_hi3403_ss928v100.om`（VFE + scatter + backbone + 检测头）
- CPU 做 anchor 解码、方向修正与旋转 NMS（非极大值抑制）

## 环境准备

### 交叉编译工具链

- 海思 3403 工具链（GCC 7.3.0）：
  - 编译器：`/opt/linux/x86-arm/aarch64-mix210-linux/bin/aarch64-mix210-linux-gcc/g++`
  - sysroot：`/opt/linux/x86-arm/aarch64-mix210-linux/target`
- 海思 SDK（SVP-NPU 头文件与库）：
  - 头文件：`/opt/hisilicon/SS928V100_SDK_V2.0.2.2/smp/a55_linux/mpp/out/include/svp_npu`
  - 库：`.../out/lib/svp_npu`（`libsvp_acl.so`、`libprotobuf-c`）与 `.../out/lib`（`libsecurec.so`）
- 推荐在已配置好上述路径的 Docker 容器 `PointPillars`（挂载映射 `/home/md/zser` → `/home/zser`）内执行。

### 模型

在 `model/` 目录下准备单个模型 `pointpillar_hi3403_ss928v100.om`，其输入输出固定为：

| 方向 | 名称 | shape | 类型 |
|---|---|---|---|
| 输入 | `voxels` | `[10000, 32, 10]` | FP32 |
| 输入 | `voxel_idxs` | `[10000, 4]` | FP32（数值为整数语义：`batch=0, z, y, x`） |
| 输入 | `voxel_num` | `[1]` | FP32 |
| 输出 | `cls_preds` | `[1, 248, 216, 2]` | FP32 |
| 输出 | `box_preds` | `[1, 248, 216, 14]` | FP32 |
| 输出 | `dir_cls_preds` | `[1, 248, 216, 4]` | FP32 |

注意：

- 模型输入/输出必须**按 `svp_acl_mdl_get_*_default_stride()` 逐行读写**，不能把连续数组整块拷贝。
- `voxel_idxs` / `voxel_num` 是 FP32 接口，但写入的值保持整数语义。
- 输出为 NHWC 布局，`row = y*216 + x`，每格 2 个 anchor，仅检测 Car 一类。

模型路径由 `config/config-inno.json` 中的 `lidar_model` 指定（3403 部署时写为 `../model/pointpillar_hi3403_ss928v100.om`）。

### 雷达 SDK（inno-lidar）依赖

`receiver-inno` 依赖 inno-lidar 客户库、`libinno_sdk_wrapper.so` 包装库与 libhv。这些库若为较新工具链（glibc 2.34）预编译，与 mix210 工具链（glibc 2.29）不兼容，需用 mix210 工具链重编：

```shell
# 交叉编译 inno-lidar 客户库（动态 .so.3）与 inno_sdk_wrapper 包装库
cd Lidar/inno-lidar/build_script && ./build_3403.sh
```

重编后的产物应位于 `Lidar/inno-lidar/lib/`（`libinnolidarsdkclient.so.3` 等）与 `Lidar/inno-lidar/apps/example/`（`libinno_sdk_wrapper.so`）。

## 构建

CMake 会根据 `CMAKE_CXX_COMPILER` 的文件名自动判断：一旦包含 `aarch64-mix210` / `aarch64-linux` 前缀，就自动打开 `BUILD_3403`（无需显式传 `-DBUILD_3403=ON`）。一条命令：

```shell
sudo docker exec PointPillars bash -c 'cd /home/zser/CUDA-PointPillars && \
  cmake -B build_3403 \
    -DCMAKE_C_COMPILER=/opt/linux/x86-arm/aarch64-mix210-linux/bin/aarch64-mix210-linux-gcc \
    -DCMAKE_CXX_COMPILER=/opt/linux/x86-arm/aarch64-mix210-linux/bin/aarch64-mix210-linux-g++ && \
  cmake --build build_3403 -j$(nproc)'
```

产物为 `build_3403/` 下的 `receiver-inno`、`receiver-hsai`、`pointpillar`（AArch64 ELF，无 CUDA/TensorRT 依赖）。3403 构建只跳过 `pointpillar_core` / `pointpillar_core_inno` 这两个 NVIDIA 专属动态库。

> `-DBUILD_3403=ON` 可省略；显式传入效果相同，用于强制指定。

## 运行

程序通过相对路径 `../config/config-inno.json` 读取配置、通过配置里的模型路径加载 `.om`，建议部署目录结构如下：

```text
point_cloud_detect/
├── bin/
│   └── receiver-inno
├── config/
│   └── config-inno.json
└── model/
    └── pointpillar_hi3403_ss928v100.om
```

运行时需把雷达/依赖库目录加入 `LD_LIBRARY_PATH`（`inno_sdk_wrapper.so` 动态依赖客户库 `.so.3`），例如：

```shell
export LD_LIBRARY_PATH=/path/to/Lidar/inno-lidar/lib:$LD_LIBRARY_PATH
./bin/receiver-inno
```

说明：

- 点云为 little-endian FP32，每点连续存储 `x, y, z, intensity`。
- 预处理参数与训练一致：范围 `[0,-39.68,-3,69.12,39.68,1]`、体素 `[0.16,0.16,4]`、最大柱数 10000、每柱最多 32 点、10 维特征（`x/y/z/i`、相对柱内均值、相对体素中心）。
- 后处理：sigmoid 分数阈值默认 0.1、旋转 BEV NMS 阈值 0.01、NMS 前最多 4096 个候选、最多 500 个 Car 框。
- 可通过环境变量 `POINTPILLAR_DEVICE` 指定 NPU 设备号，默认 0。

## 实现

3403 端推理分为两部分：

- [src/pointpillar/pointpillar_3403.cpp](./src/pointpillar/pointpillar_3403.cpp)：SVP-ACL 模型加载/执行，并适配统一的 `Core` 接口；
- [src/pointpillar/pp3403_core.cpp](./src/pointpillar/pp3403_core.cpp)：体素化、10 维特征填充、按 stride 写输入、anchor 解码与旋转 NMS（不依赖 HiSilicon SDK）。

调用方（`receiver-inno.cpp` / `receiver-hsai.cpp` / `main.cpp`）只通过 `create_core` 使用统一接口，与 NVIDIA 版共用同一套参数（`param.lidar_model`）。

## 参考资料

- [PointPillars: Fast Encoders for Object Detection from Point Clouds](https://arxiv.org/abs/1812.05784)（论文，英文）