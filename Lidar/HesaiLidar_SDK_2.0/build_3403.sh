#!/bin/bash
# ============================================================================
# build_3403.sh — Hesai SDK 交叉编译脚本 (海思 3403 SVP 环境)
#
# 使用方式:
#   ./build_3403.sh
#
# 说明:
#   - 使用 PointPillars 容器内的 mix210 交叉工具链
#   - 通过 -DHISI_CROSS=ON 跳过 pybind11/python、sample/multi_test/example_usage
#     等 host 专属目标, 只编译 hesai_sdk_wrapper 等核心库
#   - 产物生成在 build/ 目录 (AArch64), 不执行 install
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

HISI_TOOLCHAIN="/opt/linux/x86-arm/aarch64-mix210-linux"
HISI_BIN="${HISI_TOOLCHAIN}/bin"
CROSS_GCC="${HISI_BIN}/aarch64-mix210-linux-gcc"
CROSS_GXX="${HISI_BIN}/aarch64-mix210-linux-g++"
BUILD_DIR="build"

if [ ! -x "${CROSS_GCC}" ]; then
    echo "[build_3403] 未找到海思交叉编译器: ${CROSS_GCC}"
    exit 1
fi
echo "[build_3403] 使用海思交叉工具链: ${CROSS_GXX}"

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake \
    -DCMAKE_SYSTEM_NAME=Linux \
    -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
    -DCMAKE_C_COMPILER="${CROSS_GCC}" \
    -DCMAKE_CXX_COMPILER="${CROSS_GXX}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DHISI_CROSS=ON \
    ..

make -j"$(nproc)"

cd "${SCRIPT_DIR}"
echo "====== build Hesai SDK (3403) success ======"
ls -l "${BUILD_DIR}/libhesai_sdk_wrapper.so" "${BUILD_DIR}/libhesai/liblog_lib.so" 2>/dev/null \
    || echo "请检查 ${BUILD_DIR}/ 目录产物"