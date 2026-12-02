#!/bin/bash
# ============================================================================
# build_nvidia.sh — Hesai SDK 编译脚本 (NVIDIA 盒子 / 本机 host 环境)
#
# 使用方式:
#   ./build_nvidia.sh
#
# 说明:
#   - 优先使用 /usr/local/gcc-12.2.0 下的 gcc/g++ (不存在则回落系统默认编译器)
#   - 会编译 pybind11/python 模块、sample/multi_test/example_usage 等 host 目标
#   - 产物生成在 build/ 目录, 不执行 install
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

GCC_ROOT="/usr/local/gcc-12.2.0"
BUILD_DIR="build"

# 编译器选择: 优先 gcc-12.2.0, 否则系统默认
if [ -x "${GCC_ROOT}/bin/gcc" ] && [ -x "${GCC_ROOT}/bin/g++" ]; then
    CC="${GCC_ROOT}/bin/gcc"
    CXX="${GCC_ROOT}/bin/g++"
    echo "[build_nvidia] 使用 gcc-12.2.0 工具链"
else
    CC="gcc"
    CXX="g++"
    echo "[build_nvidia] 使用系统默认编译器"
fi

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="${CC}" \
    -DCMAKE_CXX_COMPILER="${CXX}" \
    ..

make -j"$(nproc)"

cd "${SCRIPT_DIR}"
echo "====== build Hesai SDK (NVIDIA) success ======"
ls -l "${BUILD_DIR}/libhesai_sdk_wrapper.so" "${BUILD_DIR}/libhesai/liblog_lib.so" 2>/dev/null \
    || echo "请检查 ${BUILD_DIR}/ 目录产物"