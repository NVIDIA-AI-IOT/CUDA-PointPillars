# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required(VERSION 2.8.7)

# ---- 目标平台自动检测 & 工具链自动发现：海思3403 交叉编译 Docker vs NVIDIA 盒子 ----
option(BUILD_3403 "Build for HiSilicon 3403 SVP-NPU (cross compile)" OFF)
if(NOT DEFINED CMAKE_C_COMPILER AND NOT DEFINED CMAKE_CXX_COMPILER)
    find_program(HISI_GCC NAMES aarch64-mix210-linux-gcc
        PATHS /opt/linux/x86-arm/aarch64-mix210-linux/bin)
    find_program(HISI_GXX NAMES aarch64-mix210-linux-g++
        PATHS /opt/linux/x86-arm/aarch64-mix210-linux/bin)
    if(HISI_GCC AND HISI_GXX)
        set(CMAKE_C_COMPILER   "${HISI_GCC}" CACHE FILEPATH "HiSilicon 3403 cross C compiler" FORCE)
        set(CMAKE_CXX_COMPILER "${HISI_GXX}" CACHE FILEPATH "HiSilicon 3403 cross C++ compiler" FORCE)
        set(BUILD_3403 ON CACHE BOOL "HiSilicon 3403 cross build" FORCE)
        message(STATUS "[PointPillars] 检测到海思交叉工具链: ${HISI_GXX}")
    endif()
endif()

# 兜底：编译器名带 aarch64 前缀也识别为 3403（兼容显式传编译器的写法）
get_filename_component(_CXX_BASENAME "${CMAKE_CXX_COMPILER}" NAME)
if(_CXX_BASENAME MATCHES "aarch64-mix210" OR _CXX_BASENAME MATCHES "aarch64-linux")
    set(BUILD_3403 ON CACHE BOOL "HiSilicon 3403 cross build" FORCE)
endif()

project(pointpillar)
set(CMAKE_BUILD_PYTHON $ENV{USE_Python})
set(CMAKE_BUILD_TYPE "Release")
# set(CMAKE_BUILD_TYPE "Debug")
set(arch ${CMAKE_HOST_SYSTEM_PROCESSOR})

set(CMAKE_CXX_FLAGS_RELEASE "-std=c++17 -Wextra -Wall -Wno-missing-field-initializers -Wno-deprecated-declarations -O3")
set(CMAKE_CXX_FLAGS_DEBUG   "-std=c++17 -O0 -g")

if(BUILD_3403)
    # ---- 3403：不编译任何 CUDA/TensorRT，构建 receiver-inno / receiver-hsai / pointpillar（NPU 推理）----
    add_definitions(-DUSE_HISI_3403)
    add_definitions(-DPOINTPILLAR_DEFAULT_MODEL="../model/pointpillar_hi3403_ss928v100.om")
    set(HISI_SDK "/opt/hisilicon/SS928V100_SDK_V2.0.2.2/smp/a55_linux/mpp/out")
    include_directories(
        ${HISI_SDK}/include/svp_npu
        src
        src/pointpillar
    )
    link_directories(
        ${HISI_SDK}/lib/svp_npu
        ${HISI_SDK}/lib
    )

    set(DETECT_FILES_3403
        src/detect/process.cpp
        src/detect/snowflake.cpp
        src/detect/tracking.cpp
        src/detect/config.cpp
        src/detect/http_server.cpp
    )

    set(PP3403_CORE src/pointpillar/pp3403_core.cpp)

    add_executable(receiver-inno
        src/receiver-inno.cpp
        src/pointpillar/pointpillar_3403.cpp
        ${PP3403_CORE}
        ${DETECT_FILES_3403}
    )
    target_include_directories(receiver-inno
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/Lidar/inno-lidar/apps/example
        ${CMAKE_CURRENT_SOURCE_DIR}/Lidar/inno-lidar
        ${CMAKE_CURRENT_SOURCE_DIR}/libhv-1.3.3/build/include
        src/include
    )
    target_link_directories(receiver-inno
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/Lidar/inno-lidar/apps/example
        ${CMAKE_CURRENT_SOURCE_DIR}/Lidar/inno-lidar/lib
        ${CMAKE_CURRENT_SOURCE_DIR}/libhv-1.3.3/build/lib
    )
    target_link_libraries(receiver-inno
        svp_acl
        securec
        protobuf-c
        inno_sdk_wrapper
        innolidarsdkclient
        innolidarsdkcommon
        innolidarutils
        hv
        pthread
    )

    add_executable(receiver-hsai
        src/receiver-hsai.cpp
        src/pointpillar/pointpillar_3403.cpp
        ${PP3403_CORE}
        ${DETECT_FILES_3403}
    )
    target_include_directories(receiver-hsai
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/Lidar/HesaiLidar_SDK_2.0/sdk
        ${CMAKE_CURRENT_SOURCE_DIR}/libhv-1.3.3/build/include
        src/include
    )
    target_link_directories(receiver-hsai
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/Lidar/HesaiLidar_SDK_2.0/build
        ${CMAKE_CURRENT_SOURCE_DIR}/Lidar/HesaiLidar_SDK_2.0/build/libhesai
        ${CMAKE_CURRENT_SOURCE_DIR}/libhv-1.3.3/build/lib
    )
    target_link_libraries(receiver-hsai
        svp_acl
        securec
        protobuf-c
        hesai_sdk_wrapper
        log_lib
        hv
        pthread
    )

    add_executable(pointpillar
        src/main.cpp
        src/pointpillar/pointpillar_3403.cpp
        ${PP3403_CORE}
    )
    target_link_libraries(pointpillar
        svp_acl
        securec
        protobuf-c
        pthread
    )
else()
    # ---- NVIDIA CUDA + TensorRT 原有构建 ----
    add_definitions(-DPOINTPILLAR_DEFAULT_MODEL="../model/pointpillar.plan")
    find_package(CUDA REQUIRED)

    set(CUDA_NVCC_FLAGS_RELEASE "-Werror=all-warnings -Xcompiler -std=c++17,-Wextra,-Wall,-Wno-deprecated-declarations,-O3")
    set(CUDA_NVCC_FLAGS_DEBUG   "-std=c++17 -O0 -g")

    set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS}
        -gencode arch=compute_$ENV{CUDASM},code=compute_$ENV{CUDASM}
    )

    # Linker flags to handle missing NVDLA compiler library (may be optional on Jetson)
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,--allow-shlib-undefined")
    set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -Wl,--allow-shlib-undefined")

    include_directories(
        $ENV{CUDA_Inc}
        $ENV{TensorRT_Inc}
        src
        src/pointpillar
    )

    link_directories(
        $ENV{CUDA_Lib}
        $ENV{TensorRT_Lib}
        /usr/lib/aarch64-linux-gnu/nvidia
        build
    )

    file(GLOB_RECURSE CORE_FILES
        src/pointpillar/*.cu
        src/pointpillar/*.cpp
        src/common/tensor.cu
        src/common/tensorrt.cpp
    )

    ####################### libpointpillar_core.so ##########################
    cuda_add_library(pointpillar_core SHARED
        ${CORE_FILES}
    )


    target_link_libraries(pointpillar_core
        libnvinfer.so
        nvdla_runtime
    )

    # Set RPATH for runtime library search
    set_target_properties(pointpillar_core PROPERTIES
        INSTALL_RPATH "/usr/lib/aarch64-linux-gnu/nvidia"
        BUILD_WITH_INSTALL_RPATH TRUE
    )

    # Create a version of pointpillar_core with old ABI for receiver-inno
    cuda_add_library(pointpillar_core_inno SHARED
        ${CORE_FILES}
    )

    # Ensure pointpillar_core_inno builds after pointpillar_core to avoid file conflicts
    add_dependencies(pointpillar_core_inno pointpillar_core)

    target_link_libraries(pointpillar_core_inno
        libnvinfer.so
        nvdla_runtime
    )

    # Set RPATH for runtime library search
    set_target_properties(pointpillar_core_inno PROPERTIES
        INSTALL_RPATH "/usr/lib/aarch64-linux-gnu/nvidia"
        BUILD_WITH_INSTALL_RPATH TRUE
    )
    #######################################################################


    ####################### pointpillar program #############################
    cuda_add_executable(pointpillar
        src/main.cpp
    )

    target_link_libraries(pointpillar
        pointpillar_core
        nvdla_runtime
    )

    # Ensure pointpillar builds after pointpillar_core
    add_dependencies(pointpillar pointpillar_core)

    # Set RPATH for runtime library search
    set_target_properties(pointpillar PROPERTIES
        INSTALL_RPATH "/usr/lib/aarch64-linux-gnu/nvidia"
        BUILD_WITH_INSTALL_RPATH TRUE
    )
    #######################################################################

    file(GLOB_RECURSE DETECT_FILES
        src/detect/*.hpp
        src/detect/*.cpp
        src/detect/*.cu
    )
    ####################### receiver-hsai program #############################


    cuda_add_executable(receiver-hsai
        src/receiver-hsai.cpp
        ${DETECT_FILES}
    )
    target_include_directories(receiver-hsai
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/Lidar/HesaiLidar_SDK_2.0/sdk
        ${CMAKE_CURRENT_SOURCE_DIR}/libhv-1.3.3/build/include
        src/include
    )
    target_link_directories(receiver-hsai
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/Lidar/HesaiLidar_SDK_2.0/build
        ${CMAKE_CURRENT_SOURCE_DIR}/libhv-1.3.3/build/lib
    )

    target_link_libraries(receiver-hsai
        pointpillar_core
        nvdla_runtime
        hesai_sdk_wrapper
        hv
    )

    # Ensure receiver-hsai builds after pointpillar_core
    add_dependencies(receiver-hsai pointpillar_core)

    # Set RPATH for runtime library search
    set_target_properties(receiver-hsai PROPERTIES
        INSTALL_RPATH "/usr/lib/aarch64-linux-gnu/nvidia"
        BUILD_WITH_INSTALL_RPATH TRUE
    )
    #######################################################################


    ####################### receiver-inno program #############################

    cuda_add_executable(receiver-inno
        src/receiver-inno.cpp
        ${DETECT_FILES}
    )
    target_include_directories(receiver-inno
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/Lidar/inno-lidar/apps/example
        ${CMAKE_CURRENT_SOURCE_DIR}/Lidar/inno-lidar
        ${CMAKE_CURRENT_SOURCE_DIR}/libhv-1.3.3/build/include
        src/include
    )
    target_link_directories(receiver-inno
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/Lidar/inno-lidar/build_unix/apps/example
        ${CMAKE_CURRENT_SOURCE_DIR}/Lidar/inno-lidar/lib
        ${CMAKE_CURRENT_SOURCE_DIR}/libhv-1.3.3/build/lib
    )

    target_link_libraries(receiver-inno
        pointpillar_core_inno
        nvdla_runtime
        inno_sdk_wrapper
        hv
        pthread
    )

    # Ensure receiver-inno builds after pointpillar_core_inno
    add_dependencies(receiver-inno pointpillar_core_inno)

    # Set RPATH for runtime library search
    set_target_properties(receiver-inno PROPERTIES
        INSTALL_RPATH "/usr/lib/aarch64-linux-gnu/nvidia"
        BUILD_WITH_INSTALL_RPATH TRUE
    )
    #######################################################################
endif()

####################### Installation #############################
# Set installation prefix (use FORCE to override cached value if not specified via command line)
if(NOT DEFINED CMAKE_INSTALL_PREFIX OR CMAKE_INSTALL_PREFIX STREQUAL "/usr/local")
    set(CMAKE_INSTALL_PREFIX "/app/point_cloud_detect" CACHE PATH "Installation directory" FORCE)
endif()

# Install executables
install(TARGETS receiver-hsai receiver-inno
    RUNTIME DESTINATION bin
)

# Install shared libraries (pointpillar_core* 仅在 NVIDIA 构建下生成)
if(NOT BUILD_3403)
    install(TARGETS pointpillar_core pointpillar_core_inno
        LIBRARY DESTINATION lib
    )
endif()

# Install Hesai SDK wrapper library
install(FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/Lidar/HesaiLidar_SDK_2.0/build/libhesai_sdk_wrapper.so
    DESTINATION lib
    OPTIONAL
)

# Install Inno SDK wrapper library（3403 交叉编译时 apps/example/CMakeLists.txt 把产物
# 直接输出到源码目录 apps/example，而不是 build_3403/apps/example）
if(BUILD_3403)
    set(INNO_SDK_WRAPPER_SO ${CMAKE_CURRENT_SOURCE_DIR}/Lidar/inno-lidar/apps/example/libinno_sdk_wrapper.so)
else()
    set(INNO_SDK_WRAPPER_SO ${CMAKE_CURRENT_SOURCE_DIR}/Lidar/inno-lidar/build_unix/apps/example/libinno_sdk_wrapper.so)
endif()
install(FILES
    ${INNO_SDK_WRAPPER_SO}
    DESTINATION lib
    OPTIONAL
)

# Install Inno SDK 运行库（wrapper / receiver-inno 依赖的 soname：*.so.3）
set(INNO_LIB_DIR ${CMAKE_CURRENT_SOURCE_DIR}/Lidar/inno-lidar/lib)
install(FILES
    ${INNO_LIB_DIR}/libinnolidarsdkclient.so.3.102.6
    ${INNO_LIB_DIR}/libinnolidarsdkcommon.so.3.102.6
    ${INNO_LIB_DIR}/libinnolidarutils.so.3.102.6
    DESTINATION lib
    OPTIONAL
)
install(CODE "
  foreach(_lib innolidarsdkclient innolidarsdkcommon innolidarutils)
    execute_process(COMMAND \"${CMAKE_COMMAND}\" -E create_symlink
      lib\${_lib}.so.3.102.6
      \"\${CMAKE_INSTALL_PREFIX}/lib/lib\${_lib}.so.3\")
  endforeach()
")

# Install libhv
install(FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/libhv-1.3.3/build/lib/libhv.so
    DESTINATION lib
    OPTIONAL
)

# Install configuration files
install(FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/config-hsai.json
    ${CMAKE_CURRENT_SOURCE_DIR}/config-inno.json
    DESTINATION config
)

# Install model file (按平台安装)
if(BUILD_3403)
    install(FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/model/pointpillar_hi3403_ss928v100.om
        DESTINATION model
        OPTIONAL
    )
else()
    install(FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/model/pointpillar.plan
        DESTINATION model
        OPTIONAL
    )
endif()

# Create installation directory if it doesn't exist
install(CODE "file(MAKE_DIRECTORY \"${CMAKE_INSTALL_PREFIX}/bin\")")
install(CODE "file(MAKE_DIRECTORY \"${CMAKE_INSTALL_PREFIX}/lib\")")
install(CODE "file(MAKE_DIRECTORY \"${CMAKE_INSTALL_PREFIX}/config\")")
install(CODE "file(MAKE_DIRECTORY \"${CMAKE_INSTALL_PREFIX}/model\")")
#######################################################################