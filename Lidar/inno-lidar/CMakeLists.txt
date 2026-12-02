cmake_minimum_required(VERSION 3.0)
project(inno_clientsdk)

option(HISI_CROSS "Cross compile for HiSilicon 3403" OFF)

add_subdirectory(src)

if(NOT MAKE_SHARED OR HISI_CROSS)
    if(EXISTS "${CMAKE_SOURCE_DIR}/apps/example")
        add_subdirectory(apps/example)
    endif()

    if(NOT HISI_CROSS AND EXISTS "${CMAKE_SOURCE_DIR}/apps/tools/get_pcd/")
        add_subdirectory(apps/tools/get_pcd)
    endif()

    # 3403 交叉编译也要产出 get_pcd（供 Lidar_config_web 抽帧用）
    if(HISI_CROSS AND EXISTS "${CMAKE_SOURCE_DIR}/apps/tools/get_pcd/")
        add_subdirectory(apps/tools/get_pcd)
    endif()
endif()
