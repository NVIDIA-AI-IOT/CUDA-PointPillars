#!/usr/bin/env python3
import sys
sys.path.insert(0, "/home/nvidia/zser/Lidar_config_web")
from backend import lidar_frames

print("imported", flush=True)
lidar_frames.set_source(
    "file",
    path="/home/nvidia/zser/Lidar_config_web/tools/get_pcd/2.inno_pc",
    frame_count=3,
)
print("capturing...", flush=True)
out = lidar_frames.capture_frames(3)
print(out, flush=True)
