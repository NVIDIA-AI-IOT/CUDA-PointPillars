/*
 * 3403 单模型（pointpillar_hi3403_ss928v100）预处理与后处理。
 * 移植自参考实现（参考/pointpillar_core.cpp），仅保留算法部分，不依赖 HiSilicon SDK。
 */
#ifndef PP3403_CORE_HPP
#define PP3403_CORE_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace pointpillar {
namespace pp3403 {

constexpr std::size_t kMaxPillars = 10000;
constexpr std::size_t kMaxPointsPerPillar = 32;
constexpr std::size_t kInputFeatures = 10;
constexpr std::size_t kGridX = 432;
constexpr std::size_t kGridY = 496;
constexpr std::size_t kOutputWidth = 216;
constexpr std::size_t kOutputHeight = 248;
constexpr std::size_t kAnchorsPerCell = 2;

struct Point {
    float x;
    float y;
    float z;
    float intensity;
};

struct Pillar {
    std::array<Point, kMaxPointsPerPillar> points{};
    std::size_t count = 0;
    std::int32_t z_index = 0;
    std::int32_t y_index = 0;
    std::int32_t x_index = 0;
};

struct VoxelizedFrame {
    std::vector<Pillar> pillars;
    std::size_t raw_points = 0;
    std::size_t in_range_points = 0;
    std::size_t points_clipped_at_32 = 0;
    std::size_t points_dropped_after_max_pillars = 0;
};

struct MutableTensorView {
    void* data = nullptr;
    std::size_t size = 0;
    std::size_t stride = 0;
    std::vector<std::int64_t> dims;
};

struct ConstTensorView {
    const void* data = nullptr;
    std::size_t size = 0;
    std::size_t stride = 0;
    std::vector<std::int64_t> dims;
};

struct Detection {
    int class_id = 0;
    float score = 0.0F;
    float x = 0.0F;
    float y = 0.0F;
    float z = 0.0F;
    float dx = 0.0F;
    float dy = 0.0F;
    float dz = 0.0F;
    float yaw = 0.0F;
};

struct PostprocessConfig {
    float score_threshold = 0.1F;
    float nms_threshold = 0.01F;
    std::size_t nms_pre_max_size = 4096;
    std::size_t nms_post_max_size = 500;
};

// 从内存点云（x,y,z,intensity float32 连续存储）体素化
VoxelizedFrame voxelize_points(const float* points, std::size_t num_points);

// 按 stride 逐行写入模型输入（voxels / voxel_idxs / voxel_num）
void write_model_inputs(const VoxelizedFrame& frame,
                        MutableTensorView voxels,
                        MutableTensorView voxel_indices,
                        MutableTensorView voxel_count);

std::vector<Detection> postprocess(const ConstTensorView& cls,
                                   const ConstTensorView& boxes,
                                   const ConstTensorView& directions,
                                   const PostprocessConfig& config = {});

}  // namespace pp3403
}  // namespace pointpillar

#endif  // PP3403_CORE_HPP
