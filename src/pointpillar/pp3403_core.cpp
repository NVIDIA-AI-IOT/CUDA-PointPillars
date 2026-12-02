/*
 * 3403 单模型预处理与后处理实现。
 * 移植自参考实现（参考/pointpillar_core.cpp），保持数值逻辑一致：
 * 体素化 -> 10 维特征 -> 按 stride 写输入；NHWC 输出解码 -> 方向修正 -> 旋转 NMS。
 */
#include "pp3403_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace pointpillar {
namespace pp3403 {
namespace {

constexpr double kXMin = 0.0;
constexpr double kYMin = -39.68;
constexpr double kZMin = -3.0;
constexpr double kXMax = 69.12;
constexpr double kYMax = 39.68;
constexpr double kZMax = 1.0;
constexpr double kVoxelX = 0.16;
constexpr double kVoxelY = 0.16;
constexpr double kVoxelZ = 4.0;

constexpr double kAnchorDx = 3.9;
constexpr double kAnchorDy = 1.6;
constexpr double kAnchorDz = 1.56;
constexpr double kAnchorBottom = -1.78;
constexpr double kAnchorRotation0 = 0.0;
constexpr double kAnchorRotation1 = 1.57;
constexpr double kDirectionOffset = 0.78539;
constexpr double kDirectionLimitOffset = 0.0;
constexpr double kPi = 3.14159265358979323846264338327950288;

struct TensorLayout {
    std::size_t rows = 0;
    std::size_t columns = 0;
    std::size_t stride = 0;
};

std::string shape_string(const std::vector<std::int64_t>& dims) {
    std::ostringstream stream;
    stream << '[';
    for (std::size_t i = 0; i < dims.size(); ++i) {
        if (i != 0) {
            stream << ',';
        }
        stream << dims[i];
    }
    stream << ']';
    return stream.str();
}

bool matches_shape(const std::vector<std::int64_t>& actual,
                   const std::vector<std::int64_t>& expected) {
    if (actual == expected) {
        return true;
    }
    if (actual.size() != expected.size() + 1 || actual.front() != 1) {
        return false;
    }
    return std::equal(expected.begin(), expected.end(), actual.begin() + 1);
}

TensorLayout tensor_layout(const std::vector<std::int64_t>& dims,
                           std::size_t stride,
                           std::size_t size,
                           const char* label) {
    if (dims.empty()) {
        throw std::runtime_error(std::string(label) + ": empty tensor shape");
    }
    std::size_t rows = 1;
    for (std::size_t i = 0; i + 1 < dims.size(); ++i) {
        if (dims[i] <= 0) {
            throw std::runtime_error(std::string(label) + ": invalid tensor shape " +
                                     shape_string(dims));
        }
        rows *= static_cast<std::size_t>(dims[i]);
    }
    if (dims.back() <= 0) {
        throw std::runtime_error(std::string(label) + ": invalid tensor shape " +
                                 shape_string(dims));
    }
    const std::size_t columns = static_cast<std::size_t>(dims.back());
    const std::size_t logical_bytes = columns * sizeof(float);
    if (stride == 0) {
        stride = logical_bytes;
    }
    if (stride < logical_bytes) {
        throw std::runtime_error(std::string(label) + ": stride is smaller than a logical row");
    }
    const std::size_t required = rows == 0 ? 0 : (rows - 1) * stride + logical_bytes;
    if (size < required) {
        throw std::runtime_error(std::string(label) + ": buffer is too small for shape/stride");
    }
    return {rows, columns, stride};
}

float* mutable_row(MutableTensorView& tensor,
                   const TensorLayout& layout,
                   std::size_t row) {
    auto* bytes = static_cast<unsigned char*>(tensor.data);
    return reinterpret_cast<float*>(bytes + row * layout.stride);
}

const float* const_row(const ConstTensorView& tensor,
                       const TensorLayout& layout,
                       std::size_t row) {
    const auto* bytes = static_cast<const unsigned char*>(tensor.data);
    return reinterpret_cast<const float*>(bytes + row * layout.stride);
}

float sigmoid(float value) {
    if (value >= 0.0F) {
        const float exponential = std::exp(-value);
        return 1.0F / (1.0F + exponential);
    }
    const float exponential = std::exp(value);
    return exponential / (1.0F + exponential);
}

double limit_period(double value, double offset, double period) {
    return value - std::floor(value / period + offset) * period;
}

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

double cross(const Vec2& a, const Vec2& b) {
    return a.x * b.y - a.y * b.x;
}

Vec2 subtract(const Vec2& a, const Vec2& b) {
    return {a.x - b.x, a.y - b.y};
}

std::array<Vec2, 4> rectangle_corners(const Detection& box) {
    const double half_x = static_cast<double>(box.dx) * 0.5;
    const double half_y = static_cast<double>(box.dy) * 0.5;
    const double cosine = std::cos(static_cast<double>(box.yaw));
    const double sine = std::sin(static_cast<double>(box.yaw));
    const std::array<Vec2, 4> local{{
        {half_x, half_y},
        {-half_x, half_y},
        {-half_x, -half_y},
        {half_x, -half_y},
    }};
    std::array<Vec2, 4> result{};
    for (std::size_t i = 0; i < local.size(); ++i) {
        result[i].x = static_cast<double>(box.x) + local[i].x * cosine - local[i].y * sine;
        result[i].y = static_cast<double>(box.y) + local[i].x * sine + local[i].y * cosine;
    }
    return result;
}

bool inside_edge(const Vec2& point, const Vec2& start, const Vec2& end) {
    return cross(subtract(end, start), subtract(point, start)) >= -1.0e-9;
}

Vec2 line_intersection(const Vec2& segment_start,
                       const Vec2& segment_end,
                       const Vec2& edge_start,
                       const Vec2& edge_end) {
    const Vec2 segment = subtract(segment_end, segment_start);
    const Vec2 edge = subtract(edge_end, edge_start);
    const double denominator = cross(segment, edge);
    if (std::abs(denominator) < 1.0e-12) {
        return segment_end;
    }
    const double t = cross(subtract(edge_start, segment_start), edge) / denominator;
    return {segment_start.x + t * segment.x, segment_start.y + t * segment.y};
}

double polygon_area(const std::vector<Vec2>& polygon) {
    if (polygon.size() < 3) {
        return 0.0;
    }
    double twice_area = 0.0;
    for (std::size_t i = 0; i < polygon.size(); ++i) {
        const Vec2& current = polygon[i];
        const Vec2& next = polygon[(i + 1) % polygon.size()];
        twice_area += current.x * next.y - current.y * next.x;
    }
    return std::abs(twice_area) * 0.5;
}

double intersection_area(const std::array<Vec2, 4>& subject,
                         const std::array<Vec2, 4>& clipper) {
    std::vector<Vec2> polygon(subject.begin(), subject.end());
    for (std::size_t edge_index = 0; edge_index < clipper.size(); ++edge_index) {
        if (polygon.empty()) {
            return 0.0;
        }
        const Vec2 edge_start = clipper[edge_index];
        const Vec2 edge_end = clipper[(edge_index + 1) % clipper.size()];
        std::vector<Vec2> input = std::move(polygon);
        polygon.clear();
        Vec2 previous = input.back();
        bool previous_inside = inside_edge(previous, edge_start, edge_end);
        for (const Vec2& current : input) {
            const bool current_inside = inside_edge(current, edge_start, edge_end);
            if (current_inside != previous_inside) {
                polygon.push_back(line_intersection(previous, current, edge_start, edge_end));
            }
            if (current_inside) {
                polygon.push_back(current);
            }
            previous = current;
            previous_inside = current_inside;
        }
    }
    return polygon_area(polygon);
}

struct Candidate {
    Detection detection;
    std::array<Vec2, 4> corners{};
    double min_x = 0.0;
    double max_x = 0.0;
    double min_y = 0.0;
    double max_y = 0.0;
    double area = 0.0;
};

Candidate make_candidate(const Detection& detection) {
    Candidate result;
    result.detection = detection;
    result.corners = rectangle_corners(detection);
    result.min_x = result.max_x = result.corners[0].x;
    result.min_y = result.max_y = result.corners[0].y;
    for (const Vec2& corner : result.corners) {
        result.min_x = std::min(result.min_x, corner.x);
        result.max_x = std::max(result.max_x, corner.x);
        result.min_y = std::min(result.min_y, corner.y);
        result.max_y = std::max(result.max_y, corner.y);
    }
    result.area = static_cast<double>(detection.dx) * static_cast<double>(detection.dy);
    return result;
}

double rotated_iou(const Candidate& first, const Candidate& second) {
    if (first.max_x < second.min_x || second.max_x < first.min_x ||
        first.max_y < second.min_y || second.max_y < first.min_y) {
        return 0.0;
    }
    const double overlap = intersection_area(first.corners, second.corners);
    if (overlap <= 0.0) {
        return 0.0;
    }
    const double union_area = first.area + second.area - overlap;
    return union_area > 0.0 ? overlap / union_area : 0.0;
}

bool finite_detection(const Detection& value) {
    return std::isfinite(value.score) && std::isfinite(value.x) &&
           std::isfinite(value.y) && std::isfinite(value.z) &&
           std::isfinite(value.dx) && std::isfinite(value.dy) &&
           std::isfinite(value.dz) && std::isfinite(value.yaw) &&
           value.dx > 0.0F && value.dy > 0.0F && value.dz > 0.0F;
}

}  // namespace

VoxelizedFrame voxelize_points(const float* points, std::size_t num_points) {
    static_assert(sizeof(float) == 4, "PointPillar input requires 32-bit float");
    static_assert(sizeof(Point) == 16, "Point records must be four packed float32 values");

    VoxelizedFrame result;
    if (points == nullptr || num_points == 0) {
        return result;
    }
    result.raw_points = num_points;
    result.pillars.reserve(std::min<std::size_t>(num_points, kMaxPillars));
    std::unordered_map<std::int32_t, std::size_t> lookup;
    lookup.reserve(kMaxPillars);

    for (std::size_t index = 0; index < num_points; ++index) {
        Point point;
        std::memcpy(&point, points + index * 4, sizeof(Point));
        if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
            !std::isfinite(point.z) || !std::isfinite(point.intensity)) {
            continue;
        }
        if (!(point.x >= kXMin && point.x < kXMax &&
              point.y >= kYMin && point.y < kYMax &&
              point.z >= kZMin && point.z < kZMax)) {
            continue;
        }

        const auto x_index = static_cast<std::int32_t>(
            std::floor((static_cast<double>(point.x) - kXMin) / kVoxelX));
        const auto y_index = static_cast<std::int32_t>(
            std::floor((static_cast<double>(point.y) - kYMin) / kVoxelY));
        const auto z_index = static_cast<std::int32_t>(
            std::floor((static_cast<double>(point.z) - kZMin) / kVoxelZ));
        if (x_index < 0 || x_index >= static_cast<std::int32_t>(kGridX) ||
            y_index < 0 || y_index >= static_cast<std::int32_t>(kGridY) ||
            z_index != 0) {
            continue;
        }

        ++result.in_range_points;
        const std::int32_t key = (z_index * static_cast<std::int32_t>(kGridY) + y_index) *
                                 static_cast<std::int32_t>(kGridX) + x_index;
        auto iterator = lookup.find(key);
        if (iterator == lookup.end()) {
            if (result.pillars.size() >= kMaxPillars) {
                ++result.points_dropped_after_max_pillars;
                continue;
            }
            lookup.emplace(key, result.pillars.size());
            result.pillars.emplace_back();
            Pillar& pillar = result.pillars.back();
            pillar.z_index = z_index;
            pillar.y_index = y_index;
            pillar.x_index = x_index;
            iterator = lookup.find(key);
        }

        Pillar& pillar = result.pillars[iterator->second];
        if (pillar.count < kMaxPointsPerPillar) {
            pillar.points[pillar.count++] = point;
        } else {
            ++result.points_clipped_at_32;
        }
    }
    return result;
}

void write_model_inputs(const VoxelizedFrame& frame,
                        MutableTensorView voxels,
                        MutableTensorView voxel_indices,
                        MutableTensorView voxel_count) {
    if (!voxels.data || !voxel_indices.data || !voxel_count.data) {
        throw std::runtime_error("one or more model input buffers are null");
    }
    if (!matches_shape(voxels.dims, {static_cast<std::int64_t>(kMaxPillars),
                                      static_cast<std::int64_t>(kMaxPointsPerPillar),
                                      static_cast<std::int64_t>(kInputFeatures)})) {
        throw std::runtime_error("unexpected voxels shape: " + shape_string(voxels.dims));
    }
    if (!matches_shape(voxel_indices.dims, {static_cast<std::int64_t>(kMaxPillars), 4})) {
        throw std::runtime_error("unexpected voxel_idxs shape: " +
                                 shape_string(voxel_indices.dims));
    }
    if (!matches_shape(voxel_count.dims, {1})) {
        throw std::runtime_error("unexpected voxel_num shape: " + shape_string(voxel_count.dims));
    }
    if (frame.pillars.size() > kMaxPillars) {
        throw std::runtime_error("voxelized frame exceeds model pillar capacity");
    }

    TensorLayout voxel_layout = tensor_layout(voxels.dims, voxels.stride, voxels.size, "voxels");
    TensorLayout index_layout = tensor_layout(voxel_indices.dims, voxel_indices.stride,
                                              voxel_indices.size, "voxel_idxs");
    TensorLayout count_layout = tensor_layout(voxel_count.dims, voxel_count.stride,
                                              voxel_count.size, "voxel_num");
    if (voxel_layout.columns != kInputFeatures ||
        voxel_layout.rows != kMaxPillars * kMaxPointsPerPillar ||
        index_layout.columns != 4 || index_layout.rows != kMaxPillars ||
        count_layout.columns != 1 || count_layout.rows != 1) {
        throw std::runtime_error("input tensor layout does not match exported PointPillar model");
    }

    std::memset(voxels.data, 0, voxels.size);
    std::memset(voxel_indices.data, 0, voxel_indices.size);
    std::memset(voxel_count.data, 0, voxel_count.size);

    const double x_offset = kXMin + kVoxelX * 0.5;
    const double y_offset = kYMin + kVoxelY * 0.5;
    const double z_offset = kZMin + kVoxelZ * 0.5;
    for (std::size_t pillar_index = 0; pillar_index < frame.pillars.size(); ++pillar_index) {
        const Pillar& pillar = frame.pillars[pillar_index];
        if (pillar.count == 0) {
            continue;
        }
        double mean_x = 0.0;
        double mean_y = 0.0;
        double mean_z = 0.0;
        for (std::size_t point_index = 0; point_index < pillar.count; ++point_index) {
            mean_x += static_cast<double>(pillar.points[point_index].x);
            mean_y += static_cast<double>(pillar.points[point_index].y);
            mean_z += static_cast<double>(pillar.points[point_index].z);
        }
        mean_x /= static_cast<double>(pillar.count);
        mean_y /= static_cast<double>(pillar.count);
        mean_z /= static_cast<double>(pillar.count);

        const double center_x = static_cast<double>(pillar.x_index) * kVoxelX + x_offset;
        const double center_y = static_cast<double>(pillar.y_index) * kVoxelY + y_offset;
        const double center_z = static_cast<double>(pillar.z_index) * kVoxelZ + z_offset;
        float* coordinate_row = mutable_row(voxel_indices, index_layout, pillar_index);
        coordinate_row[0] = 0.0F;
        coordinate_row[1] = static_cast<float>(pillar.z_index);
        coordinate_row[2] = static_cast<float>(pillar.y_index);
        coordinate_row[3] = static_cast<float>(pillar.x_index);

        for (std::size_t point_index = 0; point_index < pillar.count; ++point_index) {
            const Point& point = pillar.points[point_index];
            const std::size_t row_index = pillar_index * kMaxPointsPerPillar + point_index;
            float* features = mutable_row(voxels, voxel_layout, row_index);
            features[0] = point.x;
            features[1] = point.y;
            features[2] = point.z;
            features[3] = point.intensity;
            features[4] = static_cast<float>(static_cast<double>(point.x) - mean_x);
            features[5] = static_cast<float>(static_cast<double>(point.y) - mean_y);
            features[6] = static_cast<float>(static_cast<double>(point.z) - mean_z);
            features[7] = static_cast<float>(static_cast<double>(point.x) - center_x);
            features[8] = static_cast<float>(static_cast<double>(point.y) - center_y);
            features[9] = static_cast<float>(static_cast<double>(point.z) - center_z);
        }
    }
    mutable_row(voxel_count, count_layout, 0)[0] = static_cast<float>(frame.pillars.size());
}

std::vector<Detection> postprocess(const ConstTensorView& cls,
                                   const ConstTensorView& boxes,
                                   const ConstTensorView& directions,
                                   const PostprocessConfig& config) {
    if (!(config.score_threshold >= 0.0F && config.score_threshold <= 1.0F) ||
        !(config.nms_threshold >= 0.0F && config.nms_threshold <= 1.0F) ||
        config.nms_pre_max_size == 0 || config.nms_post_max_size == 0) {
        throw std::runtime_error("invalid postprocess configuration");
    }
    const std::vector<std::int64_t> cls_shape{1, static_cast<std::int64_t>(kOutputHeight),
                                              static_cast<std::int64_t>(kOutputWidth), 2};
    const std::vector<std::int64_t> box_shape{1, static_cast<std::int64_t>(kOutputHeight),
                                              static_cast<std::int64_t>(kOutputWidth), 14};
    const std::vector<std::int64_t> dir_shape{1, static_cast<std::int64_t>(kOutputHeight),
                                              static_cast<std::int64_t>(kOutputWidth), 4};
    if (cls.dims != cls_shape || boxes.dims != box_shape || directions.dims != dir_shape) {
        throw std::runtime_error("unexpected model output shapes: cls=" + shape_string(cls.dims) +
                                 " box=" + shape_string(boxes.dims) +
                                 " dir=" + shape_string(directions.dims));
    }
    TensorLayout cls_layout = tensor_layout(cls.dims, cls.stride, cls.size, "cls_preds");
    TensorLayout box_layout = tensor_layout(boxes.dims, boxes.stride, boxes.size, "box_preds");
    TensorLayout dir_layout = tensor_layout(directions.dims, directions.stride,
                                            directions.size, "dir_cls_preds");

    std::vector<Candidate> candidates;
    candidates.reserve(kOutputHeight * kOutputWidth);
    const double x_stride = (kXMax - kXMin) / static_cast<double>(kOutputWidth - 1);
    const double y_stride = (kYMax - kYMin) / static_cast<double>(kOutputHeight - 1);
    const double anchor_z = kAnchorBottom + kAnchorDz * 0.5;
    const double diagonal = std::sqrt(kAnchorDx * kAnchorDx + kAnchorDy * kAnchorDy);

    for (std::size_t y_index = 0; y_index < kOutputHeight; ++y_index) {
        for (std::size_t x_index = 0; x_index < kOutputWidth; ++x_index) {
            const std::size_t row_index = y_index * kOutputWidth + x_index;
            const float* cls_row = const_row(cls, cls_layout, row_index);
            const float* box_row = const_row(boxes, box_layout, row_index);
            const float* dir_row = const_row(directions, dir_layout, row_index);
            for (std::size_t anchor_index = 0; anchor_index < kAnchorsPerCell; ++anchor_index) {
                const float score = sigmoid(cls_row[anchor_index]);
                if (!std::isfinite(score) || score < config.score_threshold) {
                    continue;
                }
                const float* encoded = box_row + anchor_index * 7;
                const double anchor_x = kXMin + static_cast<double>(x_index) * x_stride;
                const double anchor_y = kYMin + static_cast<double>(y_index) * y_stride;
                const double anchor_rotation = anchor_index == 0 ? kAnchorRotation0 : kAnchorRotation1;

                Detection decoded;
                decoded.class_id = 0;
                decoded.score = score;
                decoded.x = static_cast<float>(static_cast<double>(encoded[0]) * diagonal + anchor_x);
                decoded.y = static_cast<float>(static_cast<double>(encoded[1]) * diagonal + anchor_y);
                decoded.z = static_cast<float>(static_cast<double>(encoded[2]) * kAnchorDz + anchor_z);
                decoded.dx = static_cast<float>(std::exp(static_cast<double>(encoded[3])) * kAnchorDx);
                decoded.dy = static_cast<float>(std::exp(static_cast<double>(encoded[4])) * kAnchorDy);
                decoded.dz = static_cast<float>(std::exp(static_cast<double>(encoded[5])) * kAnchorDz);
                double yaw = static_cast<double>(encoded[6]) + anchor_rotation;
                const std::size_t direction_offset = anchor_index * 2;
                const int direction_label = dir_row[direction_offset + 1] > dir_row[direction_offset] ? 1 : 0;
                yaw = limit_period(yaw - kDirectionOffset, kDirectionLimitOffset, kPi) +
                      kDirectionOffset + kPi * static_cast<double>(direction_label);
                decoded.yaw = static_cast<float>(limit_period(yaw, 0.5, 2.0 * kPi));
                if (finite_detection(decoded)) {
                    candidates.push_back(make_candidate(decoded));
                }
            }
        }
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& left, const Candidate& right) {
                  return left.detection.score > right.detection.score;
              });
    if (candidates.size() > config.nms_pre_max_size) {
        candidates.resize(config.nms_pre_max_size);
    }

    std::vector<unsigned char> suppressed(candidates.size(), 0);
    std::vector<Detection> selected;
    selected.reserve(std::min(config.nms_post_max_size, candidates.size()));
    for (std::size_t first = 0; first < candidates.size(); ++first) {
        if (suppressed[first]) {
            continue;
        }
        selected.push_back(candidates[first].detection);
        if (selected.size() >= config.nms_post_max_size) {
            break;
        }
        for (std::size_t second = first + 1; second < candidates.size(); ++second) {
            if (!suppressed[second] &&
                rotated_iou(candidates[first], candidates[second]) > config.nms_threshold) {
                suppressed[second] = 1;
            }
        }
    }
    return selected;
}

}  // namespace pp3403
}  // namespace pointpillar
