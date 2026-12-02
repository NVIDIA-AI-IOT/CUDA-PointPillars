/*
 * HiSilicon 3403 (SS928V100 SVP-NPU) 单模型推理实现。
 *
 * 模型：pointpillar_hi3403_ss928v100.om
 *   输入：voxels[10000,32,10]、voxel_idxs[10000,4]、voxel_num[1]（均 FP32）
 *   输出：cls_preds[1,248,216,2]、box_preds[1,248,216,14]、dir_cls_preds[1,248,216,4]
 *
 * 预处理/后处理算法见 pp3403_core.*（移植自参考实现）；
 * 本文件只负责 SVP-ACL 模型加载/执行，并适配项目现有的 Core 接口。
 */
#ifdef USE_HISI_3403

#include "pointpillar.hpp"
#include "pp3403_core.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <stdexcept>
#include <string>
#include <vector>

#include "svp_acl.h"
#include "svp_acl_mdl.h"
#include "svp_acl_rt.h"

namespace pointpillar {
namespace lidar {

// 3403 下 lidar-voxelization.cu 不参与编译，此处补齐其静态方法定义（供 receiver-inno 调用）。
nvtype::Int3 VoxelizationParameter::compute_grid_size(const nvtype::Float3& max_range, const nvtype::Float3& min_range,
                                                      const nvtype::Float3& voxel_size) {
    nvtype::Int3 size;
    size.x = static_cast<int>(std::round((max_range.x - min_range.x) / voxel_size.x));
    size.y = static_cast<int>(std::round((max_range.y - min_range.y) / voxel_size.y));
    size.z = static_cast<int>(std::round((max_range.z - min_range.z) / voxel_size.z));
    return size;
}

namespace {

constexpr int kDefaultDevice = 0;

std::string shape_string(const std::vector<std::int64_t>& dims) {
    std::string text = "[";
    for (std::size_t i = 0; i < dims.size(); ++i) {
        if (i != 0) {
            text += ",";
        }
        text += std::to_string(dims[i]);
    }
    text += "]";
    return text;
}

void check_acl(svp_acl_error error, const char* operation) {
    if (error != SVP_ACL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed");
    }
}

bool is_runtime_buffer(const std::string& name) {
    return name == "task_buf" || name == "work_buf";
}

struct IoBuffer {
    std::string name;
    void* data = nullptr;
    std::size_t size = 0;
    std::size_t stride = 0;
    svp_acl_data_buffer* buffer = nullptr;
    std::vector<std::int64_t> dims;
    int data_type = -1;
    bool runtime = false;
};

class SvpModel {
public:
    SvpModel() = default;
    SvpModel(const SvpModel&) = delete;
    SvpModel& operator=(const SvpModel&) = delete;

    ~SvpModel() { close(); }

    bool open(const std::string& model_path, int device_id) {
        if (!load_model_bytes(model_path)) {
            return false;
        }
        try {
            check_acl(svp_acl_init(nullptr), "svp_acl_init");
            initialized_ = true;
            check_acl(svp_acl_rt_set_device(device_id), "svp_acl_rt_set_device");
            device_set_ = true;
            device_id_ = device_id;
            check_acl(svp_acl_mdl_load_from_mem(model_bytes_.data(), model_bytes_.size(), &model_id_),
                      "svp_acl_mdl_load_from_mem");
            model_loaded_ = true;

            descriptor_ = svp_acl_mdl_create_desc();
            if (descriptor_ == nullptr) {
                throw std::runtime_error("svp_acl_mdl_create_desc returned null");
            }
            check_acl(svp_acl_mdl_get_desc(descriptor_, model_id_), "svp_acl_mdl_get_desc");
            input_dataset_ = svp_acl_mdl_create_dataset();
            output_dataset_ = svp_acl_mdl_create_dataset();
            if (input_dataset_ == nullptr || output_dataset_ == nullptr) {
                throw std::runtime_error("failed to create model datasets");
            }

            const std::size_t input_count = svp_acl_mdl_get_num_inputs(descriptor_);
            const std::size_t output_count = svp_acl_mdl_get_num_outputs(descriptor_);
            inputs_.resize(input_count);
            outputs_.resize(output_count);
            for (std::size_t index = 0; index < input_count; ++index) {
                allocate_input(index);
            }
            for (std::size_t index = 0; index < output_count; ++index) {
                allocate_output(index);
            }
        } catch (const std::exception& error) {
            fprintf(stderr, "load model failed: %s\n", error.what());
            close();
            return false;
        }
        return true;
    }

    void print_io() const {
        printf("model inputs=%zu outputs=%zu\n", inputs_.size(), outputs_.size());
        for (std::size_t index = 0; index < inputs_.size(); ++index) {
            const IoBuffer& input = inputs_[index];
            printf("input[%zu] %s shape=%s dtype=%d size=%zu stride=%zu%s\n", index,
                   input.name.c_str(), shape_string(input.dims).c_str(), input.data_type,
                   input.size, input.stride, input.runtime ? " runtime" : "");
        }
        for (std::size_t index = 0; index < outputs_.size(); ++index) {
            const IoBuffer& output = outputs_[index];
            printf("output[%zu] %s shape=%s dtype=%d size=%zu stride=%zu\n", index,
                   output.name.c_str(), shape_string(output.dims).c_str(), output.data_type,
                   output.size, output.stride);
        }
    }

    IoBuffer* find_input(const std::string& name) {
        for (IoBuffer& input : inputs_) {
            if (!input.runtime && input.name == name) {
                return &input;
            }
        }
        return nullptr;
    }

    IoBuffer* find_output(const std::string& name) {
        for (IoBuffer& output : outputs_) {
            if (output.name == name) {
                return &output;
            }
        }
        return nullptr;
    }

    void flush_inputs() {
        for (IoBuffer& input : inputs_) {
            if (!input.runtime) {
                check_acl(svp_acl_rt_mem_flush(input.data, input.size), "svp_acl_rt_mem_flush(input)");
            }
        }
    }

    void execute() {
        check_acl(svp_acl_mdl_execute(model_id_, input_dataset_, output_dataset_),
                  "svp_acl_mdl_execute");
    }

    void invalidate_outputs() {
        for (IoBuffer& output : outputs_) {
            check_acl(svp_acl_rt_mem_invalidate(output.data, output.size),
                      "svp_acl_rt_mem_invalidate(output)");
        }
    }

private:
    bool load_model_bytes(const std::string& model_path) {
        FILE* file = fopen(model_path.c_str(), "rb");
        if (file == nullptr) {
            fprintf(stderr, "cannot open model: %s\n", model_path.c_str());
            return false;
        }
        fseek(file, 0, SEEK_END);
        const long length = ftell(file);
        rewind(file);
        if (length <= 0) {
            fclose(file);
            fprintf(stderr, "model file is empty: %s\n", model_path.c_str());
            return false;
        }
        model_bytes_.resize(static_cast<std::size_t>(length));
        const std::size_t read_bytes =
            fread(model_bytes_.data(), 1, model_bytes_.size(), file);
        fclose(file);
        if (read_bytes != model_bytes_.size()) {
            fprintf(stderr, "failed to read model: %s\n", model_path.c_str());
            return false;
        }
        return true;
    }

    std::vector<std::int64_t> read_dims(std::size_t index, bool is_input) const {
        svp_acl_mdl_io_dims dims{};
        const svp_acl_error error = is_input
            ? svp_acl_mdl_get_input_dims(descriptor_, index, &dims)
            : svp_acl_mdl_get_output_dims(descriptor_, index, &dims);
        if (error != SVP_ACL_SUCCESS || dims.dim_count == 0) {
            return {};
        }
        return std::vector<std::int64_t>(dims.dims, dims.dims + dims.dim_count);
    }

    static std::vector<std::int64_t> fallback_input_dims(const std::string& name) {
        if (name == "voxels") {
            return {static_cast<std::int64_t>(pp3403::kMaxPillars),
                    static_cast<std::int64_t>(pp3403::kMaxPointsPerPillar),
                    static_cast<std::int64_t>(pp3403::kInputFeatures)};
        }
        if (name == "voxel_idxs") {
            return {static_cast<std::int64_t>(pp3403::kMaxPillars), 4};
        }
        if (name == "voxel_num") {
            return {1};
        }
        return {};
    }

    static std::vector<std::int64_t> fallback_output_dims(const std::string& name) {
        if (name == "cls_preds") {
            return {1, static_cast<std::int64_t>(pp3403::kOutputHeight),
                    static_cast<std::int64_t>(pp3403::kOutputWidth), 2};
        }
        if (name == "box_preds") {
            return {1, static_cast<std::int64_t>(pp3403::kOutputHeight),
                    static_cast<std::int64_t>(pp3403::kOutputWidth), 14};
        }
        if (name == "dir_cls_preds") {
            return {1, static_cast<std::int64_t>(pp3403::kOutputHeight),
                    static_cast<std::int64_t>(pp3403::kOutputWidth), 4};
        }
        return {};
    }

    void allocate_input(std::size_t index) {
        IoBuffer& input = inputs_[index];
        const char* raw_name = svp_acl_mdl_get_input_name_by_index(descriptor_, index);
        input.name = raw_name != nullptr ? raw_name : "";
        input.runtime = is_runtime_buffer(input.name);
        input.size = svp_acl_mdl_get_input_size_by_index(descriptor_, index);
        input.stride = svp_acl_mdl_get_input_default_stride(descriptor_, index);
        input.data_type = static_cast<int>(svp_acl_mdl_get_input_data_type(descriptor_, index));
        input.dims = read_dims(index, true);
        if (input.dims.empty() && !input.runtime) {
            input.dims = fallback_input_dims(input.name);
            fprintf(stderr, "warn: input %s dims unavailable, assume %s\n",
                    input.name.c_str(), shape_string(input.dims).c_str());
        }
        if (input.size == 0) {
            throw std::runtime_error("model input has zero bytes: " + input.name);
        }
        if (input.runtime) {
            check_acl(svp_acl_rt_malloc(&input.data, input.size, SVP_ACL_MEM_MALLOC_NORMAL_ONLY),
                      "svp_acl_rt_malloc(runtime input)");
        } else {
            check_acl(svp_acl_rt_malloc_cached(&input.data, input.size, SVP_ACL_MEM_MALLOC_NORMAL_ONLY),
                      "svp_acl_rt_malloc_cached(input)");
        }
        memset(input.data, 0, input.size);
        if (!input.runtime) {
            check_acl(svp_acl_rt_mem_flush(input.data, input.size),
                      "svp_acl_rt_mem_flush(initial input)");
        }
        input.buffer = svp_acl_create_data_buffer(input.data, input.size, input.stride);
        if (input.buffer == nullptr) {
            throw std::runtime_error("svp_acl_create_data_buffer(input) returned null");
        }
        check_acl(svp_acl_mdl_add_dataset_buffer(input_dataset_, input.buffer),
                  "svp_acl_mdl_add_dataset_buffer(input)");
    }

    void allocate_output(std::size_t index) {
        IoBuffer& output = outputs_[index];
        const char* raw_name = svp_acl_mdl_get_output_name_by_index(descriptor_, index);
        output.name = raw_name != nullptr ? raw_name : "";
        output.size = svp_acl_mdl_get_output_size_by_index(descriptor_, index);
        output.stride = svp_acl_mdl_get_output_default_stride(descriptor_, index);
        output.data_type = static_cast<int>(svp_acl_mdl_get_output_data_type(descriptor_, index));
        output.dims = read_dims(index, false);
        if (output.dims.empty()) {
            output.dims = fallback_output_dims(output.name);
            fprintf(stderr, "warn: output %s dims unavailable, assume %s\n",
                    output.name.c_str(), shape_string(output.dims).c_str());
        }
        if (output.size == 0) {
            throw std::runtime_error("model output has zero bytes: " + output.name);
        }
        check_acl(svp_acl_rt_malloc_cached(&output.data, output.size, SVP_ACL_MEM_MALLOC_NORMAL_ONLY),
                  "svp_acl_rt_malloc_cached(output)");
        memset(output.data, 0, output.size);
        check_acl(svp_acl_rt_mem_flush(output.data, output.size),
                  "svp_acl_rt_mem_flush(initial output)");
        output.buffer = svp_acl_create_data_buffer(output.data, output.size, output.stride);
        if (output.buffer == nullptr) {
            throw std::runtime_error("svp_acl_create_data_buffer(output) returned null");
        }
        check_acl(svp_acl_mdl_add_dataset_buffer(output_dataset_, output.buffer),
                  "svp_acl_mdl_add_dataset_buffer(output)");
    }

    void close() noexcept {
        for (IoBuffer& output : outputs_) {
            if (output.buffer != nullptr) {
                svp_acl_destroy_data_buffer(output.buffer);
                output.buffer = nullptr;
            }
        }
        for (IoBuffer& input : inputs_) {
            if (input.buffer != nullptr) {
                svp_acl_destroy_data_buffer(input.buffer);
                input.buffer = nullptr;
            }
        }
        for (IoBuffer& output : outputs_) {
            if (output.data != nullptr) {
                svp_acl_rt_free(output.data);
                output.data = nullptr;
            }
        }
        for (IoBuffer& input : inputs_) {
            if (input.data != nullptr) {
                svp_acl_rt_free(input.data);
                input.data = nullptr;
            }
        }
        if (output_dataset_ != nullptr) {
            svp_acl_mdl_destroy_dataset(output_dataset_);
            output_dataset_ = nullptr;
        }
        if (input_dataset_ != nullptr) {
            svp_acl_mdl_destroy_dataset(input_dataset_);
            input_dataset_ = nullptr;
        }
        if (descriptor_ != nullptr) {
            svp_acl_mdl_destroy_desc(descriptor_);
            descriptor_ = nullptr;
        }
        if (model_loaded_) {
            svp_acl_mdl_unload(model_id_);
            model_loaded_ = false;
        }
        if (device_set_) {
            svp_acl_rt_reset_device(device_id_);
            device_set_ = false;
        }
        if (initialized_) {
            svp_acl_finalize();
            initialized_ = false;
        }
        inputs_.clear();
        outputs_.clear();
        model_bytes_.clear();
    }

    std::vector<unsigned char> model_bytes_;
    uint32_t model_id_ = 0;
    int device_id_ = kDefaultDevice;
    bool initialized_ = false;
    bool device_set_ = false;
    bool model_loaded_ = false;
    svp_acl_mdl_desc* descriptor_ = nullptr;
    svp_acl_mdl_dataset* input_dataset_ = nullptr;
    svp_acl_mdl_dataset* output_dataset_ = nullptr;
    std::vector<IoBuffer> inputs_;
    std::vector<IoBuffer> outputs_;
};

pp3403::MutableTensorView mutable_view(const IoBuffer& buffer) {
    return {buffer.data, buffer.size, buffer.stride, buffer.dims};
}

pp3403::ConstTensorView const_view(const IoBuffer& buffer) {
    return {buffer.data, buffer.size, buffer.stride, buffer.dims};
}

double now_ms() {
    return static_cast<double>(clock()) / CLOCKS_PER_SEC * 1000.0;
}

int read_device_id() {
    const char* text = getenv("POINTPILLAR_DEVICE");
    if (text == nullptr || *text == '\0') {
        return kDefaultDevice;
    }
    const int value = atoi(text);
    return value >= 0 ? value : kDefaultDevice;
}

}  // namespace

class CoreImplement3403 : public Core {
public:
    virtual ~CoreImplement3403() {
        printf("CoreImplement3403 destroyed.\n");
    }

    bool init(const CoreParameter& param) {
        if (param.lidar_model.empty()) {
            fprintf(stderr, "lidar_model is empty\n");
            return false;
        }
        if (!model_.open(param.lidar_model, read_device_id())) {
            return false;
        }
        model_.print_io();

        IoBuffer* voxels = model_.find_input("voxels");
        IoBuffer* indices = model_.find_input("voxel_idxs");
        IoBuffer* count = model_.find_input("voxel_num");
        IoBuffer* cls = model_.find_output("cls_preds");
        IoBuffer* boxes = model_.find_output("box_preds");
        IoBuffer* dirs = model_.find_output("dir_cls_preds");
        if (voxels == nullptr || indices == nullptr || count == nullptr ||
            cls == nullptr || boxes == nullptr || dirs == nullptr) {
            fprintf(stderr, "model is missing expected inputs/outputs\n");
            return false;
        }
        voxels_ = voxels;
        indices_ = indices;
        count_ = count;
        cls_ = cls;
        boxes_ = boxes;
        dirs_ = dirs;
        return true;
    }

    virtual std::vector<BoundingBox> forward(const float* lidar_points, int num_points, void* stream) override {
        (void)stream;  // 3403 无 CUDA 流
        std::vector<BoundingBox> result;
        if (lidar_points == nullptr || num_points <= 0) {
            return result;
        }

        const double t0 = enable_timer_ ? now_ms() : 0.0;
        const pp3403::VoxelizedFrame frame =
            pp3403::voxelize_points(lidar_points, static_cast<std::size_t>(num_points));
        pp3403::write_model_inputs(frame, mutable_view(*voxels_), mutable_view(*indices_),
                                   mutable_view(*count_));
        model_.flush_inputs();
        const double t1 = enable_timer_ ? now_ms() : 0.0;

        model_.execute();
        model_.invalidate_outputs();
        const double t2 = enable_timer_ ? now_ms() : 0.0;

        const std::vector<pp3403::Detection> detections = pp3403::postprocess(
            const_view(*cls_), const_view(*boxes_), const_view(*dirs_), postprocess_config_);
        const double t3 = enable_timer_ ? now_ms() : 0.0;

        result.reserve(detections.size());
        for (const pp3403::Detection& detection : detections) {
            result.emplace_back(detection.x, detection.y, detection.z, detection.dx, detection.dy,
                                detection.dz, detection.yaw, detection.class_id, detection.score);
        }

        if (enable_timer_) {
            printf("==================PointPillars(3403)===================\n");
            printf("points=%zu pillars=%zu clipped_at_32=%zu dropped=%zu\n",
                   frame.raw_points, frame.pillars.size(), frame.points_clipped_at_32,
                   frame.points_dropped_after_max_pillars);
            printf("preprocess: %.3f ms | npu: %.3f ms | postprocess: %.3f ms | detections: %zu\n",
                   t1 - t0, t2 - t1, t3 - t2, result.size());
            printf("=====================================================\n");
        }
        return result;
    }

    virtual void print() override {
        model_.print_io();
    }

    virtual void set_timer(bool enable) override { enable_timer_ = enable; }

private:
    SvpModel model_;
    IoBuffer* voxels_ = nullptr;
    IoBuffer* indices_ = nullptr;
    IoBuffer* count_ = nullptr;
    IoBuffer* cls_ = nullptr;
    IoBuffer* boxes_ = nullptr;
    IoBuffer* dirs_ = nullptr;
    pp3403::PostprocessConfig postprocess_config_;
    bool enable_timer_ = false;
};

std::shared_ptr<Core> create_core(const CoreParameter& param) {
    std::shared_ptr<CoreImplement3403> instance(new CoreImplement3403());
    if (!instance->init(param)) {
        instance.reset();
    }
    return instance;
}

};  // namespace lidar
};  // namespace pointpillar

#endif  // USE_HISI_3403
