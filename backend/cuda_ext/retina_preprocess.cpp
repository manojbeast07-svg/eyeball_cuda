// Python bindings for the RetinaVisionAI custom CUDA preprocessing kernels.
#include <torch/extension.h>

#include <vector>

torch::Tensor fov_bbox_cuda(const torch::Tensor& image, int64_t threshold, int64_t row_min, int64_t col_min);
torch::Tensor resize_normalize_cuda(const torch::Tensor& image, const torch::Tensor& bbox, int64_t out_size,
                                    std::vector<double> mean, std::vector<double> std, bool half_output,
                                    int64_t block_threads);
int64_t resize_normalize_max_threads(bool half_output);

// Full pipeline: returns {normalized 3xSxS tensor, int32 bbox [x0, y0, x1, y1, found]}.
std::vector<torch::Tensor> preprocess(const torch::Tensor& image, int64_t threshold, int64_t row_min,
                                      int64_t col_min, int64_t out_size, std::vector<double> mean,
                                      std::vector<double> std, bool half_output, int64_t block_threads) {
  auto bbox = fov_bbox_cuda(image, threshold, row_min, col_min);
  auto out = resize_normalize_cuda(image, bbox, out_size, mean, std, half_output, block_threads);
  return {out, bbox};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "RetinaVisionAI fused fundus preprocessing (FOV crop + antialiased resize + normalize)";
  m.def("fov_bbox", &fov_bbox_cuda, "Field-of-view bounding box [x0, y0, x1, y1, found] (CUDA)",
        py::arg("image"), py::arg("threshold"), py::arg("row_min"), py::arg("col_min"));
  m.def("resize_normalize", &resize_normalize_cuda,
        "Square crop + antialiased bilinear resize + normalize using a device-side bbox (CUDA). "
        "block_threads = 0 keeps the default 16 x 16 launch; otherwise a 32 x (block_threads / 32) block.",
        py::arg("image"), py::arg("bbox"), py::arg("out_size"), py::arg("mean"), py::arg("std"),
        py::arg("half_output") = false, py::arg("block_threads") = 0);
  m.def("resize_normalize_max_threads", &resize_normalize_max_threads,
        "Largest block size resize_normalize_kernel can launch with on this GPU", py::arg("half_output") = false);
  m.def("preprocess", &preprocess, "Fused preprocessing pipeline (CUDA)", py::arg("image"), py::arg("threshold"),
        py::arg("row_min"), py::arg("col_min"), py::arg("out_size"), py::arg("mean"), py::arg("std"),
        py::arg("half_output") = false, py::arg("block_threads") = 0);
}
