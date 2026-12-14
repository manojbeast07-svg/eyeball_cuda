// Custom CUDA preprocessing for RetinaVisionAI.
//
// Input : HxWx3 uint8 RGB image view already resident on the GPU. Any strides are accepted, so both
//         interleaved HWC arrays and planar CHW images (e.g. nvJPEG output viewed with permute(1, 2, 0))
//         are read in place without a copy.
// Output: 3xSxS normalized tensor (float32 or float16) ready for the classifier,
//         plus the detected field-of-view box [x0, y0, x1, y1, found].
//
// The arithmetic mirrors the reference pipeline in backend/app/preprocessing.py:
//   1. fov_count_kernel   - per-row / per-column counts of pixels whose brightest
//                           channel exceeds a threshold (shared-memory tiles,
//                           one global atomic per row/column per tile).
//   2. fov_bbox_kernel    - one block reduces those counts to a bounding box.
//   3. resize_normalize_kernel - fused square crop (zero padding outside the
//                           photograph), antialiased bilinear resize and mean/std
//                           normalization. The box is read from device memory, so
//                           no host synchronization is needed between kernels.
//
// Resampling weights follow PyTorch's antialiased bilinear filter (the PIL
// algorithm): support = scale when downsampling, triangle filter, weights
// normalized per output pixel.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <vector>

namespace {

constexpr int kTile = 32;
constexpr int kTileRowsPerThread = 4;  // block is 32 x 8 threads covering a 32 x 32 tile
constexpr int kMaxTaps = 40;           // enough for downscale factors up to ~19x

// A strided uint8 image: pixel (y, x, c) lives at data[y * sy + x * sx + c * sc].
struct ImageView {
  const uint8_t* data;
  int height;
  int width;
  long long sy;
  long long sx;
  long long sc;
};

__global__ void fov_count_kernel(const ImageView img, int threshold, int* __restrict__ row_counts,
                                 int* __restrict__ col_counts) {
  const int height = img.height;
  const int width = img.width;
  __shared__ int s_row[kTile];
  __shared__ int s_col[kTile];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * blockDim.x + tx;
  if (tid < kTile) {
    s_row[tid] = 0;
    s_col[tid] = 0;
  }
  __syncthreads();

  const int x = blockIdx.x * kTile + tx;
  if (x < width) {
    int col_hits = 0;
#pragma unroll
    for (int k = 0; k < kTileRowsPerThread; ++k) {
      const int ly = ty + k * blockDim.y;
      const int y = blockIdx.y * kTile + ly;
      if (y < height) {
        const uint8_t* p = img.data + y * img.sy + x * img.sx;
        const int v = max(p[0], max(p[img.sc], p[2 * img.sc]));
        if (v > threshold) {
          atomicAdd(&s_row[ly], 1);
          ++col_hits;
        }
      }
    }
    if (col_hits) atomicAdd(&s_col[tx], col_hits);
  }
  __syncthreads();

  if (tid < kTile) {
    const int y = blockIdx.y * kTile + tid;
    if (y < height && s_row[tid]) atomicAdd(&row_counts[y], s_row[tid]);
  } else if (tid < 2 * kTile) {
    const int c = tid - kTile;
    const int xx = blockIdx.x * kTile + c;
    if (xx < width && s_col[c]) atomicAdd(&col_counts[xx], s_col[c]);
  }
}

__global__ void fov_bbox_kernel(const int* __restrict__ row_counts, const int* __restrict__ col_counts,
                                int height, int width, int row_min, int col_min, int* __restrict__ bbox) {
  __shared__ int y0, y1, x0, x1;
  if (threadIdx.x == 0) {
    y0 = INT_MAX;
    x0 = INT_MAX;
    y1 = -1;
    x1 = -1;
  }
  __syncthreads();
  for (int y = threadIdx.x; y < height; y += blockDim.x) {
    if (row_counts[y] >= row_min) {
      atomicMin(&y0, y);
      atomicMax(&y1, y);
    }
  }
  for (int x = threadIdx.x; x < width; x += blockDim.x) {
    if (col_counts[x] >= col_min) {
      atomicMin(&x0, x);
      atomicMax(&x1, x);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const bool found = y1 >= 0 && x1 >= 0;
    bbox[0] = found ? x0 : 0;
    bbox[1] = found ? y0 : 0;
    bbox[2] = found ? x1 + 1 : width;
    bbox[3] = found ? y1 + 1 : height;
    bbox[4] = found ? 1 : 0;
  }
}

__device__ __forceinline__ float triangle(float x) {
  x = fabsf(x);
  return x < 1.f ? 1.f - x : 0.f;
}

// Computes PIL/PyTorch antialiased bilinear weights for one output coordinate.
__device__ __forceinline__ int aa_weights(int out_index, int in_size, float scale, float support,
                                          float invscale, int max_taps, float* w, int* start) {
  const float center = scale * (out_index + 0.5f);
  const int xmin = max(static_cast<int>(center - support + 0.5f), 0);
  int xsize = min(static_cast<int>(center + support + 0.5f), in_size) - xmin;
  xsize = min(max(xsize, 0), max_taps);
  float total = 0.f;
  for (int j = 0; j < xsize; ++j) {
    const float v = triangle((j + xmin - center + 0.5f) * invscale);
    w[j] = v;
    total += v;
  }
  if (total != 0.f) {
    for (int j = 0; j < xsize; ++j) w[j] /= total;
  }
  *start = xmin;
  return xsize;
}

template <typename T>
__device__ __forceinline__ T from_float(float v);
template <>
__device__ __forceinline__ float from_float<float>(float v) {
  return v;
}
template <>
__device__ __forceinline__ __half from_float<__half>(float v) {
  return __float2half_rn(v);
}

template <typename out_t>
__global__ void resize_normalize_kernel(const ImageView img, const int* __restrict__ bbox, int out_size, float m0,
                                        float m1, float m2, float s0, float s1, float s2, out_t* __restrict__ out) {
  const int height = img.height;
  const int width = img.width;
  const int ox = blockIdx.x * blockDim.x + threadIdx.x;
  const int oy = blockIdx.y * blockDim.y + threadIdx.y;
  if (ox >= out_size || oy >= out_size) return;

  // Square region around the field of view (same integer arithmetic as the reference).
  const int bx0 = bbox[0], by0 = bbox[1], bx1 = bbox[2], by1 = bbox[3];
  const int bw = bx1 - bx0, bh = by1 - by0;
  const int side = max(bw, bh);
  const int sx = bx0 - (side - bw) / 2;
  const int sy = by0 - (side - bh) / 2;

  const float scale = static_cast<float>(side) / static_cast<float>(out_size);
  const float support = scale >= 1.f ? scale : 1.f;
  const float invscale = scale >= 1.f ? 1.f / scale : 1.f;
  const int max_taps = min(static_cast<int>(ceilf(support)) * 2 + 1, kMaxTaps);

  float wx[kMaxTaps];
  float wy[kMaxTaps];
  int x_start, y_start;
  const int nx = aa_weights(ox, side, scale, support, invscale, max_taps, wx, &x_start);
  const int ny = aa_weights(oy, side, scale, support, invscale, max_taps, wy, &y_start);

  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;
  for (int i = 0; i < ny; ++i) {
    const int y = sy + y_start + i;
    if (y < 0 || y >= height) continue;  // zero padding outside the photograph
    const uint8_t* row = img.data + y * img.sy;
    float r0 = 0.f, r1 = 0.f, r2 = 0.f;
    for (int j = 0; j < nx; ++j) {
      const int x = sx + x_start + j;
      if (x < 0 || x >= width) continue;
      const uint8_t* p = row + x * img.sx;
      const float w = wx[j];
      r0 += w * p[0];
      r1 += w * p[img.sc];
      r2 += w * p[2 * img.sc];
    }
    acc0 += wy[i] * r0;
    acc1 += wy[i] * r1;
    acc2 += wy[i] * r2;
  }

  const size_t plane = static_cast<size_t>(out_size) * out_size;
  const size_t idx = static_cast<size_t>(oy) * out_size + ox;
  out[idx] = from_float<out_t>((acc0 / 255.f - m0) / s0);
  out[plane + idx] = from_float<out_t>((acc1 / 255.f - m1) / s1);
  out[2 * plane + idx] = from_float<out_t>((acc2 / 255.f - m2) / s2);
}

ImageView view_of(const torch::Tensor& image) {
  TORCH_CHECK(image.is_cuda(), "image must be a CUDA tensor");
  TORCH_CHECK(image.scalar_type() == torch::kUInt8, "image must be uint8");
  TORCH_CHECK(image.dim() == 3 && image.size(2) == 3, "image must have shape HxWx3 (any strides)");
  return ImageView{image.data_ptr<uint8_t>(), static_cast<int>(image.size(0)), static_cast<int>(image.size(1)),
                   image.stride(0), image.stride(1), image.stride(2)};
}

}  // namespace

torch::Tensor fov_bbox_cuda(const torch::Tensor& image, int64_t threshold, int64_t row_min, int64_t col_min) {
  const ImageView img = view_of(image);
  const c10::cuda::CUDAGuard guard(image.device());
  const int height = static_cast<int>(image.size(0));
  const int width = static_cast<int>(image.size(1));
  auto int_opts = torch::TensorOptions().dtype(torch::kInt32).device(image.device());
  auto row_counts = torch::zeros({height}, int_opts);
  auto col_counts = torch::zeros({width}, int_opts);
  auto bbox = torch::empty({5}, int_opts);
  auto stream = at::cuda::getCurrentCUDAStream();

  const dim3 block(kTile, kTile / kTileRowsPerThread);
  const dim3 grid((width + kTile - 1) / kTile, (height + kTile - 1) / kTile);
  fov_count_kernel<<<grid, block, 0, stream>>>(img, static_cast<int>(threshold), row_counts.data_ptr<int>(),
                                               col_counts.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  fov_bbox_kernel<<<1, 1024, 0, stream>>>(row_counts.data_ptr<int>(), col_counts.data_ptr<int>(), height, width,
                                          static_cast<int>(row_min), static_cast<int>(col_min),
                                          bbox.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return bbox;
}

// Most threads one block of resize_normalize_kernel can have on this GPU (its register use sets the limit).
int64_t resize_normalize_max_threads(bool half_output) {
  cudaFuncAttributes attr;
  if (half_output) {
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, resize_normalize_kernel<__half>));
  } else {
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, resize_normalize_kernel<float>));
  }
  return attr.maxThreadsPerBlock;
}

// block_threads = 0 keeps the original 16 x 16 launch. Otherwise the block is one warp wide (32 consecutive output
// pixels per row, so writes stay coalesced) and block_threads / 32 rows tall. Every thread computes one output pixel
// on its own, so the result is identical for every block shape; only the speed changes.
torch::Tensor resize_normalize_cuda(const torch::Tensor& image, const torch::Tensor& bbox, int64_t out_size,
                                    std::vector<double> mean, std::vector<double> std, bool half_output,
                                    int64_t block_threads) {
  const ImageView img = view_of(image);
  TORCH_CHECK(bbox.is_cuda() && bbox.scalar_type() == torch::kInt32 && bbox.numel() >= 4,
              "bbox must be an int32 CUDA tensor with at least 4 values");
  TORCH_CHECK(mean.size() == 3 && std.size() == 3, "mean and std need 3 values");
  TORCH_CHECK(out_size > 0 && out_size <= 4096, "out_size out of range");
  const int height = static_cast<int>(image.size(0));
  const int width = static_cast<int>(image.size(1));
  // Guard the fixed-size weight buffers: the largest possible square side is max(H, W).
  const double max_scale = static_cast<double>(std::max(height, width)) / static_cast<double>(out_size);
  TORCH_CHECK(static_cast<int>(std::ceil(std::max(max_scale, 1.0))) * 2 + 1 <= kMaxTaps,
              "downscale factor too large for the kernel's filter buffer");
  TORCH_CHECK(block_threads == 0 || (block_threads >= 32 && block_threads <= 1024 && block_threads % 32 == 0),
              "block_threads must be 0 (default 16 x 16 launch) or a multiple of 32 from 32 to 1024, got ", block_threads);

  const c10::cuda::CUDAGuard guard(image.device());
  if (block_threads != 0) {
    const int64_t limit = resize_normalize_max_threads(half_output);
    TORCH_CHECK(block_threads <= limit, "resize_normalize_kernel supports at most ", limit,
                " threads per block on this GPU (limited by its register use), got ", block_threads);
  }
  auto out = torch::empty({3, out_size, out_size},
                          torch::TensorOptions()
                              .dtype(half_output ? torch::kFloat16 : torch::kFloat32)
                              .device(image.device()));
  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 block = block_threads == 0 ? dim3(16, 16) : dim3(32, static_cast<unsigned>(block_threads / 32));
  const dim3 grid((static_cast<unsigned>(out_size) + block.x - 1) / block.x,
                  (static_cast<unsigned>(out_size) + block.y - 1) / block.y);
  const float m0 = mean[0], m1 = mean[1], m2 = mean[2];
  const float s0 = std[0], s1 = std[1], s2 = std[2];
  if (half_output) {
    resize_normalize_kernel<__half><<<grid, block, 0, stream>>>(
        img, bbox.data_ptr<int>(), static_cast<int>(out_size), m0, m1, m2, s0, s1, s2,
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()));
  } else {
    resize_normalize_kernel<float><<<grid, block, 0, stream>>>(img, bbox.data_ptr<int>(), static_cast<int>(out_size),
                                                               m0, m1, m2, s0, s1, s2, out.data_ptr<float>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
