// CUDA backend of the Livox adapter. Two kernels per cloud:
//   k_filter     one thread per point: read x, y, z, tag and time from the PointCloud2 bytes, apply the keep
//                rule (lidar::keep_point, shared with the CPU backend), count returns, track the kept times'
//                extremes (order-preserving 64-bit keys, so integer atomics can take min and max of doubles)
//   (cub)        DeviceSelect::Flagged: the kept points' indices, in their original order
//   k_transform  one thread per kept point: segment from its time (lidar::segment_of), then the segment's
//                world <- sensor transform (lidar::apply), written as float32
// The host decides the segments and their poses between the two (deskew_plan), exactly as the CPU path.
#include <cuda_runtime.h>

#include <cub/device/device_select.cuh>
#include <cub/iterator/counting_input_iterator.cuh>

#include <climits>
#include <cstring>
#include <stdexcept>
#include <string>

#include "track_fly_drivers/lidar_adapter_cuda.hpp"

namespace track_fly_drivers::lidar {
namespace {

__constant__ Plan c_plan;

struct Counters {
  unsigned long long returns, kept, nonfinite, tmin_key, tmax_key;
};

struct DevLayout {
  long long width, step, row;
  unsigned x, y, z;
  int tag, time;
  bool big, want_times;
  float min_sq, max_sq;
  bool use_box;
  float box[6];
  int max_tag;
  int n_bb;
  float bb[Filter::kMaxBodyBoxes][6];
  float bR[9], bt[3];
};

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA ") + what + ": " + cudaGetErrorString(e));
}

// Doubles as unsigned keys with the same order (finite values).
__device__ __forceinline__ unsigned long long order_key(double d) {
  const unsigned long long u = static_cast<unsigned long long>(__double_as_longlong(d));
  return (u >> 63) ? ~u : (u | 0x8000000000000000ULL);
}
double from_key(unsigned long long k) {
  const unsigned long long u = (k >> 63) ? (k & 0x7fffffffffffffffULL) : ~k;
  double d;
  std::memcpy(&d, &u, 8);
  return d;
}

// The points are 26 bytes apart, so floats and doubles are unaligned: assemble them from bytes.
__device__ __forceinline__ unsigned load_u32(const unsigned char* p, bool big) {
  return big ? (unsigned(p[0]) << 24 | unsigned(p[1]) << 16 | unsigned(p[2]) << 8 | unsigned(p[3]))
             : (unsigned(p[0]) | unsigned(p[1]) << 8 | unsigned(p[2]) << 16 | unsigned(p[3]) << 24);
}
__device__ __forceinline__ float ld_f32(const unsigned char* p, bool big) { return __uint_as_float(load_u32(p, big)); }
__device__ __forceinline__ double ld_f64(const unsigned char* p, bool big) {
  const unsigned long long lo = load_u32(p, big), hi = load_u32(p + 4, big);
  const unsigned long long u = big ? (lo << 32 | hi) : (hi << 32 | lo);
  return __longlong_as_double(static_cast<long long>(u));
}

__device__ __forceinline__ unsigned long long warp_min(unsigned long long v) {
  for (int o = 16; o > 0; o >>= 1) {
    const unsigned long long w = __shfl_down_sync(0xffffffffu, v, o);
    v = w < v ? w : v;
  }
  return v;
}
__device__ __forceinline__ unsigned long long warp_max(unsigned long long v) {
  for (int o = 16; o > 0; o >>= 1) {
    const unsigned long long w = __shfl_down_sync(0xffffffffu, v, o);
    v = w > v ? w : v;
  }
  return v;
}

__global__ void k_filter(const unsigned char* data, long long n, DevLayout L, float* xyz, double* t,
                         unsigned char* flags, Counters* c) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  bool keep = false, ret = false, bad = false;
  unsigned long long kmin = ULLONG_MAX, kmax = 0;
  if (i < n) {
    const unsigned char* p = data + (i / L.width) * L.row + (i % L.width) * L.step;
    const float x = ld_f32(p + L.x, L.big), y = ld_f32(p + L.y, L.big), z = ld_f32(p + L.z, L.big);
    ret = x != 0.f || y != 0.f || z != 0.f;
    const int tag = L.tag >= 0 ? p[L.tag] : 0;
    keep = keep_point(x, y, z, tag, L.min_sq, L.max_sq, L.use_box, L.box, L.max_tag) &&
           !in_body_boxes(x, y, z, L.n_bb, L.bb, L.bR, L.bt);
    flags[i] = keep;
    if (keep) {
      xyz[3 * i] = x;
      xyz[3 * i + 1] = y;
      xyz[3 * i + 2] = z;
      if (L.want_times) {
        const double tv = ld_f64(p + L.time, L.big);
        t[i] = tv;
        if (isfinite(tv)) kmin = kmax = order_key(tv);
        else bad = true;
      }
    }
  }
  // Warp-aggregated counters: one atomic per warp.
  const unsigned lane = threadIdx.x & 31u;
  const unsigned r = __popc(__ballot_sync(0xffffffffu, ret));
  const unsigned k = __popc(__ballot_sync(0xffffffffu, keep));
  const unsigned b = __popc(__ballot_sync(0xffffffffu, bad));
  kmin = warp_min(kmin);
  kmax = warp_max(kmax);
  if (lane == 0) {
    if (r) atomicAdd(&c->returns, static_cast<unsigned long long>(r));
    if (k) atomicAdd(&c->kept, static_cast<unsigned long long>(k));
    if (b) atomicAdd(&c->nonfinite, static_cast<unsigned long long>(b));
    if (kmin != ULLONG_MAX) atomicMin(&c->tmin_key, kmin);
    if (kmax != 0) atomicMax(&c->tmax_key, kmax);
  }
}

__global__ void k_transform(const float* xyz, const double* t, const int* idx, int n, float* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int j = idx[i];
  const int s = c_plan.use_times ? segment_of(c_plan, t[j] - c_plan.base) : 0;
  const double p[3] = {xyz[3 * j], xyz[3 * j + 1], xyz[3 * j + 2]};
  double w[3];
  apply(c_plan.world_from_sensor[s], p, w);
  out[3 * i] = static_cast<float>(w[0]);
  out[3 * i + 1] = static_cast<float>(w[1]);
  out[3 * i + 2] = static_cast<float>(w[2]);
}

constexpr int kThreads = 256;

class CudaBackend : public Backend {
 public:
  CudaBackend(bool zero_copy) : zero_copy_(zero_copy) {
    check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream");
    check(cudaMallocHost(&h_counters_, sizeof(Counters) + sizeof(int)), "counters (host)");
    check(cudaMalloc(&d_counters_, sizeof(Counters) + sizeof(int)), "counters");
    check(cudaMallocHost(&h_plan_, sizeof(Plan)), "plan (host)");
  }
  ~CudaBackend() override {
    cudaStreamSynchronize(stream_);
    release();
    cudaFree(d_counters_);
    cudaFreeHost(h_counters_);
    cudaFreeHost(h_plan_);
    cudaStreamDestroy(stream_);
  }
  const char* name() const override { return "cuda"; }

  Prepared prepare(const uint8_t* data, std::size_t size, const Accessors& a, const Filter& f,
                   bool want_times) override {
    Prepared r;
    const long long n = a.count();
    r.points_in = n;
    r.has_times = a.time >= 0;
    kept_ = 0;
    if (n == 0) return r;
    reserve(std::size_t(n), size);
    // Input: into mapped pinned memory (read in place by the GPU) or pinned staging + copy.
    std::memcpy(h_in_, data, size);
    const unsigned char* in = d_in_view_;
    if (!zero_copy_) {
      check(cudaMemcpyAsync(d_in_, h_in_, size, cudaMemcpyHostToDevice, stream_), "copy in");
      in = d_in_;
    }
    DevLayout L{};
    L.width = a.width; L.step = a.step; L.row = a.row;
    L.x = a.x; L.y = a.y; L.z = a.z; L.tag = a.tag; L.time = a.time;
    L.big = a.big_endian;
    L.want_times = want_times && a.time >= 0;
    L.min_sq = f.min_sq(); L.max_sq = f.max_sq();
    L.use_box = f.use_box;
    for (int k = 0; k < 6; ++k) L.box[k] = f.box[k];
    L.max_tag = f.max_tag_level;
    L.n_bb = f.n_body_boxes;
    for (int b = 0; b < Filter::kMaxBodyBoxes; ++b)
      for (int k = 0; k < 6; ++k) L.bb[b][k] = f.body_boxes[b][k];
    for (int k = 0; k < 9; ++k) L.bR[k] = f.body_R[k];
    for (int k = 0; k < 3; ++k) L.bt[k] = f.body_t[k];
    Counters init{0, 0, 0, ULLONG_MAX, 0};
    std::memcpy(h_counters_, &init, sizeof(init));
    check(cudaMemcpyAsync(d_counters_, h_counters_, sizeof(Counters), cudaMemcpyHostToDevice, stream_), "init");
    const unsigned blocks = unsigned((n + kThreads - 1) / kThreads);
    k_filter<<<blocks, kThreads, 0, stream_>>>(in, n, L, d_xyz_, d_t_, d_flags_, d_counters_);
    check(cudaGetLastError(), "k_filter");
    int* d_num = reinterpret_cast<int*>(reinterpret_cast<char*>(d_counters_) + sizeof(Counters));
    std::size_t temp = temp_bytes_;
    check(cub::DeviceSelect::Flagged(d_temp_, temp, cub::CountingInputIterator<int>(0), d_flags_, d_idx_, d_num,
                                     int(n), stream_), "select");
    check(cudaMemcpyAsync(h_counters_, d_counters_, sizeof(Counters) + sizeof(int), cudaMemcpyDeviceToHost,
                          stream_), "counters out");
    check(cudaStreamSynchronize(stream_), "prepare");
    Counters c;
    std::memcpy(&c, h_counters_, sizeof(c));
    int num;
    std::memcpy(&num, reinterpret_cast<char*>(h_counters_) + sizeof(Counters), sizeof(int));
    if (static_cast<unsigned long long>(num) != c.kept) throw std::runtime_error("CUDA: kept count mismatch");
    kept_ = num;
    times_ = L.want_times;
    r.returns = int64_t(c.returns);
    r.kept = num;
    if (L.want_times) {
      r.times.count = num;
      r.times.all_finite = c.nonfinite == 0;
      if (c.tmin_key != ULLONG_MAX) {
        r.times.min = from_key(c.tmin_key);
        r.times.max = from_key(c.tmax_key);
      }
    }
    return r;
  }

  void transform(const Plan& plan, std::vector<float>& out) override {
    out.resize(3 * std::size_t(kept_));
    if (kept_ == 0) return;
    if (plan.use_times && !times_) throw std::runtime_error("CUDA: a deskew plan without per-point times");
    *h_plan_ = plan;
    check(cudaMemcpyToSymbolAsync(c_plan, h_plan_, sizeof(Plan), 0, cudaMemcpyHostToDevice, stream_), "plan");
    float* dst = zero_copy_ ? d_out_view_ : d_out_;
    k_transform<<<unsigned((kept_ + kThreads - 1) / kThreads), kThreads, 0, stream_>>>(d_xyz_, d_t_, d_idx_,
                                                                                     kept_, dst);
    check(cudaGetLastError(), "k_transform");
    if (!zero_copy_)
      check(cudaMemcpyAsync(h_out_, d_out_, out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_), "copy out");
    check(cudaStreamSynchronize(stream_), "transform");
    std::memcpy(out.data(), h_out_, out.size() * sizeof(float));
  }

 private:
  void reserve(std::size_t points, std::size_t bytes) {
    if (points <= cap_points_ && bytes <= cap_bytes_) return;
    check(cudaStreamSynchronize(stream_), "reserve");
    release();
    cap_points_ = std::max(points, std::size_t(32768));
    cap_bytes_ = std::max(bytes, cap_points_ * 26);
    const unsigned flags = zero_copy_ ? cudaHostAllocMapped : cudaHostAllocDefault;
    check(cudaHostAlloc(&h_in_, cap_bytes_, flags), "input (host)");
    check(cudaHostAlloc(&h_out_, cap_points_ * 3 * sizeof(float), flags), "output (host)");
    if (zero_copy_) {
      check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_in_view_), h_in_, 0), "input map");
      check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_out_view_), h_out_, 0), "output map");
    } else {
      check(cudaMalloc(&d_in_, cap_bytes_), "input");
      check(cudaMalloc(&d_out_, cap_points_ * 3 * sizeof(float)), "output");
    }
    check(cudaMalloc(&d_xyz_, cap_points_ * 3 * sizeof(float)), "xyz");
    check(cudaMalloc(&d_t_, cap_points_ * sizeof(double)), "times");
    check(cudaMalloc(&d_flags_, cap_points_), "flags");
    check(cudaMalloc(&d_idx_, cap_points_ * sizeof(int)), "indices");
    temp_bytes_ = 0;
    check(cub::DeviceSelect::Flagged(nullptr, temp_bytes_, cub::CountingInputIterator<int>(0), d_flags_, d_idx_,
                                     static_cast<int*>(nullptr), int(cap_points_), stream_), "select size");
    check(cudaMalloc(&d_temp_, temp_bytes_), "select temp");
  }
  void release() {
    if (h_in_) cudaFreeHost(h_in_);
    if (h_out_) cudaFreeHost(h_out_);
    for (void* p : {static_cast<void*>(d_in_), static_cast<void*>(d_out_), static_cast<void*>(d_xyz_),
                    static_cast<void*>(d_t_), static_cast<void*>(d_flags_), static_cast<void*>(d_idx_), d_temp_})
      if (p) cudaFree(p);
    h_in_ = nullptr; h_out_ = nullptr; d_in_ = nullptr; d_out_ = nullptr; d_xyz_ = nullptr; d_t_ = nullptr;
    d_flags_ = nullptr; d_idx_ = nullptr; d_temp_ = nullptr; d_in_view_ = nullptr; d_out_view_ = nullptr;
    cap_points_ = cap_bytes_ = 0;
  }

  bool zero_copy_;
  cudaStream_t stream_ = nullptr;
  void* h_counters_ = nullptr;
  Counters* d_counters_ = nullptr;
  Plan* h_plan_ = nullptr;
  std::size_t cap_points_ = 0, cap_bytes_ = 0, temp_bytes_ = 0;
  unsigned char* h_in_ = nullptr;
  float* h_out_ = nullptr;
  unsigned char* d_in_ = nullptr;
  unsigned char* d_in_view_ = nullptr;
  float* d_out_ = nullptr;
  float* d_out_view_ = nullptr;
  float* d_xyz_ = nullptr;
  double* d_t_ = nullptr;
  unsigned char* d_flags_ = nullptr;
  int* d_idx_ = nullptr;
  void* d_temp_ = nullptr;
  int kept_ = 0;
  bool times_ = false;
};

}  // namespace

std::unique_ptr<Backend> make_cuda_backend(CudaInfo& info, const std::string& zero_copy) {
  int count = 0;
  const cudaError_t e = cudaGetDeviceCount(&count);
  if (e != cudaSuccess || count == 0) {
    info.error = e != cudaSuccess ? std::string("no usable GPU: ") + cudaGetErrorString(e) : "no GPU found";
    return nullptr;
  }
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
    info.error = "cannot read the GPU's properties";
    return nullptr;
  }
  bool zc = zero_copy == "on" || (zero_copy == "auto" && prop.integrated && prop.canMapHostMemory);
  if (zc && !prop.canMapHostMemory) zc = false;
  try {
    auto backend = std::make_unique<CudaBackend>(zc);
    info.available = true;
    info.zero_copy = zc;
    info.device = std::string(prop.name) + " (sm_" + std::to_string(prop.major) + std::to_string(prop.minor) +
                  (prop.integrated ? ", integrated)" : ")");
    return backend;
  } catch (const std::exception& ex) {
    info.error = ex.what();
    return nullptr;
  }
}

}  // namespace track_fly_drivers::lidar
