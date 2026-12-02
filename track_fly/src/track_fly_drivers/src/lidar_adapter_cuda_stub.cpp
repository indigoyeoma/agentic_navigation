// Built when CUDA is not available: backend:=cuda reports why, backend:=auto uses the CPU.
#include "track_fly_drivers/lidar_adapter_cuda.hpp"

namespace track_fly_drivers::lidar {

std::unique_ptr<Backend> make_cuda_backend(CudaInfo& info, const std::string&) {
  info.error = "track_fly_drivers was built without CUDA (no nvcc found by CMake)";
  return nullptr;
}

}  // namespace track_fly_drivers::lidar
