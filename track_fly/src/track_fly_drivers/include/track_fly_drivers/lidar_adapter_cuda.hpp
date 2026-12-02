// CUDA backend of the Livox adapter (src/lidar_adapter_cuda.cu): the same parse / filter / deskew as
// lidar::CpuBackend, run on the GPU. On an integrated GPU (Jetson Orin: CPU and GPU share DRAM) the cloud
// is read from and written to pinned, mapped host memory, so no device copies are made.
#pragma once

#include <memory>
#include <string>

#include "track_fly_drivers/lidar_adapter_core.hpp"

namespace track_fly_drivers::lidar {

struct CudaInfo {
  bool available = false;
  std::string device;        // e.g. "Orin (sm_87, integrated)"
  bool zero_copy = false;    // input/output in mapped host memory
  std::string error;         // why it is not available
};

// nullptr (with info.error) when the package was built without CUDA or no GPU can be used.
// zero_copy: "auto" (integrated GPUs), "on" or "off".
std::unique_ptr<Backend> make_cuda_backend(CudaInfo& info, const std::string& zero_copy = "auto");

}  // namespace track_fly_drivers::lidar
