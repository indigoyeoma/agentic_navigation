// Runs the native Livox adapter (lidar::Pipeline, the node's own logic) on one recorded cloud, for the parity
// test against the Python adapter (src/track_fly/test/test_native_adapter.py) and for timing the backends.
//
//   livox_adapter_replay <dir> [--backend cpu|cuda|auto] [--repeat N] [--zero-copy auto|on|off]
//
// <dir> holds what the test writes:
//   layout.json   width, height, point_step, row_step, is_bigendian, fields [[name, offset, datatype, count]]
//   data.bin      the PointCloud2 data
//   config.json   header_ns, arrival_ns, stamp_policy, min_range_m, max_range_m, self_box_m ([] = none),
//                 max_tag_level, deskew, ground, mount {t: [3], q: [4]}, lidar_frame, frame_id
//   poses.txt     one "stamp_ns tx ty tz qx qy qz qw" per line (world <- base_link)
// and gets back world_<backend>.bin (float32 xyz of the first run) and result_<backend>.json.
#include <json/json.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "track_fly_drivers/lidar_adapter_cuda.hpp"
#include "track_fly_drivers/lidar_adapter_pipeline.hpp"

using namespace track_fly_drivers;
using namespace track_fly_drivers::lidar;

namespace {
::Json::Value read_json(const std::string& path) {
  std::ifstream in(path);
  ::Json::Value v;
  ::Json::CharReaderBuilder b;
  std::string errors;
  if (!::Json::parseFromStream(b, in, &v, &errors)) throw std::runtime_error(path + ": " + errors);
  return v;
}
double percentile(std::vector<double> v, double p) {
  std::sort(v.begin(), v.end());
  const double rank = p / 100. * double(v.size() - 1);
  const std::size_t lo = std::size_t(rank), hi = std::min(v.size() - 1, lo + 1);
  return v[lo] + (v[hi] - v[lo]) * (rank - double(lo));
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: livox_adapter_replay <dir> [--backend cpu|cuda|auto] [--repeat N] [--zero-copy auto|on|off]\n");
    return 2;
  }
  const std::string dir = argv[1];
  std::string backend_name = "cpu", zero_copy = "auto";
  int repeat = 1;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--backend") backend_name = v;
    else if (k == "--repeat") repeat = std::max(1, std::stoi(v));
    else if (k == "--zero-copy") zero_copy = v;
    else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
  }
  try {
    const ::Json::Value lj = read_json(dir + "/layout.json"), cj = read_json(dir + "/config.json");
    Layout layout;
    layout.width = lj["width"].asInt64();
    layout.height = lj["height"].asInt64();
    layout.point_step = lj["point_step"].asInt64();
    layout.row_step = lj["row_step"].asInt64();
    layout.is_bigendian = lj["is_bigendian"].asBool();
    for (const auto& f : lj["fields"])
      layout.fields.push_back({f[0].asString(), f[1].asUInt(), uint8_t(f[2].asUInt()), f[3].asUInt()});
    std::ifstream din(dir + "/data.bin", std::ios::binary);
    const std::vector<uint8_t> data((std::istreambuf_iterator<char>(din)), std::istreambuf_iterator<char>());

    PipelineConfig cfg;
    cfg.filter.min_range = cj["min_range_m"].asDouble();
    cfg.filter.max_range = cj["max_range_m"].asDouble();
    cfg.filter.use_box = cj["self_box_m"].size() == 6;
    for (int i = 0; cfg.filter.use_box && i < 6; ++i) cfg.filter.box[i] = float(cj["self_box_m"][i].asDouble());
    cfg.filter.max_tag_level = cj["max_tag_level"].asInt();
    cfg.stamp_policy = cj["stamp_policy"].asString();
    cfg.deskew = cj["deskew"].asBool();
    cfg.ground = cj["ground"].asBool();
    cfg.lidar_frame = cj["lidar_frame"].asString();
    cfg.voxel_m = cj.get("voxel_m", 0.).asDouble();
    for (int i = 0; i < 3; ++i) cfg.base_from_lidar.t[i] = cj["mount"]["t"][i].asDouble();
    for (int i = 0; i < 4; ++i) cfg.base_from_lidar.q[i] = cj["mount"]["q"][i].asDouble();
    const int64_t header_ns = cj["header_ns"].asInt64(), arrival_ns = cj["arrival_ns"].asInt64();
    const std::string frame_id = cj["frame_id"].asString();

    CudaInfo info;
    std::unique_ptr<Backend> backend;
    if (backend_name == "cuda" || backend_name == "auto") {
      backend = make_cuda_backend(info, zero_copy);
      if (!backend) { std::fprintf(stderr, "CUDA unavailable: %s\n", info.error.c_str()); return 3; }
      if (backend_name == "auto")
        backend = std::make_unique<AutoBackend>(std::make_unique<CpuBackend>(), std::move(backend));
    } else {
      backend = std::make_unique<CpuBackend>();
    }
    std::vector<std::pair<int64_t, Transform>> poses;
    std::ifstream pin(dir + "/poses.txt");
    for (std::string line; std::getline(pin, line);) {
      std::istringstream s(line);
      int64_t t;
      Transform p;
      if (s >> t >> p.t[0] >> p.t[1] >> p.t[2] >> p.q[0] >> p.q[1] >> p.q[2] >> p.q[3]) poses.emplace_back(t, p);
    }

    std::vector<double> times;
    std::vector<float> first_world;
    std::string ground, status, warnings;
    int segments = 0;
    double origin[3] = {0, 0, 0};
    int64_t out_stamp = 0;
    for (int r = 0; r < repeat; ++r) {
      // A fresh pipeline per run (the ground tracker refuses a repeated stamp); the backend is reused, as in
      // the node, so its buffers are warm after the first run.
      Pipeline pipe(cfg, std::move(backend), [arrival_ns] { return arrival_ns; });
      pipe.set_sinks([&](const WorldCloud& c) {
                       out_stamp = c.stamp_ns;
                       std::copy(c.origin, c.origin + 3, origin);
                     },
                     [&](const std::string& g) { ground = g; },
                     [&](const std::string& w) { if (r == 0) warnings += w + "\n"; });
      for (const auto& [t, p] : poses) pipe.on_odometry(kWorldFrame, kBodyFrame, t, p);
      const auto t0 = std::chrono::steady_clock::now();
      pipe.on_cloud(frame_id, header_ns, layout, data.data(), data.size());
      times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      if (r == 0) {
        first_world = pipe.last_world();
        segments = pipe.last_segments();
        status = pipe.status_json();
      }
      backend = pipe.release_backend();                    // reused by the next run
    }
    std::ofstream(dir + "/world_" + backend_name + ".bin", std::ios::binary)
        .write(reinterpret_cast<const char*>(first_world.data()), std::streamsize(first_world.size() * sizeof(float)));
    track_fly_drivers::Json j;
    j.add("backend", backend_name).add("device", info.available ? info.device : std::string("CPU"))
        .add("zero_copy", info.zero_copy).add("points_out", uint64_t(first_world.size() / 3))
        .add("segments", segments).add("stamp_ns", out_stamp)
        .precise("origin_x", origin[0]).precise("origin_y", origin[1]).precise("origin_z", origin[2])
        .add("repeat", repeat)
        .precise("ms_first", times.front())
        .precise("ms_min", *std::min_element(times.begin(), times.end()))
        .precise("ms_p50", percentile(times, 50.)).precise("ms_p90", percentile(times, 90.))
        .add("warnings", warnings);
    j.raw("status", status);
    j.raw("ground", ground.empty() ? "null" : ground);
    std::ofstream(dir + "/result_" + backend_name + ".json") << j.str();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "livox_adapter_replay: %s\n", e.what());
    return 1;
  }
}
