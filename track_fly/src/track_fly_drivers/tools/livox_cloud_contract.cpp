// Writes one frame assembled from synthetic MID-360 packets exactly as mid360_driver would publish it:
//   <dir>/layout.json   PointCloud2 header fields (width, height, point_step, row_step, fields, stamp)
//   <dir>/data.bin      PointCloud2 data
//   <dir>/expected.json what the frame must contain (first and last point, counts)
// The Python test (src/track_fly/test/test_native_drivers.py) reads it with livox_cloud.parse_points,
// parse_point_times and point_offsets_ns, the functions livox_adapter applies to a live cloud.
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "track_fly_drivers/livox_testing.hpp"
#include "track_fly_drivers/livox_wire.hpp"
#include "track_fly_drivers/status.hpp"

using namespace track_fly_drivers;

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: livox_cloud_contract <output directory>\n");
    return 2;
  }
  const std::string dir = argv[1];
  const int64_t offset = 1'763'500'000'000'000'000LL;     // host = sensor + offset
  FrameAssembler assembler;
  std::vector<Frame> done;
  // 210 packets from 0.1 s: frame 1 complete (208.3 packets), the rest opens frame 2.
  for (int i = 0; i < 210; ++i) {
    const int64_t t = 100'000'000 + int64_t(i) * 480'000;
    const auto bytes = testing::point_packet(uint64_t(t), uint16_t(i), 96, 1000 + i, -2000, 500, 3);
    const auto packet = parse_packet(bytes.data(), bytes.size());
    if (!packet) return 1;
    assembler.add(*packet, t, t + offset, done);
  }
  if (done.size() != 1) {
    std::fprintf(stderr, "expected one complete frame, got %zu\n", done.size());
    return 1;
  }
  const Frame& frame = done.front();
  std::ofstream data(dir + "/data.bin", std::ios::binary);
  data.write(reinterpret_cast<const char*>(frame.points.data()),
             std::streamsize(frame.points.size() * sizeof(CloudPoint)));
  std::string fields = "[";
  for (std::size_t i = 0; i < std::size(kCloudFields); ++i) {
    char item[96];
    std::snprintf(item, sizeof(item), "%s[\"%s\",%u,%u,1]", i ? "," : "", kCloudFields[i].name,
                  kCloudFields[i].offset, unsigned(kCloudFields[i].datatype));
    fields += item;
  }
  fields += "]";
  Json layout;
  layout.add("width", uint64_t(frame.points.size()))
      .add("height", 1)
      .add("point_step", unsigned(sizeof(CloudPoint)))
      .add("row_step", uint64_t(frame.points.size() * sizeof(CloudPoint)))
      .add("is_bigendian", false)
      .raw("fields", fields)
      .add("stamp_ns", frame.stamp_ns);
  std::ofstream(dir + "/layout.json") << layout.str();
  const CloudPoint& first = frame.points.front();
  const CloudPoint& last = frame.points.back();
  Json expected;
  expected.add("points", uint64_t(frame.points.size()))
      .add("returns", uint64_t(frame.returns))
      .add("first_x", double(first.x)).add("first_y", double(first.y)).add("first_z", double(first.z))
      .add("last_x", double(last.x))
      .add("first_time_ns", int64_t(first.timestamp)).add("last_time_ns", int64_t(last.timestamp))
      .add("frame_index", frame.index);
  std::ofstream(dir + "/expected.json") << expected.str();
  return 0;
}
