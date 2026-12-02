// Livox MID-360 wire format, packet decoding and frame assembly. No ROS, no SDK, no I/O.
//
// The structs mirror Livox SDK2's packed LivoxLidarEthernetPacket and raw point types (livox_lidar_def.h,
// little endian, #pragma pack(1)); mid360_driver.cpp static_asserts that they match the SDK's. A point
// packet carries dot_num points spread evenly over time_interval (0.1 us units); the first point is at
// the packet timestamp. Checked against the live sensor on 2026-11-13 (Agentic_Navigation's passive
// bridge): 2,086 point packets/s of 96 points, 201 IMU packets/s.
//
// Output points use livox_ros_driver2's PointCloud2 layout for xfer_format 0 (LivoxPointXyzrtlt, 26
// bytes): x, y, z, intensity float32; tag, line uint8; timestamp float64 = absolute host nanoseconds.
// That is what livox_adapter (livox_cloud.parse_points / parse_point_times) and the patched FAST-LIO
// (lidar_type 5) read. "No return" shots stay at exactly (0, 0, 0) unless drop_no_return is set, and
// line is the point's index in its packet modulo 4, both as the console's driver does.
//
// Difference from livox_ros_driver2 (deliberate, see clock_mapper.hpp): times come from the sensor's
// own clock mapped to the host clock, and frames are cut at multiples of frame_period_ns of SENSOR
// time, so neither the stamps nor the frame boundaries move with network or scheduling jitter.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace track_fly_drivers {

#pragma pack(push, 1)
struct WireHeader {
  uint8_t version;
  uint16_t length;         // whole packet, header included
  uint16_t time_interval;  // 0.1 us, for the whole packet
  uint16_t dot_num;
  uint16_t udp_cnt;
  uint8_t frame_cnt;
  uint8_t data_type;       // 0 IMU, 1 Cartesian 32-bit mm, 2 Cartesian 16-bit cm, 3 spherical
  uint8_t time_type;       // 0 no sync (sensor boot clock), 1 PTP/gPTP, 2 GPS
  uint8_t rsvd[12];
  uint32_t crc32;
  uint64_t timestamp;      // ns, first point
};
struct WireHighPoint {
  int32_t x, y, z;         // mm
  uint8_t reflectivity, tag;
};
struct WireLowPoint {
  int16_t x, y, z;         // cm
  uint8_t reflectivity, tag;
};
struct WireImu {
  float gyro_x, gyro_y, gyro_z;  // rad/s
  float acc_x, acc_y, acc_z;     // g
};
// livox_ros_driver2's LivoxPointXyzrtlt
struct CloudPoint {
  float x, y, z, intensity;
  uint8_t tag, line;
  double timestamp;
};
#pragma pack(pop)

static_assert(sizeof(WireHeader) == 36, "Livox packet header is 36 bytes");
static_assert(sizeof(WireHighPoint) == 14 && sizeof(WireLowPoint) == 8 && sizeof(WireImu) == 24,
              "Livox raw point sizes");
static_assert(sizeof(CloudPoint) == 26, "livox_ros_driver2 PointCloud2 point is 26 bytes");

enum DataType : uint8_t { kImu = 0, kCartesianHigh = 1, kCartesianLow = 2, kSpherical = 3 };
enum TimeType : uint8_t { kNoSync = 0, kPtp = 1, kGps = 2 };

struct Packet {
  WireHeader header;
  const uint8_t* data = nullptr;  // points or the IMU sample, inside the caller's buffer
  std::size_t data_bytes = 0;
};

// Decode and validate one UDP payload (or the SDK's packet pointer and its length field).
inline std::optional<Packet> parse_packet(const uint8_t* buffer, std::size_t size, std::string* why = nullptr) {
  auto fail = [&](const char* reason) -> std::optional<Packet> {
    if (why) *why = reason;
    return std::nullopt;
  };
  if (buffer == nullptr || size < sizeof(WireHeader)) return fail("shorter than a packet header");
  Packet packet;
  std::memcpy(&packet.header, buffer, sizeof(WireHeader));
  const WireHeader& h = packet.header;
  if (h.length != size) return fail("length field does not match the datagram");
  packet.data = buffer + sizeof(WireHeader);
  packet.data_bytes = size - sizeof(WireHeader);
  std::size_t expected = 0;
  switch (h.data_type) {
    case kImu: expected = sizeof(WireImu); break;
    case kCartesianHigh: expected = std::size_t(h.dot_num) * sizeof(WireHighPoint); break;
    case kCartesianLow: expected = std::size_t(h.dot_num) * sizeof(WireLowPoint); break;
    default: return fail("unsupported data type (only Cartesian points and IMU)");
  }
  if (h.data_type != kImu && h.dot_num == 0) return fail("point packet without points");
  if (packet.data_bytes != expected) return fail("payload size does not match the point count");
  if (h.time_type > kGps) return fail("unknown time type");
  return packet;
}

inline WireImu imu_sample(const Packet& packet) {
  WireImu imu;
  std::memcpy(&imu, packet.data, sizeof(WireImu));
  return imu;
}

// Nanoseconds between consecutive points of a packet (the console's driver: time_interval * 100 / dot_num).
inline double point_interval_ns(const WireHeader& h) {
  return h.dot_num ? double(h.time_interval) * 100. / double(h.dot_num) : 0.;
}

// Lost packets from a 16-bit packet counter; one counter per data type.
class SequenceCounter {
 public:
  // Returns how many packets were missed before this one (0 for the first or a restart).
  uint32_t update(uint16_t count) {
    uint32_t lost = 0;
    if (has_last_) {
      const uint16_t gap = static_cast<uint16_t>(count - last_ - 1);
      const uint16_t behind = static_cast<uint16_t>(last_ - count);
      if (gap < 4096) {
        lost = gap;
      } else if (behind < 4096) {
        // Older than the newest seen: a reordered packet. It was counted as lost when it was skipped.
        ++reordered_;
        if (lost_ > 0) --lost_;
        ++packets_;
        return 0;
      } else {
        ++restarts_;                // the sensor restarted its counter, not 4,000 lost packets
      }
    }
    last_ = count;
    has_last_ = true;
    lost_ += lost;
    ++packets_;
    return lost;
  }
  uint64_t lost() const { return lost_; }
  uint64_t packets() const { return packets_; }
  uint64_t restarts() const { return restarts_; }
  uint64_t reordered() const { return reordered_; }
  void clear() { has_last_ = false; }

 private:
  uint16_t last_ = 0;
  bool has_last_ = false;
  uint64_t lost_ = 0, packets_ = 0, restarts_ = 0, reordered_ = 0;
};

struct AssemblerConfig {
  int64_t frame_period_ns = 100'000'000;
  bool drop_no_return = false;
  std::size_t max_points = 200'000;   // per frame; the rest is counted as overflow
  uint8_t line_count = 4;             // MID-360
};

struct Frame {
  int64_t index = 0;               // frame number: sensor time / frame period
  int64_t stamp_ns = 0;            // host time of the first point (the PointCloud2 header stamp)
  int64_t last_point_ns = 0;       // host time of the last point
  int64_t first_sensor_ns = 0;
  std::vector<CloudPoint> points;
  uint32_t packets = 0;
  uint32_t returns = 0;            // points that are not "no return" shots
  uint32_t overflow = 0;
};

// Collects point packets into frames of frame_period_ns of sensor time.
class FrameAssembler {
 public:
  explicit FrameAssembler(AssemblerConfig config = {}) : config_(config) {}

  // Add one point packet whose first point is at host time host_first_ns (sensor_first_ns on the
  // sensor clock). Completed frames are appended to `done` (a packet straddling a frame boundary
  // completes a frame in its middle).
  void add(const Packet& packet, int64_t sensor_first_ns, int64_t host_first_ns, std::vector<Frame>& done) {
    const WireHeader& h = packet.header;
    const double step = point_interval_ns(h);
    for (uint16_t i = 0; i < h.dot_num; ++i) {
      const int64_t offset = static_cast<int64_t>(std::llround(step * i));
      const int64_t sensor_ns = sensor_first_ns + offset;
      const int64_t index = floor_div(sensor_ns, config_.frame_period_ns);
      if (!open_ || index > current_.index) {
        if (open_ && !current_.points.empty()) done.push_back(std::move(current_));
        current_ = Frame();
        current_.index = index;
        current_.points.reserve(reserve_);
        open_ = true;
      } else if (index < current_.index) {
        ++late_points_;        // out-of-order packet from the previous frame: kept in this one
      }
      CloudPoint p{};
      if (h.data_type == kCartesianHigh) {
        WireHighPoint raw;
        std::memcpy(&raw, packet.data + std::size_t(i) * sizeof(WireHighPoint), sizeof(raw));
        p.x = float(raw.x / 1000.); p.y = float(raw.y / 1000.); p.z = float(raw.z / 1000.);
        p.intensity = raw.reflectivity;
        p.tag = raw.tag;
      } else {
        WireLowPoint raw;
        std::memcpy(&raw, packet.data + std::size_t(i) * sizeof(WireLowPoint), sizeof(raw));
        p.x = float(raw.x / 100.); p.y = float(raw.y / 100.); p.z = float(raw.z / 100.);
        p.intensity = raw.reflectivity;
        p.tag = raw.tag;
      }
      const bool no_return = p.x == 0.f && p.y == 0.f && p.z == 0.f;
      if (no_return && config_.drop_no_return) continue;
      p.line = static_cast<uint8_t>(i % config_.line_count);
      const int64_t host_ns = host_first_ns + offset;
      p.timestamp = static_cast<double>(host_ns);
      if (current_.points.empty()) {
        current_.stamp_ns = host_ns;
        current_.first_sensor_ns = sensor_ns;
      }
      if (current_.points.size() >= config_.max_points) {
        ++current_.overflow;
        continue;
      }
      current_.points.push_back(p);
      current_.last_point_ns = host_ns;
      current_.returns += !no_return;
    }
    if (open_) ++current_.packets;
    reserve_ = std::max<std::size_t>(reserve_, current_.points.size());
  }

  // The frame being filled, when it has points (e.g. the sensor stopped sending).
  std::optional<Frame> flush() {
    if (!open_ || current_.points.empty()) return std::nullopt;
    Frame out = std::move(current_);
    current_ = Frame();
    open_ = false;
    return out;
  }

  // Forget the frame being filled (the clock mapping was reset: its times are no longer comparable).
  void clear() {
    current_ = Frame();
    open_ = false;
  }

  bool has_points() const { return open_ && !current_.points.empty(); }
  int64_t open_last_point_ns() const { return current_.last_point_ns; }
  uint64_t late_points() const { return late_points_; }
  const AssemblerConfig& config() const { return config_; }

 private:
  static int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
  }

  AssemblerConfig config_;
  Frame current_;
  bool open_ = false;
  std::size_t reserve_ = 25'000;
  uint64_t late_points_ = 0;
};

// PointField layout of CloudPoint, as livox_ros_driver2 declares it (name, offset, datatype, count).
struct FieldSpec {
  const char* name;
  uint32_t offset;
  uint8_t datatype;   // sensor_msgs/PointField constants: FLOAT32 7, UINT8 2, FLOAT64 8
};
inline constexpr FieldSpec kCloudFields[] = {
    {"x", 0, 7}, {"y", 4, 7}, {"z", 8, 7}, {"intensity", 12, 7},
    {"tag", 16, 2}, {"line", 17, 2}, {"timestamp", 18, 8},
};

}  // namespace track_fly_drivers
