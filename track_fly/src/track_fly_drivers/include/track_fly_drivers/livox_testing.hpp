// Synthetic MID-360 packets, for tests and the contract tool. Not used by the drivers.
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

#include "track_fly_drivers/livox_wire.hpp"

namespace track_fly_drivers::testing {

// One Cartesian high-precision point packet: `count` points from (x0_mm + i, y_mm, z_mm); every
// `no_return_every`-th point (if > 0) is a "no return" shot at (0, 0, 0).
inline std::vector<uint8_t> point_packet(uint64_t timestamp_ns, uint16_t udp_cnt, uint16_t count = 96,
                                         int32_t x0_mm = 1000, int32_t y_mm = 2000, int32_t z_mm = -300,
                                         int no_return_every = 0, uint16_t time_interval = 4800,
                                         uint8_t time_type = kNoSync) {
  WireHeader h{};
  h.version = 0;
  h.length = static_cast<uint16_t>(sizeof(WireHeader) + count * sizeof(WireHighPoint));
  h.time_interval = time_interval;
  h.dot_num = count;
  h.udp_cnt = udp_cnt;
  h.data_type = kCartesianHigh;
  h.time_type = time_type;
  h.timestamp = timestamp_ns;
  std::vector<uint8_t> out(h.length);
  std::memcpy(out.data(), &h, sizeof(h));
  for (uint16_t i = 0; i < count; ++i) {
    WireHighPoint p{x0_mm + i, y_mm, z_mm, static_cast<uint8_t>(i), static_cast<uint8_t>(i % 3)};
    if (no_return_every > 0 && i % no_return_every == 0) p = WireHighPoint{0, 0, 0, 0, 0};
    std::memcpy(out.data() + sizeof(WireHeader) + i * sizeof(WireHighPoint), &p, sizeof(p));
  }
  return out;
}

inline std::vector<uint8_t> low_point_packet(uint64_t timestamp_ns, uint16_t udp_cnt, uint16_t count = 96) {
  WireHeader h{};
  h.length = static_cast<uint16_t>(sizeof(WireHeader) + count * sizeof(WireLowPoint));
  h.time_interval = 4800;
  h.dot_num = count;
  h.udp_cnt = udp_cnt;
  h.data_type = kCartesianLow;
  h.timestamp = timestamp_ns;
  std::vector<uint8_t> out(h.length);
  std::memcpy(out.data(), &h, sizeof(h));
  for (uint16_t i = 0; i < count; ++i) {
    WireLowPoint p{static_cast<int16_t>(100 + i), -250, 30, 7, 1};
    std::memcpy(out.data() + sizeof(WireHeader) + i * sizeof(WireLowPoint), &p, sizeof(p));
  }
  return out;
}

inline std::vector<uint8_t> imu_packet(uint64_t timestamp_ns, uint16_t udp_cnt, WireImu sample) {
  WireHeader h{};
  h.length = static_cast<uint16_t>(sizeof(WireHeader) + sizeof(WireImu));
  h.dot_num = 1;
  h.udp_cnt = udp_cnt;
  h.data_type = kImu;
  h.timestamp = timestamp_ns;
  std::vector<uint8_t> out(h.length);
  std::memcpy(out.data(), &h, sizeof(h));
  std::memcpy(out.data() + sizeof(h), &sample, sizeof(sample));
  return out;
}

}  // namespace track_fly_drivers::testing
