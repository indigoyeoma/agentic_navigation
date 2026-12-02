// MID-360 packet decoding and frame assembly.
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "track_fly_drivers/livox_testing.hpp"
#include "track_fly_drivers/livox_wire.hpp"

using namespace track_fly_drivers;
using namespace track_fly_drivers::testing;

namespace {
constexpr int64_t kOffset = 1'763'500'000'000'000'000LL;   // host = sensor + kOffset in these tests

std::vector<Frame> feed(FrameAssembler& assembler, int64_t first_sensor_ns, int packets, int64_t step_ns = 480'000,
                        int no_return_every = 0) {
  std::vector<Frame> done;
  for (int i = 0; i < packets; ++i) {
    const int64_t t = first_sensor_ns + i * step_ns;
    const auto bytes = point_packet(uint64_t(t), uint16_t(i), 96, 1000, 2000, -300, no_return_every);
    const auto packet = parse_packet(bytes.data(), bytes.size());
    EXPECT_TRUE(packet.has_value());
    assembler.add(*packet, t, t + kOffset, done);
  }
  return done;
}
}  // namespace

TEST(LivoxWire, ParsesAPointPacket) {
  const auto bytes = point_packet(123'456'789, 7);
  std::string why;
  const auto packet = parse_packet(bytes.data(), bytes.size(), &why);
  ASSERT_TRUE(packet.has_value()) << why;
  EXPECT_EQ(bytes.size(), 36u + 96u * 14u);   // 1,380 bytes, as measured on the live sensor
  EXPECT_EQ(packet->header.dot_num, 96);
  EXPECT_EQ(packet->header.udp_cnt, 7);
  EXPECT_EQ(packet->header.timestamp, 123'456'789u);
  EXPECT_DOUBLE_EQ(point_interval_ns(packet->header), 5000.);
}

TEST(LivoxWire, ParsesAnImuPacket) {
  const auto bytes = imu_packet(42, 3, WireImu{.1f, -.2f, .3f, 0.f, 0.f, -0.988f});
  const auto packet = parse_packet(bytes.data(), bytes.size());
  ASSERT_TRUE(packet.has_value());
  EXPECT_EQ(bytes.size(), 60u);              // as measured on the live sensor
  const WireImu imu = imu_sample(*packet);
  EXPECT_FLOAT_EQ(imu.gyro_y, -.2f);
  EXPECT_FLOAT_EQ(imu.acc_z, -0.988f);
}

TEST(LivoxWire, RejectsMalformedPackets) {
  auto bytes = point_packet(1, 1);
  std::string why;
  EXPECT_FALSE(parse_packet(bytes.data(), bytes.size() - 1, &why));
  EXPECT_EQ(why, "length field does not match the datagram");
  EXPECT_FALSE(parse_packet(bytes.data(), 10, &why));
  WireHeader h;
  std::memcpy(&h, bytes.data(), sizeof(h));
  h.data_type = kSpherical;
  std::memcpy(bytes.data(), &h, sizeof(h));
  EXPECT_FALSE(parse_packet(bytes.data(), bytes.size(), &why));
  h.data_type = kCartesianHigh;
  h.dot_num = 95;                            // payload no longer matches
  std::memcpy(bytes.data(), &h, sizeof(h));
  EXPECT_FALSE(parse_packet(bytes.data(), bytes.size(), &why));
  EXPECT_EQ(why, "payload size does not match the point count");
}

TEST(FrameAssembler, CutsFramesAtMultiplesOfTheSensorPeriod) {
  FrameAssembler assembler;
  // 0.35 s of packets starting 30 ms into a frame: frames 50 (partial), 51, 52 complete; 53 open.
  const auto done = feed(assembler, 5'030'000'000LL, 730);
  ASSERT_EQ(done.size(), 3u);
  EXPECT_EQ(done[0].index, 50);
  EXPECT_EQ(done[1].index, 51);
  EXPECT_EQ(done[2].index, 52);
  EXPECT_EQ(done[0].first_sensor_ns, 5'030'000'000LL);        // the stream began inside frame 50
  for (const auto& frame : done) {
    EXPECT_GE(frame.first_sensor_ns, frame.index * 100'000'000LL);
    if (frame.index > 50) {
      EXPECT_LT(frame.first_sensor_ns, frame.index * 100'000'000LL + 5'000);  // within one point
    }
    EXPECT_EQ(frame.stamp_ns, frame.first_sensor_ns + kOffset);
    EXPECT_DOUBLE_EQ(frame.points.front().timestamp, double(frame.stamp_ns));
    EXPECT_LT(frame.last_point_ns - frame.stamp_ns, 100'000'000LL);
  }
  // A full frame holds 100 ms of points: 20,000 points at 5 us.
  EXPECT_EQ(done[1].points.size(), 20'000u);
  EXPECT_TRUE(assembler.has_points());
  const auto rest = assembler.flush();
  ASSERT_TRUE(rest.has_value());
  EXPECT_EQ(rest->index, 53);
  EXPECT_FALSE(assembler.has_points());
}

TEST(FrameAssembler, ConvertsPointsLikeTheLivoxDriver) {
  FrameAssembler assembler;
  std::vector<Frame> done;
  const auto bytes = point_packet(2'000'000'000, 0, 96, 1234, -567, 89);
  assembler.add(*parse_packet(bytes.data(), bytes.size()), 2'000'000'000, 2'000'000'000 + kOffset, done);
  const auto frame = assembler.flush();
  ASSERT_TRUE(frame.has_value());
  ASSERT_EQ(frame->points.size(), 96u);
  for (std::size_t i = 0; i < 96; ++i) {
    const CloudPoint& p = frame->points[i];
    EXPECT_FLOAT_EQ(p.x, float((1234 + int(i)) / 1000.));
    EXPECT_FLOAT_EQ(p.y, -0.567f);
    EXPECT_FLOAT_EQ(p.z, 0.089f);
    EXPECT_FLOAT_EQ(p.intensity, float(i));
    EXPECT_EQ(p.tag, i % 3);
    EXPECT_EQ(p.line, i % 4);                 // livox_ros_driver2: index in the packet modulo 4
    EXPECT_DOUBLE_EQ(p.timestamp, double(2'000'000'000 + kOffset + int64_t(i) * 5'000));
  }
}

TEST(FrameAssembler, KeepsOrDropsNoReturnShots) {
  FrameAssembler keep;
  feed(keep, 1'000'000'000, 10, 480'000, 2);
  const auto kept = keep.flush();
  ASSERT_TRUE(kept.has_value());
  EXPECT_EQ(kept->points.size(), 960u);
  EXPECT_EQ(kept->returns, 480u);
  AssemblerConfig config;
  config.drop_no_return = true;
  FrameAssembler drop(config);
  feed(drop, 1'000'000'000, 10, 480'000, 2);
  const auto dropped = drop.flush();
  ASSERT_TRUE(dropped.has_value());
  EXPECT_EQ(dropped->points.size(), 480u);
  for (const auto& p : dropped->points) EXPECT_FALSE(p.x == 0.f && p.y == 0.f && p.z == 0.f);
}

TEST(FrameAssembler, SplitsAPacketThatStraddlesABoundary) {
  FrameAssembler assembler;
  std::vector<Frame> done;
  // First point 0.2 ms before the 3.0 s boundary: 40 points in frame 29, 56 in frame 30.
  const int64_t t = 2'999'800'000;
  const auto bytes = point_packet(uint64_t(t), 0);
  assembler.add(*parse_packet(bytes.data(), bytes.size()), t, t + kOffset, done);
  ASSERT_EQ(done.size(), 1u);
  EXPECT_EQ(done[0].index, 29);
  EXPECT_EQ(done[0].points.size(), 40u);
  const auto rest = assembler.flush();
  ASSERT_TRUE(rest.has_value());
  EXPECT_EQ(rest->index, 30);
  EXPECT_EQ(rest->points.size(), 56u);
  EXPECT_EQ(rest->first_sensor_ns, 3'000'000'000);
}

TEST(FrameAssembler, ConvertsLowPrecisionPoints) {
  FrameAssembler assembler;
  std::vector<Frame> done;
  const auto bytes = low_point_packet(1'000'000'000, 0);
  assembler.add(*parse_packet(bytes.data(), bytes.size()), 1'000'000'000, 1'000'000'000 + kOffset, done);
  const auto frame = assembler.flush();
  ASSERT_TRUE(frame.has_value());
  EXPECT_FLOAT_EQ(frame->points[5].x, 1.05f);
  EXPECT_FLOAT_EQ(frame->points[5].y, -2.5f);
  EXPECT_FLOAT_EQ(frame->points[5].z, 0.3f);
}

TEST(FrameAssembler, KeepsALatePacketInTheOpenFrame) {
  FrameAssembler assembler;
  feed(assembler, 1'050'000'000, 300);           // into frame 11
  std::vector<Frame> done;
  const int64_t late = 1'099'000'000;           // a packet of frame 10 that arrives after frame 11 began
  const auto bytes = point_packet(uint64_t(late), 999);
  assembler.add(*parse_packet(bytes.data(), bytes.size()), late, late + kOffset, done);
  EXPECT_TRUE(done.empty());
  EXPECT_EQ(assembler.late_points(), 96u);
}

TEST(FrameAssembler, CapsTheFrameSize) {
  AssemblerConfig config;
  config.max_points = 1000;
  FrameAssembler assembler(config);
  feed(assembler, 1'000'000'000, 20);
  const auto frame = assembler.flush();
  ASSERT_TRUE(frame.has_value());
  EXPECT_EQ(frame->points.size(), 1000u);
  EXPECT_EQ(frame->overflow, 920u);
}

TEST(SequenceCounter, CountsLostPacketsAcrossTheWrap) {
  SequenceCounter counter;
  EXPECT_EQ(counter.update(65533), 0u);
  EXPECT_EQ(counter.update(65534), 0u);
  EXPECT_EQ(counter.update(65535), 0u);
  EXPECT_EQ(counter.update(0), 0u);
  EXPECT_EQ(counter.update(5), 4u);
  EXPECT_EQ(counter.update(40000), 0u);         // a jump this large is a restart of the counter
  EXPECT_EQ(counter.lost(), 4u);
  EXPECT_EQ(counter.restarts(), 1u);
}

TEST(SequenceCounter, AReorderedPacketIsNotLostOrARestart) {
  SequenceCounter counter;
  counter.update(10);
  EXPECT_EQ(counter.update(12), 1u);            // 11 missing so far
  EXPECT_EQ(counter.update(11), 0u);            // ... it arrives late
  EXPECT_EQ(counter.update(13), 0u);
  EXPECT_EQ(counter.lost(), 0u);
  EXPECT_EQ(counter.reordered(), 1u);
  EXPECT_EQ(counter.restarts(), 0u);
}
