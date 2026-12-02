// ClockMapper against an exact truth: a drifting sensor clock and a random transport delay.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "track_fly_drivers/clock_mapper.hpp"

using track_fly_drivers::ClockMapper;

namespace {

constexpr int64_t kHostEpoch = 1'763'500'000'000'000'000LL;   // a November 2026 host time
constexpr int64_t kPacketNs = 480'000;                        // 2,083 point packets/s, as the MID-360

// The true host time at which the sensor took a sample at sensor time s.
struct Truth {
  int64_t offset_ns;
  double drift;        // sensor clock rate error: host = offset + s * (1 + drift)
  int64_t host(int64_t sensor_ns) const {
    return offset_ns + sensor_ns + static_cast<int64_t>(std::llround(double(sensor_ns) * drift));
  }
};

double percentile(std::vector<double> v, double p) {
  std::sort(v.begin(), v.end());
  return v[std::size_t(std::round(p / 100. * double(v.size() - 1)))];
}

struct Delay {
  std::mt19937_64 rng{7};
  std::exponential_distribution<double> jitter{1. / 1.5e6};   // mean 1.5 ms of queueing
  std::uniform_real_distribution<double> unit{0., 1.};
  int64_t floor_ns = 300'000;                                 // smallest transport delay, 0.3 ms
  int64_t operator()() {
    int64_t d = floor_ns + static_cast<int64_t>(jitter(rng));
    if (unit(rng) < .01) d += 20'000'000 + static_cast<int64_t>(unit(rng) * 20e6);   // 1 % stalls of 20-40 ms
    return d;
  }
};

}  // namespace

TEST(ClockMapper, MapsTheSensorClockToCaptureTimeWithinTheDelayFloor) {
  const Truth truth{kHostEpoch, 40e-6};
  Delay delay;
  ClockMapper mapper;
  std::vector<double> mapped_error_us, arrival_error_us;
  int64_t sensor = 5'000'000'000;   // the sensor has been powered for 5 s
  for (int i = 0; i < 30 * 2083; ++i, sensor += kPacketNs) {
    const int64_t arrival = truth.host(sensor) + delay();
    mapper.observe(sensor, arrival);
    if (i > 3 * 2083) {
      mapped_error_us.push_back(double(*mapper.map(sensor) - truth.host(sensor)) * 1e-3);
      arrival_error_us.push_back(double(arrival - truth.host(sensor)) * 1e-3);
    }
  }
  // Mapped times sit on the delay floor (0.3 ms late; not observable without PTP) with little spread.
  EXPECT_GT(percentile(mapped_error_us, 1), 250.);
  EXPECT_LT(percentile(mapped_error_us, 99), 420.);
  EXPECT_LT(percentile(mapped_error_us, 100) - percentile(mapped_error_us, 0), 250.);
  // Arrival stamps (what livox_ros_driver2 uses) carry the whole queueing delay.
  EXPECT_GT(percentile(arrival_error_us, 95), 4000.);
  EXPECT_GT(percentile(arrival_error_us, 99.5), 20000.);
  EXPECT_NEAR(mapper.drift_ppm(), 40., 5.);
  EXPECT_EQ(mapper.resets(), 0u);
}

TEST(ClockMapper, NeverMapsLaterThanAnObservedArrival) {
  const Truth truth{kHostEpoch, -25e-6};
  Delay delay;
  ClockMapper mapper;
  int64_t sensor = 1'000'000'000;
  for (int i = 0; i < 20 * 2083; ++i, sensor += kPacketNs) {
    const int64_t arrival = truth.host(sensor) + delay();
    mapper.observe(sensor, arrival);
    ASSERT_LE(*mapper.map(sensor), arrival) << "packet " << i;
  }
}

TEST(ClockMapper, ResetsWhenTheSensorReboots) {
  const Truth truth{kHostEpoch, 0.};
  Delay delay;
  ClockMapper mapper;
  int64_t sensor = 300'000'000'000;
  for (int i = 0; i < 5 * 2083; ++i, sensor += kPacketNs) mapper.observe(sensor, truth.host(sensor) + delay());
  // Power cycle: the sensor clock starts again from zero, 12 s of host time later.
  const Truth rebooted{truth.host(sensor) + 12'000'000'000LL, 0.};
  bool reset = false;
  for (int64_t s = 0; s < 3'000'000'000LL; s += kPacketNs) reset |= mapper.observe(s, rebooted.host(s) + delay());
  EXPECT_TRUE(reset);
  EXPECT_EQ(mapper.resets(), 1u);
  EXPECT_NEAR(double(*mapper.map(2'000'000'000) - rebooted.host(2'000'000'000)), 300e3, 150e3);
}

TEST(ClockMapper, ResetsWhenTheSensorClockJumpsForward) {
  // PTP lock: the packet times suddenly become a different, later clock.
  const Truth truth{kHostEpoch, 0.};
  Delay delay;
  ClockMapper mapper;
  int64_t sensor = 10'000'000'000;
  for (int i = 0; i < 4 * 2083; ++i, sensor += kPacketNs) mapper.observe(sensor, truth.host(sensor) + delay());
  const int64_t jump = 3'600'000'000'000LL;
  const int64_t arrival = truth.host(sensor) + delay();
  EXPECT_TRUE(mapper.observe(sensor + jump, arrival));
}

TEST(ClockMapper, FollowsAForwardStepOfTheHostClock) {
  // An NTP correction moves the host clock 2 s forward; the sensor's does not move.
  Truth truth{kHostEpoch, 0.};
  Delay delay;
  ClockMapper mapper;
  int64_t sensor = 10'000'000'000;
  for (int i = 0; i < 4 * 2083; ++i, sensor += kPacketNs) mapper.observe(sensor, truth.host(sensor) + delay());
  truth.offset_ns += 2'000'000'000;
  const int64_t step_sensor = sensor;
  for (int i = 0; i < 2 * 2083; ++i, sensor += kPacketNs) mapper.observe(sensor, truth.host(sensor) + delay());
  EXPECT_EQ(mapper.resets(), 1u);
  // Within about two buckets (0.5-0.75 s) the mapping is on the new host time again.
  EXPECT_LT(std::llabs(*mapper.map(sensor) - truth.host(sensor)), 1'000'000LL);
  (void)step_sensor;
}

TEST(ClockMapper, AQuarterSecondOfExtraDelayIsNotAReset) {
  // A busy host adds 80 ms to every packet for 300 ms: jitter, not a clock step.
  const Truth truth{kHostEpoch, 0.};
  Delay delay;
  ClockMapper mapper;
  int64_t sensor = 10'000'000'000;
  for (int i = 0; i < 4 * 2083; ++i, sensor += kPacketNs) mapper.observe(sensor, truth.host(sensor) + delay());
  for (int i = 0; i < 625; ++i, sensor += kPacketNs)   // 300 ms
    mapper.observe(sensor, truth.host(sensor) + delay() + 80'000'000);
  for (int i = 0; i < 2083; ++i, sensor += kPacketNs) mapper.observe(sensor, truth.host(sensor) + delay());
  EXPECT_EQ(mapper.resets(), 0u);
  EXPECT_LT(std::llabs(*mapper.map(sensor) - truth.host(sensor)), 600'000LL);
}

TEST(ClockMapper, ReorderingBetweenTheImuAndPointStreamsIsNotAReset) {
  // The two streams are received by different threads: a point packet may be handled after an IMU
  // sample 20 ms newer than it.
  const Truth truth{kHostEpoch, 0.};
  Delay delay;
  ClockMapper mapper;
  int64_t sensor = 10'000'000'000;
  for (int i = 0; i < 4 * 2083; ++i, sensor += kPacketNs) {
    mapper.observe(sensor, truth.host(sensor) + delay());
    if (i % 10 == 0) mapper.observe(sensor + 20'000'000, truth.host(sensor + 20'000'000) + delay());
  }
  EXPECT_EQ(mapper.resets(), 0u);
}

TEST(ClockMapper, KnownTransportDelayIsSubtracted) {
  track_fly_drivers::ClockMapperConfig config;
  config.transport_delay_ns = 300'000;
  const Truth truth{kHostEpoch, 0.};
  Delay delay;
  ClockMapper mapper(config);
  int64_t sensor = 1'000'000'000;
  for (int i = 0; i < 5 * 2083; ++i, sensor += kPacketNs) mapper.observe(sensor, truth.host(sensor) + delay());
  EXPECT_LT(std::llabs(*mapper.map(sensor) - truth.host(sensor)), 120'000LL);
}

TEST(ClockMapper, IsInvalidUntilTheFirstObservation) {
  ClockMapper mapper;
  EXPECT_FALSE(mapper.valid());
  EXPECT_FALSE(mapper.map(0).has_value());
  mapper.observe(1'000, kHostEpoch);
  EXPECT_TRUE(mapper.valid());
  EXPECT_EQ(*mapper.map(1'000), kHostEpoch);
}
