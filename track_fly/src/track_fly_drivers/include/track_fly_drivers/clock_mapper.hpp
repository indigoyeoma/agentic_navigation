// Sensor clock -> host clock, from (sensor time, host arrival time) pairs. No ROS, no I/O.
//
// A MID-360 that is not synchronised by PTP/gPTP stamps every packet with its own clock (nanoseconds
// since it was powered). livox_ros_driver2 throws that stamp away and uses the host clock at the moment
// the SDK callback runs, so every point and IMU time carries the network, kernel and SDK queueing delay
// of its packet: a positive, variable delay of a fraction of a millisecond to tens of milliseconds when
// the host is busy. ClockMapper keeps the sensor's own, jitter-free timing and only estimates where the
// sensor clock sits on the host clock:
//
//   * every observation gives an upper bound on the offset: arrival - sensor >= offset + floor, where
//     floor is the smallest transport delay (not observable without PTP; see transport_delay_ns);
//   * observations are grouped into buckets of sensor time; the minimum of a bucket is the delay floor
//     seen in it (2,000 packets/s give hundreds of samples per bucket, so it is close to the floor);
//   * the drift of the sensor crystal (tens of ppm, i.e. milliseconds per minute) is the least-squares
//     slope through the bucket minima of the window, limited to max_drift_ppm; the intercept is the
//     lower support line under those minima, so a mapped time is never later than a measured arrival;
//   * a sensor clock that runs backwards (more than backwards_ns), or an arrival earlier than the mapping allows by more than
//     jump_ns (the sensor rebooted, or PTP took over), resets the estimate.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace track_fly_drivers {

struct ClockMapperConfig {
  int64_t bucket_ns = 250'000'000;      // sensor-time bucket for the delay-floor minimum
  int64_t window_ns = 10'000'000'000;   // buckets used for the drift fit
  int64_t jump_ns = 50'000'000;         // a disagreement beyond this is a clock jump, not jitter
  int64_t backwards_ns = 500'000'000;   // a sensor time this far behind the newest is a reboot
  std::size_t min_buckets_for_drift = 8;  // 2 s of buckets before a slope is estimated
  double max_drift_ppm = 300.;
  int64_t transport_delay_ns = 0;       // known minimum delay, subtracted from every mapped time
};

class ClockMapper {
 public:
  explicit ClockMapper(ClockMapperConfig config = {}) : config_(config) {}

  // Feed one packet. Returns true when this observation reset the estimate.
  bool observe(int64_t sensor_ns, int64_t arrival_ns) {
    const int64_t offset = arrival_ns - sensor_ns;
    bool reset = false;
    if (valid_) {
      // IMU and point packets arrive on separate sockets and threads, so a few milliseconds of
      // reordering between the two streams is normal; a rebooted sensor goes back by seconds.
      const bool backwards = sensor_ns + config_.backwards_ns < latest_sensor_ns_;
      const bool impossible = offset < predicted_offset(sensor_ns) - config_.jump_ns;
      if (backwards || impossible) {
        clear();
        reset = true;
        ++resets_;
      }
    }
    latest_sensor_ns_ = std::max(latest_sensor_ns_, sensor_ns);
    const int64_t key = floor_div(sensor_ns, config_.bucket_ns);
    if (buckets_.empty() || key > buckets_.back().key) {
      // A completed bucket whose every packet was far later than the mapping allows means the host
      // clock stepped forward (an NTP correction) or the sensor's stepped back by under 1 ms: the
      // lower envelope would hold the old mapping for a whole window, so start again. Two buckets in a
      // row are required, so one stalled half second of network (all packets late) is not a reset.
      if (valid_ && buckets_.size() >= 2) {
        const bool high =
            buckets_.back().min_offset_ns > predicted_offset(buckets_.back().sensor_ns) + config_.jump_ns;
        high_streak_ = high ? high_streak_ + 1 : 0;
        if (high_streak_ >= 2) {
          clear();
          reset = true;
          ++resets_;
        }
      }
      buckets_.push_back({key, sensor_ns, offset});
      while (buckets_.size() > 1 &&
             buckets_.back().sensor_ns - buckets_.front().sensor_ns > config_.window_ns) {
        buckets_.pop_front();
      }
      refit();
    } else {
      // Same (or an older, late) bucket: keep the smallest delay seen in it.
      Bucket* bucket = &buckets_.back();
      for (auto it = buckets_.rbegin(); it != buckets_.rend(); ++it) {
        if (it->key == key) { bucket = &*it; break; }
      }
      if (offset < bucket->min_offset_ns) {
        bucket->min_offset_ns = offset;
        bucket->sensor_ns = sensor_ns;
        refit();
      }
    }
    ++observations_;
    // Residual delay of this packet over the mapping: what an arrival-time stamp would have added.
    last_residual_ns_ = arrival_ns - map_unchecked(sensor_ns);
    return reset;
  }

  bool valid() const { return valid_; }

  // Host time of a sensor time; nullopt before the first observation.
  std::optional<int64_t> map(int64_t sensor_ns) const {
    if (!valid_) return std::nullopt;
    return map_unchecked(sensor_ns);
  }

  void clear() {
    buckets_.clear();
    valid_ = false;
    latest_sensor_ns_ = std::numeric_limits<int64_t>::min();
    slope_ = 0.;
    high_streak_ = 0;
  }

  // Diagnostics.
  double drift_ppm() const { return slope_ * 1e6; }
  int64_t offset_ns() const { return valid_ ? intercept_ns_ - config_.transport_delay_ns : 0; }
  uint64_t resets() const { return resets_; }
  uint64_t observations() const { return observations_; }
  int64_t last_residual_ns() const { return last_residual_ns_; }
  std::size_t buckets() const { return buckets_.size(); }
  const ClockMapperConfig& config() const { return config_; }

 private:
  struct Bucket {
    int64_t key;
    int64_t sensor_ns;      // sensor time of the minimum
    int64_t min_offset_ns;  // smallest arrival - sensor in the bucket
  };

  static int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
  }

  // Offsets are near 1.8e18 ns (host epoch minus sensor boot time), where a double resolves only 256 ns:
  // the absolute part stays an integer and only the drift term (small) is computed in floating point.
  int64_t predicted_offset(int64_t sensor_ns) const {
    return intercept_ns_ + static_cast<int64_t>(std::llround(slope_ * static_cast<double>(sensor_ns - reference_ns_)));
  }

  int64_t map_unchecked(int64_t sensor_ns) const {
    return sensor_ns + predicted_offset(sensor_ns) - config_.transport_delay_ns;
  }

  static constexpr double kOutlierNs = 1'000'000.;   // bucket minima normally lie within 0.1 ms of the floor

  // (slope, intercept at reference_ns_, relative to the first bucket's minimum) over the used buckets.
  std::optional<std::pair<double, double>> line_through(const std::vector<char>& use) const {
    double n = 0., mt = 0., mo = 0.;
    for (std::size_t i = 0; i < use.size(); ++i) {
      if (!use[i]) continue;
      n += 1.;
      mt += static_cast<double>(buckets_[i].sensor_ns - reference_ns_);
      mo += static_cast<double>(buckets_[i].min_offset_ns - buckets_[0].min_offset_ns);
    }
    if (n < 2.) return std::nullopt;
    mt /= n;
    mo /= n;
    double stt = 0., sto = 0.;
    for (std::size_t i = 0; i < use.size(); ++i) {
      if (!use[i]) continue;
      const double t = static_cast<double>(buckets_[i].sensor_ns - reference_ns_) - mt;
      const double o = static_cast<double>(buckets_[i].min_offset_ns - buckets_[0].min_offset_ns) - mo;
      stt += t * t;
      sto += t * o;
    }
    if (stt <= 0.) return std::nullopt;
    const double slope = sto / stt;
    return std::make_pair(slope, mo - slope * mt);
  }

  void refit() {
    reference_ns_ = buckets_.back().sensor_ns;
    double slope = 0.;
    // Only complete buckets inform the slope: the newest one is still filling up and its minimum
    // is biased upwards. Every bucket (the newest too) bounds the intercept.
    const std::size_t complete = buckets_.size() - 1;
    if (complete >= config_.min_buckets_for_drift) {
      // Least squares through the bucket minima, then again without the buckets that lie far above
      // that line: a bucket in which the host delayed every packet (CPU starvation) is not the floor.
      std::vector<char> use(complete, 1);
      for (int pass = 0; pass < 2; ++pass) {
        const auto fit = line_through(use);
        if (!fit) break;
        slope = fit->first;
        if (pass == 1) break;
        std::size_t kept = 0;
        for (std::size_t i = 0; i < complete; ++i) {
          const double t = static_cast<double>(buckets_[i].sensor_ns - reference_ns_);
          const double residual = static_cast<double>(buckets_[i].min_offset_ns - buckets_[0].min_offset_ns) -
                                  (fit->second + fit->first * t);
          use[i] = residual <= kOutlierNs;
          kept += use[i];
        }
        if (kept < config_.min_buckets_for_drift) break;
      }
      const double limit = config_.max_drift_ppm * 1e-6;
      slope = std::clamp(slope, -limit, limit);
    }
    slope_ = slope;
    // Lower support line with this slope through the reference: below every bucket minimum.
    int64_t intercept = std::numeric_limits<int64_t>::max();
    for (const auto& b : buckets_) {
      const auto drift = static_cast<int64_t>(std::ceil(slope_ * static_cast<double>(b.sensor_ns - reference_ns_)));
      intercept = std::min(intercept, b.min_offset_ns - drift);
    }
    intercept_ns_ = intercept;
    valid_ = true;
  }

  ClockMapperConfig config_;
  std::deque<Bucket> buckets_;
  bool valid_ = false;
  double slope_ = 0.;
  int64_t intercept_ns_ = 0;
  int64_t reference_ns_ = 0;
  int64_t latest_sensor_ns_ = std::numeric_limits<int64_t>::min();
  uint64_t resets_ = 0;
  uint64_t observations_ = 0;
  int64_t last_residual_ns_ = 0;
  int high_streak_ = 0;
};

}  // namespace track_fly_drivers
