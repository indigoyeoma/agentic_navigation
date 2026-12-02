#pragma once
// Header-only pairing primitive for read-only ROG inputs. Caller validates
// frames, payload contents and serializes the resulting map transaction.
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

namespace track_fly_rog {
enum class SyncStatus { queued, paired, duplicate, expired, stale, future,
                        out_of_order, invalid_clock, clock_fault };

template<class Cloud, class Odom> class ExactSync {
 public:
  struct Pair {
    int64_t stamp_ns;
    int64_t cloud_received_ns;
    int64_t odom_received_ns;
    Cloud cloud;
    Odom odom;
  };
  struct Result { SyncStatus status; std::optional<Pair> pair{}; };

  explicit ExactSync(std::size_t max_odom = 8, int64_t max_age_ns = 250000000,
                     int64_t max_future_ns = 100000000)
      : max_odom_(max_odom), max_age_(max_age_ns), max_future_(max_future_ns) {
    if (max_odom == 0 || max_odom > 64 || max_age_ns <= 0 ||
        max_age_ns > 1000000000 || max_future_ns < 0 || max_future_ns > 100000000)
      throw std::invalid_argument("invalid exact synchronization bounds");
  }

  Result pushCloud(int64_t stamp, int64_t now, int64_t steady, Cloud cloud) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (auto error = checkClock(now, steady)) return {*error};
    expire(now, steady);
    if (auto error = checkStamp(stamp, now)) return {*error};
    if (stamp == last_cloud_) return {SyncStatus::duplicate};
    if (stamp < last_cloud_ || stamp <= last_paired_) return {SyncStatus::out_of_order};
    last_cloud_ = stamp;
    pending_ = TimedCloud{stamp, steady, std::move(cloud)};
    return pairIfReady(now);
  }

  Result pushOdom(int64_t stamp, int64_t now, int64_t steady, Odom odom) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (auto error = checkClock(now, steady)) return {*error};
    expire(now, steady);
    if (auto error = checkStamp(stamp, now)) return {*error};
    if (stamp <= last_paired_) return {SyncStatus::out_of_order};
    if (odoms_.count(stamp)) return {SyncStatus::duplicate};
    odoms_.emplace(stamp, TimedOdom{steady, std::move(odom)});
    while (odoms_.size() > max_odom_) odoms_.erase(odoms_.begin());
    return pairIfReady(now);
  }

  Result advance(int64_t now, int64_t steady) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (auto error = checkClock(now, steady)) return {*error};
    const bool expired = expire(now, steady);
    auto result = pairIfReady(now);
    if (result.status == SyncStatus::queued && expired) result.status = SyncStatus::expired;
    return result;
  }

 private:
  struct TimedOdom { int64_t received; Odom value; };
  struct TimedCloud { int64_t stamp; int64_t received; Cloud value; };

  std::optional<SyncStatus> checkClock(int64_t now, int64_t steady) {
    if (clock_fault_) return SyncStatus::clock_fault;
    if (now <= 0 || steady < 0) {
      if (!last_now_ && !have_steady_) return SyncStatus::invalid_clock;
      clock_fault_ = true; pending_.reset(); odoms_.clear();
      return SyncStatus::clock_fault;
    }
    if ((last_now_ && now < last_now_) || (have_steady_ && steady < last_steady_)) {
      clock_fault_ = true; pending_.reset(); odoms_.clear();
      return SyncStatus::clock_fault;
    }
    last_now_ = now; last_steady_ = steady; have_steady_ = true;
    return {};
  }
  std::optional<SyncStatus> checkStamp(int64_t stamp, int64_t now) const {
    if (stamp <= 0) return SyncStatus::stale;
    // Subtraction is performed only in the nonnegative direction.
    if (stamp > now && stamp-now > max_future_) return SyncStatus::future;
    if (stamp <= now && now-stamp > max_age_) return SyncStatus::stale;
    return {};
  }
  bool expire(int64_t now, int64_t steady) {
    auto old = [&](int64_t stamp, int64_t received) {
      return (stamp <= now && now-stamp > max_age_) || steady-received > max_age_;
    };
    bool cloud_expired = pending_ && old(pending_->stamp, pending_->received);
    if (cloud_expired) pending_.reset();
    for (auto it = odoms_.begin(); it != odoms_.end();) {
      if (old(it->first, it->second.received)) it = odoms_.erase(it); else ++it;
    }
    return cloud_expired;
  }
  Result pairIfReady(int64_t now) {
    if (!pending_ || pending_->stamp > now) return {SyncStatus::queued};
    auto odom = odoms_.find(pending_->stamp);
    if (odom == odoms_.end()) return {SyncStatus::queued};
    Pair pair{pending_->stamp, pending_->received, odom->second.received,
              std::move(pending_->value), std::move(odom->second.value)};
    pending_.reset(); last_paired_ = pair.stamp_ns;
    // A map update can never be followed by an older pairing.
    odoms_.erase(odoms_.begin(), odoms_.upper_bound(last_paired_));
    return {SyncStatus::paired, std::move(pair)};
  }
  const std::size_t max_odom_;
  const int64_t max_age_, max_future_;
  std::mutex mutex_;
  std::map<int64_t, TimedOdom> odoms_;
  std::optional<TimedCloud> pending_;
  int64_t last_cloud_{0}, last_paired_{0}, last_now_{0}, last_steady_{0};
  bool have_steady_{false}, clock_fault_{false};
};
}  // namespace track_fly_rog
