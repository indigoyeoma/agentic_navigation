// Small helpers for the drivers' JSON status messages: rates, latency percentiles, a JSON writer.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace track_fly_drivers {

// Events per second over a sliding window of host time.
class RateMeter {
 public:
  explicit RateMeter(int64_t window_ns = 2'000'000'000) : window_ns_(window_ns) {}
  void tick(int64_t now_ns, uint64_t count = 1) {
    events_.push_back({now_ns, count});
    total_ += count;
    trim(now_ns);
  }
  double rate(int64_t now_ns) {
    trim(now_ns);
    if (events_.size() < 2) return 0.;
    const double span = double(now_ns - events_.front().first) * 1e-9;
    uint64_t count = 0;
    for (std::size_t i = 1; i < events_.size(); ++i) count += events_[i].second;
    return span > 0. ? double(count) / span : 0.;
  }
  uint64_t total() const { return total_; }

 private:
  void trim(int64_t now_ns) {
    while (!events_.empty() && now_ns - events_.front().first > window_ns_) events_.pop_front();
  }
  int64_t window_ns_;
  std::deque<std::pair<int64_t, uint64_t>> events_;
  uint64_t total_ = 0;
};

// Percentiles of the last N samples (milliseconds, typically).
class SampleWindow {
 public:
  explicit SampleWindow(std::size_t capacity = 600) : capacity_(capacity) {}
  void add(double value) {
    if (!std::isfinite(value)) return;
    samples_.push_back(value);
    if (samples_.size() > capacity_) samples_.pop_front();
  }
  std::optional<double> percentile(double p) const {
    if (samples_.empty()) return std::nullopt;
    std::vector<double> sorted(samples_.begin(), samples_.end());
    std::sort(sorted.begin(), sorted.end());
    const double rank = p / 100. * double(sorted.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(rank));
    const std::size_t hi = std::min(sorted.size() - 1, lo + 1);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (rank - double(lo));
  }
  std::size_t size() const { return samples_.size(); }

 private:
  std::size_t capacity_;
  std::deque<double> samples_;
};

// Minimal JSON object writer: enough for flat status messages with nested objects.
class Json {
 public:
  Json() { out_ << '{'; }
  Json& key(const std::string& k) {
    if (!first_) out_ << ',';
    first_ = false;
    string(k);
    out_ << ':';
    return *this;
  }
  Json& add(const std::string& k, const std::string& v) { key(k); string(v); return *this; }
  Json& add(const std::string& k, const char* v) { key(k); string(v ? v : ""); return *this; }
  Json& add(const std::string& k, bool v) { key(k); out_ << (v ? "true" : "false"); return *this; }
  Json& add(const std::string& k, double v) { key(k); number(v); return *this; }
  Json& add(const std::string& k, int64_t v) { key(k); out_ << v; return *this; }
  Json& add(const std::string& k, uint64_t v) { key(k); out_ << v; return *this; }
  Json& add(const std::string& k, int v) { key(k); out_ << v; return *this; }
  Json& add(const std::string& k, unsigned v) { key(k); out_ << v; return *this; }
  Json& add(const std::string& k, const std::optional<double>& v) {
    key(k);
    if (v) number(*v); else out_ << "null";
    return *this;
  }
  Json& null(const std::string& k) { key(k); out_ << "null"; return *this; }
  // Full double precision (heights, times in seconds), null when not finite.
  Json& precise(const std::string& k, double v) {
    key(k);
    if (!std::isfinite(v)) { out_ << "null"; return *this; }
    char buffer[40];
    std::snprintf(buffer, sizeof(buffer), "%.17g", v);
    out_ << buffer;
    return *this;
  }
  Json& raw(const std::string& k, const std::string& json) { key(k); out_ << json; return *this; }
  Json& object(const std::string& k, const Json& inner) { key(k); out_ << inner.str(); return *this; }
  std::string str() const { return out_.str() + '}'; }

 private:
  void number(double v) {
    if (!std::isfinite(v)) { out_ << "null"; return; }
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.6g", v);
    out_ << buffer;
  }
  void string(const std::string& s) {
    out_ << '"';
    for (unsigned char c : s) {
      switch (c) {
        case '"': out_ << "\\\""; break;
        case '\\': out_ << "\\\\"; break;
        case '\n': out_ << "\\n"; break;
        case '\r': out_ << "\\r"; break;
        case '\t': out_ << "\\t"; break;
        default:
          if (c < 0x20) {
            char buffer[8];
            std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
            out_ << buffer;
          } else {
            out_ << c;
          }
      }
    }
    out_ << '"';
  }
  std::ostringstream out_;
  bool first_ = true;
};

// Refuse topics that could reach the autopilot's interface (test_no_actuation checks the sources too).
inline bool topic_is_allowed(const std::string& topic) {
  return topic.find("mavros") == std::string::npos && !topic.empty();
}

}  // namespace track_fly_drivers
