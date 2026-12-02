// The Livox adapter's arithmetic in C++ (no ROS): a line-for-line port of track_fly/livox_cloud.py and
// track_fly/ground_estimate.py, used by livox_adapter_native (src/livox_adapter.cpp) with either the CPU
// backend below or the CUDA backend (lidar_adapter_cuda.hpp).
//
//   sensor-frame PointCloud2 (livox_ros_driver2 layout)
//     -> keep_mask: finite, not a no-return shot (0,0,0), range limits, outside the airframe box, tag level
//     -> per-point time offsets (point_offsets_ns) -> 5 ms segments (deskew_transform)
//     -> each point moved with the vehicle pose at its segment's middle and the LiDAR mount
//     -> world-frame float32 xyz; ground height from the scan (estimate_ground / GroundTracker)
//
// Every rule (validation, which clock, segment edges, histogram bins) follows the Python so the two give the
// same cloud: test_native_adapter.py compares them on the recorded MID-360 scan.
#pragma once

#include <algorithm>
#include <chrono>
#include <memory>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__CUDACC__)
#define TF_HD __host__ __device__
#else
#define TF_HD
#endif

namespace track_fly_drivers::lidar {

inline constexpr uint8_t kFloat32 = 7, kUint8 = 2, kFloat64 = 8;   // sensor_msgs/PointField datatypes

// ValueError in the Python: the cloud is rejected with this message.
struct InvalidInput : std::runtime_error {
  using std::runtime_error::runtime_error;
};
// LookupError: the pose for that time has not arrived yet (the caller may wait for it).
struct PoseNotYet : std::runtime_error {
  using std::runtime_error::runtime_error;
};
// ValueError from the pose buffer: too old, or a gap in the history.
struct PoseUnavailable : std::runtime_error {
  using std::runtime_error::runtime_error;
};

inline bool valid_ns(int64_t v) { return v > 0; }

// ---- rigid transforms (destination <- source; quaternion x, y, z, w) ---------------------------------
struct Transform {
  double t[3] = {0., 0., 0.};
  double q[4] = {0., 0., 0., 1.};
};

inline bool valid_transform(const Transform& tr) {
  double n = 0.;
  for (double v : tr.t)
    if (!std::isfinite(v)) return false;
  for (double v : tr.q) {
    if (!std::isfinite(v)) return false;
    n += v * v;
  }
  return std::abs(n - 1.) <= 1e-6;     // types.RigidTransform
}

// transform_points for one point, same operation order as the numpy version.
TF_HD inline void apply(const Transform& tr, const double p[3], double out[3]) {
  const double qx = tr.q[0], qy = tr.q[1], qz = tr.q[2], w = tr.q[3];
  const double c0 = 2. * (qy * p[2] - qz * p[1]);
  const double c1 = 2. * (qz * p[0] - qx * p[2]);
  const double c2 = 2. * (qx * p[1] - qy * p[0]);
  const double d0 = qy * c2 - qz * c1, d1 = qz * c0 - qx * c2, d2 = qx * c1 - qy * c0;
  out[0] = p[0] + w * c0 + d0 + tr.t[0];
  out[1] = p[1] + w * c1 + d1 + tr.t[1];
  out[2] = p[2] + w * c2 + d2 + tr.t[2];
}

// a then b as one transform (result(p) = a(b(p))).
inline Transform compose(const Transform& a, const Transform& b) {
  const double ax = a.q[0], ay = a.q[1], az = a.q[2], aw = a.q[3];
  const double bx = b.q[0], by = b.q[1], bz = b.q[2], bw = b.q[3];
  double r[4] = {aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                 aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz};
  const double n = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]);
  Transform out;
  apply(a, b.t, out.t);
  for (int i = 0; i < 4; ++i) out.q[i] = r[i] / n;
  return out;
}

// ---- pose history (livox_cloud.PoseBuffer) ---------------------------------------------------------
class PoseBuffer {
 public:
  explicit PoseBuffer(std::size_t capacity = 200, int64_t max_gap_ns = 300'000'000)
      : capacity_(capacity), max_gap_ns_(max_gap_ns) {}
  std::size_t size() const { return stamps_.size(); }
  void clear() { stamps_.clear(); poses_.clear(); }
  void add(int64_t stamp_ns, const Transform& pose) {
    if (!valid_ns(stamp_ns) || !valid_transform(pose)) throw InvalidInput("invalid pose sample");
    if (!stamps_.empty() && stamp_ns <= stamps_.back()) throw InvalidInput("pose stamp did not advance");
    stamps_.push_back(stamp_ns);
    poses_.push_back(pose);
    if (stamps_.size() > capacity_) {
      stamps_.pop_front();
      poses_.pop_front();
    }
  }
  Transform at(int64_t stamp_ns) const {
    if (stamps_.empty()) throw PoseNotYet("no pose received yet");
    if (stamp_ns > stamps_.back()) throw PoseNotYet("pose for this time has not arrived yet");
    if (stamp_ns < stamps_.front()) throw PoseUnavailable("time is older than the pose history");
    const std::size_t i = std::size_t(std::lower_bound(stamps_.begin(), stamps_.end(), stamp_ns) - stamps_.begin());
    if (stamps_[i] == stamp_ns) return poses_[i];
    const int64_t t0 = stamps_[i - 1], t1 = stamps_[i];
    if (t1 - t0 > max_gap_ns_) throw PoseUnavailable("pose history has a gap at this time");
    const double w = double(stamp_ns - t0) / double(t1 - t0);
    const Transform& a = poses_[i - 1];
    const Transform& b = poses_[i];
    Transform out;
    for (int k = 0; k < 3; ++k) out.t[k] = a.t[k] + w * (b.t[k] - a.t[k]);
    double qb[4] = {b.q[0], b.q[1], b.q[2], b.q[3]};
    if (a.q[0] * qb[0] + a.q[1] * qb[1] + a.q[2] * qb[2] + a.q[3] * qb[3] < 0.)
      for (double& v : qb) v = -v;                          // shortest arc
    double m[4], n = 0.;
    for (int k = 0; k < 4; ++k) {
      m[k] = a.q[k] + w * (qb[k] - a.q[k]);                // nlerp: samples are milliseconds apart
      n += m[k] * m[k];
    }
    n = std::sqrt(n);
    for (int k = 0; k < 4; ++k) out.q[k] = m[k] / n;
    return out;
  }

 private:
  std::size_t capacity_;
  int64_t max_gap_ns_;
  std::deque<int64_t> stamps_;
  std::deque<Transform> poses_;
};

// ---- cloud layout ----------------------------------------------------------------------------------
struct Field {
  std::string name;
  uint32_t offset = 0;
  uint8_t datatype = 0;
  uint32_t count = 1;
};

struct Layout {
  int64_t width = 0, height = 0;
  int64_t point_step = 0, row_step = 0;
  bool is_bigendian = false;
  std::vector<Field> fields;
};

// Where each value sits in the buffer (parse_points / parse_point_times validation).
struct Accessors {
  int64_t width = 0, height = 0, step = 0, row = 0;
  uint32_t x = 0, y = 0, z = 0;
  int tag = -1;       // byte offset or -1
  int time = -1;      // byte offset of the float64 timestamp or -1
  bool big_endian = false;
  int64_t count() const { return width * height; }
  std::size_t offset_of(int64_t i) const {
    return std::size_t((i / width) * row + (i % width) * step);
  }
};

inline Accessors resolve_layout(const Layout& l, std::size_t data_size, int64_t max_points = 200'000) {
  const int64_t w = l.width, h = l.height, step = l.point_step, row = l.row_step;
  if (w < 0 || h < 0 || w * h > max_points || step < 12 || step > 256 || row < w * step ||
      int64_t(data_size) != row * h)
    throw InvalidInput("invalid or oversized point cloud layout");
  Accessors a;
  a.width = w; a.height = h; a.step = step; a.row = row; a.big_endian = l.is_bigendian;
  int64_t xyz[3] = {-1, -1, -1};
  for (const Field& f : l.fields) {
    const int k = f.name == "x" ? 0 : f.name == "y" ? 1 : f.name == "z" ? 2 : -1;
    if (k >= 0) {
      if (xyz[k] >= 0 || f.datatype != kFloat32 || f.count != 1 || int64_t(f.offset) > step - 4)
        throw InvalidInput("expected unique float32 x, y, z fields");
      xyz[k] = f.offset;
    } else if (f.name == "tag" && f.datatype == kUint8 && f.count == 1 && int64_t(f.offset) < step) {
      a.tag = int(f.offset);
    }
  }
  if (xyz[0] < 0 || xyz[1] < 0 || xyz[2] < 0) throw InvalidInput("point cloud has no x, y, z fields");
  for (int i = 0; i < 3; ++i)
    for (int j = i + 1; j < 3; ++j)
      if (std::llabs(xyz[i] - xyz[j]) < 4) throw InvalidInput("overlapping x, y, z fields");
  a.x = uint32_t(xyz[0]); a.y = uint32_t(xyz[1]); a.z = uint32_t(xyz[2]);
  for (const Field& f : l.fields)
    if (f.name == "timestamp" && f.datatype == kFloat64 && f.count == 1 && int64_t(f.offset) <= step - 8)
      a.time = int(f.offset);
  return a;
}

inline float load_f32(const uint8_t* p, bool big) {
  uint32_t u;
  std::memcpy(&u, p, 4);
  if (big) u = __builtin_bswap32(u);
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline double load_f64(const uint8_t* p, bool big) {
  uint64_t u;
  std::memcpy(&u, p, 8);
  if (big) u = __builtin_bswap64(u);
  double d;
  std::memcpy(&d, &u, 8);
  return d;
}

// ---- filtering (keep_mask) -------------------------------------------------------------------------
struct Filter {
  double min_range = .3, max_range = 40.;
  bool use_box = true;
  float box[6] = {-.75f, .75f, -.75f, .75f, -.6f, .35f};
  int max_tag_level = -1;        // -1 keeps every return
  // Ignore boxes in the BODY frame (base_link: x forward, y left, z up), e.g. the landing legs: x_min, x_max, y_min,
  // y_max, z_min, z_max each. A point is tested after body_R * p + body_t (base_from_lidar, set by the Pipeline).
  static constexpr int kMaxBodyBoxes = 4;
  int n_body_boxes = 0;
  float body_boxes[kMaxBodyBoxes][6] = {};
  float body_R[9] = {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, body_t[3] = {0.f, 0.f, 0.f};
  // numpy compares the float32 cloud with the float64 squares cast to float32.
  float min_sq() const { return float(min_range * min_range); }
  float max_sq() const { return float(max_range * max_range); }

  void validate(bool has_tag_field = true) const {
    if (!std::isfinite(min_range) || !std::isfinite(max_range) || !(0. <= min_range && min_range < max_range))
      throw InvalidInput("range limits must satisfy 0 <= min < max");
    if (use_box) {
      for (float v : box)
        if (!std::isfinite(v)) throw InvalidInput("self box must be (x_min, x_max, y_min, y_max, z_min, z_max)");
      if (!(box[0] < box[1] && box[2] < box[3] && box[4] < box[5]))
        throw InvalidInput("self box must be (x_min, x_max, y_min, y_max, z_min, z_max)");
    }
    if (n_body_boxes < 0 || n_body_boxes > kMaxBodyBoxes) throw InvalidInput("at most 4 body ignore boxes");
    for (int b = 0; b < n_body_boxes; ++b) {
      for (float v : body_boxes[b])
        if (!std::isfinite(v)) throw InvalidInput("ignore box must be (x_min, x_max, y_min, y_max, z_min, z_max)");
      if (!(body_boxes[b][0] < body_boxes[b][1] && body_boxes[b][2] < body_boxes[b][3] &&
            body_boxes[b][4] < body_boxes[b][5]))
        throw InvalidInput("ignore box must be (x_min, x_max, y_min, y_max, z_min, z_max)");
    }
    if (max_tag_level >= 0 && (!has_tag_field || max_tag_level > 2))
      throw InvalidInput("tag filtering needs a tag field and a level of 0, 1 or 2");
  }
};

TF_HD inline bool finite3(float x, float y, float z) {
#if defined(__CUDA_ARCH__)
  return isfinite(x) && isfinite(y) && isfinite(z);
#else
  return std::isfinite(x) && std::isfinite(y) && std::isfinite(z);
#endif
}

// True when the LiDAR point (x, y, z), moved into the body frame by R, t, is inside one of the n boxes.
TF_HD inline bool in_body_boxes(float x, float y, float z, int n, const float (*boxes)[6], const float* R,
                                const float* t) {
  if (n <= 0) return false;
  const float bx = R[0] * x + R[1] * y + R[2] * z + t[0];
  const float by = R[3] * x + R[4] * y + R[5] * z + t[1];
  const float bz = R[6] * x + R[7] * y + R[8] * z + t[2];
  for (int b = 0; b < n; ++b) {
    const float* q = boxes[b];
    if (bx >= q[0] && bx <= q[1] && by >= q[2] && by <= q[3] && bz >= q[4] && bz <= q[5]) return true;
  }
  return false;
}

// The keep rule for one point (float32 arithmetic, as numpy does on the float32 cloud).
TF_HD inline bool keep_point(float x, float y, float z, int tag, float min_sq, float max_sq, bool use_box,
                       const float* box, int max_tag_level) {
  if (!finite3(x, y, z)) return false;
  const float sq = x * x + y * y + z * z;
  if (!(sq > 0.f) || sq < min_sq || sq > max_sq) return false;
  if (use_box && x >= box[0] && x <= box[1] && y >= box[2] && y <= box[3] && z >= box[4] && z <= box[5])
    return false;
  if (max_tag_level >= 0) {
    const int a = tag & 3, b = (tag >> 2) & 3, c = (tag >> 4) & 3;
    const int worst = a > b ? (a > c ? a : c) : (b > c ? b : c);
    if (worst > max_tag_level) return false;
  }
  return true;
}

// ---- stamps ----------------------------------------------------------------------------------------
struct Stamp {
  int64_t start_ns;
  const char* source;   // "sensor" | "arrival"
};

inline Stamp resolve_stamp(int64_t header_ns, int64_t arrival_ns, const std::string& policy,
                           int64_t max_offset_ns = 500'000'000, int64_t frame_period_ns = 100'000'000) {
  if (!valid_ns(arrival_ns) || (policy != "auto" && policy != "sensor" && policy != "arrival"))
    throw InvalidInput("invalid arrival time or stamp policy");
  const bool plausible = valid_ns(header_ns) && arrival_ns - header_ns >= -20'000'000 &&
                         arrival_ns - header_ns <= max_offset_ns;
  if (policy == "sensor") {
    if (!plausible) throw InvalidInput("LiDAR stamp is not in the host clock (is PTP time sync running?)");
    return {header_ns, "sensor"};
  }
  if (policy == "auto" && plausible) return {std::min(header_ns, arrival_ns), "sensor"};
  return {arrival_ns - frame_period_ns, "arrival"};
}

inline int64_t scan_midpoint_ns(int64_t start_ns, int64_t arrival_ns, int64_t frame_period_ns = 100'000'000) {
  return std::min(start_ns + frame_period_ns / 2, arrival_ns);
}

// point_offsets_ns from the extremes of the kept points' times: the base to subtract (the header, or 0 when
// the times are already relative), or nullopt when they make no sense. Subtracting a constant keeps the
// order of doubles, so min(t - base) == min(t) - base exactly.
struct TimeExtremes {
  int64_t count = 0;
  bool all_finite = true;
  double min = 0., max = 0.;
};

inline std::optional<double> offsets_base(const TimeExtremes& t, int64_t header_ns,
                                          double max_span_ns = 150'000'000., double tolerance_ns = 5'000'000.) {
  if (t.count == 0 || !t.all_finite || !valid_ns(header_ns)) return std::nullopt;
  for (double base : {double(header_ns), 0.}) {
    if (t.min - base >= -tolerance_ns && t.max - base <= max_span_ns + tolerance_ns) return base;
  }
  return std::nullopt;
}

// ---- deskew segments (deskew_transform) ------------------------------------------------------------
inline constexpr int kMaxSegments = 64;

struct Plan {
  int count = 1;                      // segments; 1 and use_times=false: one transform for every point
  bool use_times = false;
  double base = 0.;                   // offset = time - base
  double edges[kMaxSegments + 1] = {};
  Transform world_from_sensor[kMaxSegments];
};

TF_HD inline int segment_of(const Plan& plan, double offset) {
  // np.clip(np.searchsorted(edges, offset, side='right') - 1, 0, count - 1)
  int lo = 0, hi = plan.count + 1;            // first edge > offset in [lo, hi)
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (plan.edges[mid] <= offset) lo = mid + 1; else hi = mid;
  }
  int k = lo - 1;
  return k < 0 ? 0 : (k > plan.count - 1 ? plan.count - 1 : k);
}

// np.linspace(lo, hi, count + 1)
inline void linspace(double lo, double hi, int count, double* out) {
  const double delta = hi - lo;
  const double step = delta / count;
  for (int k = 0; k <= count; ++k) out[k] = step == 0. ? (double(k) / count) * delta + lo : double(k) * step + lo;
  out[count] = hi;
}

// Segments and their poses. pose_at(stamp_ns) -> world <- body, throws PoseNotYet / PoseUnavailable.
template <class PoseAt>
Plan deskew_plan(double lo, double hi, double base, int64_t scan_start_ns, PoseAt&& pose_at,
                 const Transform& base_from_sensor, int64_t segment_ns = 5'000'000) {
  if (!valid_ns(scan_start_ns)) throw InvalidInput("points (N, 3) and one time offset per point are required");
  Plan plan;
  plan.use_times = true;
  plan.base = base;
  const int count = std::max(1, int(std::ceil((hi - lo) / double(segment_ns))));
  if (count > kMaxSegments) throw InvalidInput("scan spans too many deskew segments");
  plan.count = count;
  linspace(lo, hi, count, plan.edges);
  Transform poses[kMaxSegments];
  for (int k = count - 1; k >= 0; --k) {          // newest first: the one most likely not to be there yet
    const double middle = std::nearbyint((plan.edges[k] + plan.edges[k + 1]) / 2.);   // round half to even
    poses[k] = pose_at(scan_start_ns + int64_t(middle));
  }
  for (int k = 0; k < count; ++k) plan.world_from_sensor[k] = compose(poses[k], base_from_sensor);
  return plan;
}

inline Plan single_plan(const Transform& world_from_sensor) {
  Plan plan;
  plan.count = 1;
  plan.use_times = false;
  plan.world_from_sensor[0] = world_from_sensor;
  return plan;
}

// ---- the CPU backend -------------------------------------------------------------------------------
struct Prepared {
  int64_t points_in = 0;     // w * h
  int64_t returns = 0;       // points with any non-zero coordinate
  int64_t kept = 0;
  bool has_times = false;    // the layout has a float64 timestamp
  TimeExtremes times;        // of the kept points
};

class Backend {
 public:
  virtual ~Backend() = default;
  virtual const char* name() const = 0;
  // Parse and filter one cloud; the kept points stay inside the backend until the next prepare().
  virtual Prepared prepare(const uint8_t* data, std::size_t size, const Accessors& acc, const Filter& f,
                           bool want_times) = 0;
  // World-frame float32 xyz of the kept points (out is resized to 3 * kept).
  virtual void transform(const Plan& plan, std::vector<float>& out) = 0;
};

class CpuBackend : public Backend {
 public:
  const char* name() const override { return "cpu"; }

  Prepared prepare(const uint8_t* data, std::size_t, const Accessors& a, const Filter& f,
                   bool want_times) override {
    Prepared r;
    const int64_t n = a.count();
    r.points_in = n;
    r.has_times = a.time >= 0;
    const bool times = want_times && r.has_times;
    xyz_.clear();
    t_.clear();
    xyz_.reserve(std::size_t(3 * n));
    if (times) t_.reserve(std::size_t(n));
    const float min_sq = f.min_sq(), max_sq = f.max_sq();
    double tmin = std::numeric_limits<double>::infinity(), tmax = -tmin;
    bool finite = true;
    for (int64_t i = 0, row = 0, col = 0; i < n; ++i) {
      const uint8_t* p = data + std::size_t(row * a.row + col * a.step);
      if (++col == a.width) { col = 0; ++row; }
      const float x = load_f32(p + a.x, a.big_endian), y = load_f32(p + a.y, a.big_endian),
                  z = load_f32(p + a.z, a.big_endian);
      r.returns += (x != 0.f || y != 0.f || z != 0.f);
      const int tag = a.tag >= 0 ? p[a.tag] : 0;
      if (!keep_point(x, y, z, tag, min_sq, max_sq, f.use_box, f.box, f.max_tag_level)) continue;
      if (in_body_boxes(x, y, z, f.n_body_boxes, f.body_boxes, f.body_R, f.body_t)) continue;
      xyz_.push_back(x);
      xyz_.push_back(y);
      xyz_.push_back(z);
      if (times) {
        const double t = load_f64(p + a.time, a.big_endian);
        t_.push_back(t);
        if (!std::isfinite(t)) finite = false;
        else {
          tmin = std::min(tmin, t);
          tmax = std::max(tmax, t);
        }
      }
    }
    r.kept = int64_t(xyz_.size() / 3);
    if (times) {
      r.times.count = r.kept;
      r.times.all_finite = finite;
      if (tmin <= tmax) {                      // at least one finite time (else 0, 0 as the CUDA backend)
        r.times.min = tmin;
        r.times.max = tmax;
      }
    }
    return r;
  }

  void transform(const Plan& plan, std::vector<float>& out) override {
    const std::size_t n = xyz_.size() / 3;
    out.resize(3 * n);
    for (std::size_t i = 0; i < n; ++i) {
      const int k = plan.use_times ? segment_of(plan, t_[i] - plan.base) : 0;
      const double p[3] = {xyz_[3 * i], xyz_[3 * i + 1], xyz_[3 * i + 2]};
      double w[3];
      apply(plan.world_from_sensor[k], p, w);
      out[3 * i] = float(w[0]);
      out[3 * i + 1] = float(w[1]);
      out[3 * i + 2] = float(w[2]);
    }
  }

 private:
  std::vector<float> xyz_;
  std::vector<double> t_;
};

// ---- auto: the faster of CPU and CUDA, measured while running -----------------------------------------
// Measured on the Orin (docs/native-drivers.md): with the GPU idle CUDA takes ~60 % of the CPU's time per
// scan, but while another process keeps the GPU busy (the VLM servers share it) each CUDA scan waits for a
// time slice, ~5 ms, and the CPU is several times faster. So every scan goes to the backend with the lower
// recent cost (exponential average of prepare + transform), and every probe_every-th scan to the other one,
// whose time then replaces that one's estimate (with probe_every 20 at 10 Hz: a change is noticed in ~2 s). A CUDA failure retires CUDA for the rest of the run.
class AutoBackend : public Backend {
 public:
  // always_cuda: CUDA for every scan while it works (backend:=cuda); the CPU only after a CUDA failure.
  AutoBackend(std::unique_ptr<Backend> cpu, std::unique_ptr<Backend> cuda, int probe_every = 20,
              bool always_cuda = false)
      : b_{std::move(cpu), std::move(cuda)}, probe_every_(always_cuda ? 0 : probe_every), always_cuda_(always_cuda) {}
  const char* name() const override { return b_[active_]->name(); }
  bool cuda_retired() const { return !b_[1]; }
  std::optional<double> cost_ms(int which) const { return ema_[which]; }
  int64_t switches() const { return switches_; }

  Prepared prepare(const uint8_t* data, std::size_t size, const Accessors& a, const Filter& f,
                   bool want_times) override {
    ++scans_;
    int pick = 0;
    if (b_[1] && always_cuda_) {
      pick = 1;
    } else if (b_[1]) {
      if (!ema_[1]) pick = 1;                                   // try each once
      else if (!ema_[0]) pick = 0;
      else pick = *ema_[1] < *ema_[0] ? 1 : 0;
      probing_ = probe_every_ > 0 && scans_ % probe_every_ == 0;
      if (probing_) pick = 1 - pick;
    }
    if (pick != active_ && scans_ > 2) ++switches_;
    active_ = pick;
    const auto t0 = std::chrono::steady_clock::now();
    try {
      Prepared r = b_[active_]->prepare(data, size, a, f, want_times);
      spent_ms_ = ms_since(t0);
      return r;
    } catch (const std::runtime_error&) {
      if (active_ == 0) throw;
      retire_cuda();
      const auto t1 = std::chrono::steady_clock::now();
      Prepared r = b_[0]->prepare(data, size, a, f, want_times);
      spent_ms_ = ms_since(t1);
      return r;
    }
  }

  void transform(const Plan& plan, std::vector<float>& out) override {
    const auto t0 = std::chrono::steady_clock::now();
    try {
      b_[active_]->transform(plan, out);
    } catch (const std::runtime_error&) {
      if (active_ == 1) retire_cuda();
      throw;
    }
    const double ms = spent_ms_ + ms_since(t0);
    // A probe is the only recent sample of the backend not in use: it replaces the stale average.
    ema_[active_] = ema_[active_] && !probing_ ? .8 * *ema_[active_] + .2 * ms : ms;
  }

 private:
  static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
  }
  void retire_cuda() {
    b_[1].reset();
    ema_[1].reset();
    active_ = 0;
  }
  std::unique_ptr<Backend> b_[2];
  int probe_every_;
  bool always_cuda_;
  int active_ = 0;
  int64_t scans_ = 0, switches_ = 0;
  bool probing_ = false;
  double spent_ms_ = 0.;
  std::optional<double> ema_[2];
};

// ---- voxel cloud: one point per occupied cube --------------------------------------------------------
// The world cloud as one point per occupied voxel_m cube of a grid fixed in the world (so a wall lands in the same
// cubes scan after scan): the mean of that cube's points. A scan's points lie within max_range_m of the sensor
// already (keep_mask), so this is a sphere of cubes around it. 2,000-20,000 points become a few hundred to a few
// thousand, which is what the maps downstream (0.1-0.2 m cells) can use anyway. Points come out in cube order
// (sorted by cube index): deterministic for a given scan.
inline std::size_t voxel_downsample(const std::vector<float>& xyz, double voxel_m, std::vector<float>& out) {
  const std::size_t n = xyz.size() / 3;
  out.clear();
  if (!(voxel_m > 0.) || n == 0) {
    out = xyz;
    return n;
  }
  const double inv = 1. / voxel_m;
  // 21 bits per axis (+-1M cubes: +-209 km at 0.2 m), packed into one key.
  std::vector<std::pair<uint64_t, uint32_t>> keys;
  keys.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double x = xyz[3 * i], y = xyz[3 * i + 1], z = xyz[3 * i + 2];
    if (!(std::isfinite(x) && std::isfinite(y) && std::isfinite(z))) continue;
    const int64_t cx = int64_t(std::floor(x * inv)) + (1 << 20), cy = int64_t(std::floor(y * inv)) + (1 << 20),
                  cz = int64_t(std::floor(z * inv)) + (1 << 20);
    if (cx < 0 || cy < 0 || cz < 0 || cx >= (1 << 21) || cy >= (1 << 21) || cz >= (1 << 21)) continue;
    keys.emplace_back((uint64_t(cx) << 42) | (uint64_t(cy) << 21) | uint64_t(cz), uint32_t(i));
  }
  std::sort(keys.begin(), keys.end());
  out.reserve(keys.size());
  for (std::size_t a = 0; a < keys.size();) {
    std::size_t b = a;
    double sx = 0., sy = 0., sz = 0.;
    for (; b < keys.size() && keys[b].first == keys[a].first; ++b) {
      const std::size_t i = keys[b].second;
      sx += xyz[3 * i]; sy += xyz[3 * i + 1]; sz += xyz[3 * i + 2];
    }
    const double c = double(b - a);
    out.push_back(float(sx / c));
    out.push_back(float(sy / c));
    out.push_back(float(sz / c));
    a = b;
  }
  return out.size() / 3;
}

// ---- voxel world: the cubes of the last seconds (or of the latest scan only: ttl 0), around the sensor -----
// Each scan's points land in voxel_m cubes of the same world-fixed grid; a cube is kept while it was seen within
// ttl_ns and lies within radius_m of the sensor, and shown once it was seen in min_hits scans (one stray return is
// not a cube). Cubes are only forgotten by age and distance: space a ray passes through is not cleared, so this is
// a picture of what is around the vehicle, not an obstacle map.
class VoxelWorld {
 public:
  VoxelWorld(double voxel_m = 0.2, double radius_m = 20., int64_t ttl_ns = 10'000'000'000, int min_hits = 2)
      : voxel_m_(voxel_m), radius_m_(radius_m), ttl_ns_(ttl_ns), min_hits_(min_hits) {}
  bool enabled() const { return voxel_m_ > 0. && radius_m_ > 0.; }
  std::size_t size() const { return cells_.size(); }
  void clear() { cells_.clear(); }

  // Add one scan (world-frame xyz) seen at stamp_ns from a sensor at `origin`; then forget what is too old or far.
  void add(const std::vector<float>& xyz, int64_t stamp_ns, const double origin[3]) {
    if (!enabled()) return;
    if (ttl_ns_ <= 0) cells_.clear();                       // ttl 0: the latest scan only, nothing carried over
    const double inv = 1. / voxel_m_;
    const double r2 = radius_m_ * radius_m_;
    scan_keys_.clear();
    for (std::size_t i = 0; i + 2 < xyz.size(); i += 3) {
      const double x = xyz[i], y = xyz[i + 1], z = xyz[i + 2];
      if (!(std::isfinite(x) && std::isfinite(y) && std::isfinite(z))) continue;
      const double dx = x - origin[0], dy = y - origin[1], dz = z - origin[2];
      if (dx * dx + dy * dy + dz * dz > r2) continue;
      scan_keys_.push_back(key(int64_t(std::floor(x * inv)), int64_t(std::floor(y * inv)), int64_t(std::floor(z * inv))));
    }
    std::sort(scan_keys_.begin(), scan_keys_.end());
    scan_keys_.erase(std::unique(scan_keys_.begin(), scan_keys_.end()), scan_keys_.end());
    for (uint64_t k : scan_keys_) {                         // one hit per cube per scan
      Cell& c = cells_[k];
      c.last_ns = stamp_ns;
      if (c.hits < 65535) ++c.hits;
    }
    for (auto it = cells_.begin(); it != cells_.end();) {
      const double c[3] = {centre(it->first, 42), centre(it->first, 21), centre(it->first, 0)};
      const double dx = c[0] - origin[0], dy = c[1] - origin[1], dz = c[2] - origin[2];
      if (stamp_ns - it->second.last_ns > ttl_ns_ || dx * dx + dy * dy + dz * dz > r2) it = cells_.erase(it);
      else ++it;
    }
  }

  // Centres of the cubes seen in at least min_hits scans, in cube order.
  std::size_t centres(std::vector<float>& out) const {
    std::vector<uint64_t> keys;
    keys.reserve(cells_.size());
    for (const auto& [k, c] : cells_)
      if (c.hits >= min_hits_) keys.push_back(k);
    std::sort(keys.begin(), keys.end());
    out.resize(3 * keys.size());
    for (std::size_t i = 0; i < keys.size(); ++i) {
      out[3 * i] = float(centre(keys[i], 42));
      out[3 * i + 1] = float(centre(keys[i], 21));
      out[3 * i + 2] = float(centre(keys[i], 0));
    }
    return keys.size();
  }

 private:
  struct Cell {
    int64_t last_ns = 0;
    uint32_t hits = 0;
  };
  static constexpr int64_t kOff = int64_t(1) << 20;
  static uint64_t key(int64_t cx, int64_t cy, int64_t cz) {
    auto clamp = [](int64_t v) { return uint64_t(std::min<int64_t>(std::max<int64_t>(v + kOff, 0), (int64_t(1) << 21) - 1)); };
    return (clamp(cx) << 42) | (clamp(cy) << 21) | clamp(cz);
  }
  double centre(uint64_t k, int shift) const {
    return (double(int64_t((k >> shift) & ((uint64_t(1) << 21) - 1)) - kOff) + .5) * voxel_m_;
  }
  double voxel_m_, radius_m_;
  int64_t ttl_ns_;
  uint32_t min_hits_;
  std::unordered_map<uint64_t, Cell> cells_;
  std::vector<uint64_t> scan_keys_;
};

// ---- ground height (ground_estimate.py) ------------------------------------------------------------
struct GroundConfig {
  double min_radius_m = 1., max_radius_m = 15., min_depth_below_sensor_m = .3, bin_m = .05;
  int64_t min_points = 150;
  double peak_fraction = .3, inlier_band_m = .1, min_inlier_fraction = .25, max_spread_m = .12;
};

struct GroundEstimate {
  double z_m, spread_m;
  int64_t points;
  double inlier_fraction;
};

inline double median_of(std::vector<double> v) {
  const std::size_t n = v.size(), h = n / 2;
  std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(h), v.end());
  const double upper = v[h];
  if (n % 2) return upper;
  const double lower = *std::max_element(v.begin(), v.begin() + std::ptrdiff_t(h));
  return (lower + upper) / 2.;            // numpy: mean of the two middle values
}

inline std::optional<GroundEstimate> estimate_ground(const float* xyz, std::size_t n, const double origin[3],
                                                     const GroundConfig& c = GroundConfig()) {
  for (int k = 0; k < 3; ++k)
    if (!std::isfinite(origin[k])) throw InvalidInput("points must be (N, 3) and the sensor origin a finite 3-vector");
  if (n == 0) return std::nullopt;
  std::vector<double> z;
  z.reserve(n / 2);
  const double top = origin[2] - c.min_depth_below_sensor_m;
  // np.hypot(dx, dy) within [min, max]: decided on the squared radius, except within 1e-9 (relative) of a
  // limit, where hypot itself decides, so the result is numpy's at a fraction of the cost.
  const double lo2 = c.min_radius_m * c.min_radius_m, hi2 = c.max_radius_m * c.max_radius_m;
  const double lo_out = lo2 * (1. - 1e-9), lo_in = lo2 * (1. + 1e-9);
  const double hi_in = hi2 * (1. - 1e-9), hi_out = hi2 * (1. + 1e-9);
  for (std::size_t i = 0; i < n; ++i) {
    const double px = xyz[3 * i], py = xyz[3 * i + 1], pz = xyz[3 * i + 2];
    if (!(pz <= top) || !(std::isfinite(px) && std::isfinite(py) && std::isfinite(pz))) continue;
    const double dx = px - origin[0], dy = py - origin[1];
    const double r2 = dx * dx + dy * dy;
    if (r2 < lo_out || r2 > hi_out) continue;
    if (r2 <= lo_in || r2 >= hi_in) {
      const double r = std::hypot(dx, dy);
      if (!(r >= c.min_radius_m && r <= c.max_radius_m)) continue;
    }
    z.push_back(pz);
  }
  if (int64_t(z.size()) < c.min_points) return std::nullopt;
  const auto [mn, mx] = std::minmax_element(z.begin(), z.end());
  const double low = *mn, high = *mx;
  const int bins = std::max(1, int(std::ceil((high - low) / c.bin_m)) + 1);
  // np.histogram(z, bins, range=(low, low + bins * bin_m)): uniform bins with numpy's edge corrections.
  const double first = low, last = low + bins * c.bin_m;
  std::vector<double> edges(std::size_t(bins) + 1);
  linspace(first, last, bins, edges.data());
  std::vector<int64_t> counts(std::size_t(bins), 0);
  const double norm = bins / (last - first);
  for (double v : z) {
    if (v < first || v > last) continue;
    int64_t i = int64_t((v - first) * norm);
    if (i == bins) i -= 1;
    if (v < edges[std::size_t(i)]) i -= 1;
    else if (i != bins - 1 && v >= edges[std::size_t(i) + 1]) i += 1;
    counts[std::size_t(i)] += 1;
  }
  const double threshold = std::max(c.peak_fraction * double(*std::max_element(counts.begin(), counts.end())),
                                    .05 * double(c.min_points));
  int f = 0;
  while (f < bins && double(counts[std::size_t(f)]) < threshold) ++f;
  // The top of that mode (within three bins), so the lower flank of a noisy ground is not taken.
  int best = f;
  for (int k = f; k < std::min(bins, f + 4); ++k)
    if (counts[std::size_t(k)] > counts[std::size_t(best)]) best = k;
  f = best;
  const double centre = .5 * (edges[std::size_t(f)] + edges[std::size_t(f) + 1]);
  std::vector<double> inliers;
  for (double v : z)
    if (std::abs(v - centre) <= c.inlier_band_m) inliers.push_back(v);
  if (double(inliers.size()) < .5 * double(c.min_points)) return std::nullopt;
  const double ground = median_of(inliers);
  std::vector<double> dev(inliers.size());
  for (std::size_t i = 0; i < inliers.size(); ++i) dev[i] = std::abs(inliers[i] - ground);
  const double spread = 1.4826 * median_of(dev);
  const double fraction = double(inliers.size()) / double(z.size());
  if (fraction < c.min_inlier_fraction || spread > c.max_spread_m) return std::nullopt;
  return GroundEstimate{ground, spread, int64_t(inliers.size()), fraction};
}

class GroundTracker {
 public:
  struct Current {
    double z_m, spread_m;
    int64_t scans;
    double age_s;
    int64_t stamp_ns;
  };
  explicit GroundTracker(int64_t window_ns = 1'000'000'000, int64_t max_age_ns = 3'000'000'000,
                         std::size_t max_samples = 30)
      : window_ns_(window_ns), max_age_ns_(max_age_ns), max_samples_(max_samples) {}
  void clear() { samples_.clear(); }
  void add(int64_t stamp_ns, const GroundEstimate& e) {
    if (!valid_ns(stamp_ns)) throw InvalidInput("invalid ground sample");
    if (!samples_.empty() && stamp_ns <= samples_.back().first)
      throw InvalidInput("ground sample stamp did not advance");
    samples_.emplace_back(stamp_ns, e);
    if (samples_.size() > max_samples_) samples_.pop_front();
  }
  std::optional<Current> current(int64_t now_ns) const {
    if (samples_.empty() || !valid_ns(now_ns)) return std::nullopt;
    const int64_t newest = samples_.back().first;
    const double age = double(now_ns - newest) * 1e-9;
    if (!(age >= -.05 && age <= double(max_age_ns_) * 1e-9)) return std::nullopt;
    std::vector<double> heights, spreads;
    for (const auto& [stamp, e] : samples_)
      if (newest - stamp <= window_ns_) {
        heights.push_back(e.z_m);
        spreads.push_back(e.spread_m);
      }
    return Current{median_of(heights), median_of(spreads), int64_t(heights.size()), age, newest};
  }

 private:
  int64_t window_ns_, max_age_ns_;
  std::size_t max_samples_;
  std::deque<std::pair<int64_t, GroundEstimate>> samples_;
};

}  // namespace track_fly_drivers::lidar
