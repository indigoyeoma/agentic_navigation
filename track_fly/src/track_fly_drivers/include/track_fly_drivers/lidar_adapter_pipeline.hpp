// What track_fly/ros_livox.py's LivoxAdapter does with each message, without ROS: the native node
// (src/livox_adapter.cpp) and the replay tool (tools/livox_adapter_replay.cpp) both drive this class, so the
// parity test against the Python exercises the node's own logic.
//
//   on_cloud      frame check, stamp policy, layout, filter (backend), per-point time offsets, then process
//   process       pose at mid-scan (or wait for it, at most max_pose_wait), deskew in 5 ms segments, transform,
//                 publish origin + world cloud, ground height
//   on_odometry   pose history; a cloud waiting for its pose is processed when the pose arrives
//   on_reset      an estimator reset clears the pose history, the ground heights and the waiting cloud
#pragma once

#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "track_fly_drivers/lidar_adapter_core.hpp"
#include "track_fly_drivers/status.hpp"

namespace track_fly_drivers::lidar {

inline constexpr const char* kWorldFrame = "track_fly_world";
inline constexpr const char* kBodyFrame = "base_link";
inline constexpr const char* kGroundSchema = "track_fly.ground.v1";

struct PipelineConfig {
  Filter filter;
  std::string stamp_policy = "auto";      // auto | sensor | arrival
  int64_t max_pose_wait_ns = 300'000'000;
  bool deskew = true;
  bool ground = true;
  double voxel_m = 0.;                    // > 0: publish one point per occupied cube of this size (mean of its points)
  // The voxel world (VoxelWorld): cubes of world_voxel_m seen within world_ttl_s, within world_radius_m of the
  // sensor, shown after world_min_hits scans, published every 1 / world_hz s. world_radius_m 0: off.
  double world_voxel_m = 0.2, world_radius_m = 0., world_ttl_s = 10., world_hz = 2.;
  int world_min_hits = 2;
  Transform base_from_lidar;
  std::string lidar_frame = "livox_frame";
};

struct WorldCloud {
  int64_t stamp_ns;                       // middle of the scan
  double origin[3];                       // LiDAR in the world at stamp_ns
  const std::vector<float>* xyz;          // float32 x y z, track_fly_world
};

class Pipeline {
 public:
  using Clock = std::function<int64_t()>;                  // ROS time now (arrival / pose wait), ns
  using CloudSink = std::function<void(const WorldCloud&)>;
  using GroundSink = std::function<void(const std::string&)>;
  using Log = std::function<void(const std::string&)>;
  using WorldSink = std::function<void(int64_t stamp_ns, const std::vector<float>& centres)>;

  Pipeline(PipelineConfig config, std::unique_ptr<Backend> backend, Clock now)
      : cfg_(std::move(config)), backend_(std::move(backend)), now_(std::move(now)),
        vworld_(cfg_.world_voxel_m, cfg_.world_radius_m, int64_t(cfg_.world_ttl_s * 1e9), cfg_.world_min_hits) {
    if (!valid_transform(cfg_.base_from_lidar)) throw InvalidInput("invalid LiDAR mount");
    {  // the body ignore boxes test points in base_link: R, t of base_from_lidar
      const double qx = cfg_.base_from_lidar.q[0], qy = cfg_.base_from_lidar.q[1], qz = cfg_.base_from_lidar.q[2],
                   qw = cfg_.base_from_lidar.q[3];
      const double R[9] = {1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw),
                           2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw),
                           2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)};
      for (int k = 0; k < 9; ++k) cfg_.filter.body_R[k] = float(R[k]);
      for (int k = 0; k < 3; ++k) cfg_.filter.body_t[k] = float(cfg_.base_from_lidar.t[k]);
    }
    cfg_.filter.validate();
    resolve_stamp(1, 1, cfg_.stamp_policy);               // validates the policy name
  }

  void set_sinks(CloudSink cloud, GroundSink ground, Log warn) {
    cloud_sink_ = std::move(cloud);
    ground_sink_ = std::move(ground);
    warn_ = std::move(warn);
  }
  void set_world_sink(WorldSink sink) { world_sink_ = std::move(sink); }
  // base_link in the world at the latest processed scan (what the voxel world's sink was last called for).
  const double* base_position() const { return base_xyz_; }
  double world_voxel_m() const { return cfg_.world_voxel_m; }
  const Backend& backend() const { return *backend_; }
  std::unique_ptr<Backend> release_backend() { return std::move(backend_); }

  // One sensor-frame PointCloud2 (its bytes stay owned by the caller).
  void on_cloud(const std::string& frame_id, int64_t header_ns, const Layout& layout, const uint8_t* data,
                std::size_t size) {
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t arrival_ns = now_();
    ++clouds_;
    const double wall = seconds_since_start(t0);
    if (last_arrival_s_ && wall > *last_arrival_s_) {
      const double rate = 1. / (wall - *last_arrival_s_);
      rate_hz_ = rate_hz_ ? .8 * *rate_hz_ + .2 * rate : rate;
    }
    last_arrival_s_ = wall;
    if (frame_id != cfg_.lidar_frame)
      return reject("cloud frame '" + frame_id + "' is not '" + cfg_.lidar_frame + "'");
    Stamp stamp{};
    Accessors acc;
    try {
      stamp = resolve_stamp(header_ns, arrival_ns, cfg_.stamp_policy);
      acc = resolve_layout(layout, size);
      if (cfg_.filter.max_tag_level >= 0 && acc.tag < 0)
        throw InvalidInput("tag filtering needs a tag field and a level of 0, 1 or 2");
    } catch (const InvalidInput& e) {
      return reject(e.what());
    }
    const int64_t mid_ns = scan_midpoint_ns(stamp.start_ns, arrival_ns);
    const Prepared p = backend_->prepare(data, size, acc, cfg_.filter, cfg_.deskew);
    std::optional<double> base;
    if (cfg_.deskew) {
      base = p.has_times ? offsets_base(p.times, header_ns) : std::nullopt;
      if (base && p.times.count) scan_span_ms_ = (p.times.max - p.times.min) * 1e-6;
      deskew_state_ = !p.has_times ? "no per-point times" : !base ? "per-point times implausible" : "on";
    }
    points_in_ = p.points_in;
    returns_ = p.returns;
    stamp_source_ = stamp.source;
    stamp_offset_s_ = double(arrival_ns - header_ns) * 1e-9;
    if (pending_) ++dropped_no_pose_;                      // a newer cloud replaces the waiting one
    pending_.reset();
    Waiting w{mid_ns, arrival_ns, stamp.start_ns, base.has_value(), base.value_or(0.),
              base ? p.times.min - *base : 0., base ? p.times.max - *base : 0., t0};
    process(w);
  }

  // world <- base_link odometry.
  void on_odometry(const std::string& frame_id, const std::string& child_frame_id, int64_t stamp_ns,
                   const Transform& pose) {
    if (frame_id != kWorldFrame || child_frame_id != kBodyFrame)
      return reject("odometry is not track_fly_world -> base_link");
    if (!valid_transform(pose)) return reject("odometry: invalid calibrated rigid transform");
    try {
      poses_.add(stamp_ns, pose);
    } catch (const InvalidInput& e) {
      return reject(std::string("odometry: ") + e.what());
    }
    if (pending_) {
      Waiting w = *pending_;
      w.started = std::chrono::steady_clock::now();
      process(w);
    }
  }

  // reset_count from the vehicle status (odometry.reset_count), when it is an integer.
  void on_reset_count(int64_t resets) {
    if (reset_count_ && resets != *reset_count_) {
      poses_.clear();
      ground_.clear();                                     // heights in the old frame
      vworld_.clear();                                     // cubes in the old frame
      pending_.reset();
      ++pose_resets_;
      if (warn_) warn_("vehicle estimator reset: LiDAR pose history cleared");
    }
    reset_count_ = resets;
  }

  std::string status_json(const std::string& extra_fields_json = "") const {
    const double now_s = seconds_since_start(std::chrono::steady_clock::now());
    std::optional<double> age;
    if (last_arrival_s_) age = now_s - *last_arrival_s_;
    Json j;
    j.add("schema", "track_fly.lidar_status.v1")
        .add("streaming", age.has_value() && *age < 1.)
        .add("age_s", age)
        .add("clouds", clouds_).add("published", published_).add("dropped_no_pose", dropped_no_pose_)
        .add("rejected", rejected_);
    if (last_rejection_) j.add("last_rejection", *last_rejection_); else j.null("last_rejection");
    j.add("points_in", points_in_).add("returns", returns_).add("points_out", points_out_)
        .add("points_kept", points_kept_).add("voxel_m", cfg_.voxel_m)
        .add("world_voxels", world_voxels_).add("world_shown", world_shown_).add("world_radius_m", cfg_.world_radius_m);
    if (stamp_source_) j.add("stamp_source", stamp_source_); else j.null("stamp_source");
    j.add("rate_hz", rate_hz_).add("processing_ms", processing_ms_).add("stamp_offset_s", stamp_offset_s_)
        .add("pose_resets", pose_resets_)
        .add("deskew", cfg_.deskew ? deskew_state_ : std::string("off"))
        .add("deskewed", deskewed_).add("deskew_fallbacks", deskew_fallbacks_)
        .add("scan_span_ms", scan_span_ms_);
    if (ground_current_) j.raw("ground", current_json(*ground_current_)); else j.null("ground");
    j.add("implementation", "native").add("backend", backend_->name())
        .add("processing_ms_p50", timing_.percentile(50.)).add("processing_ms_p95", timing_.percentile(95.));
    std::string out = j.str();
    if (!extra_fields_json.empty()) out = out.substr(0, out.size() - 1) + "," + extra_fields_json + "}";
    return out;
  }

  int64_t published() const { return published_; }
  const std::vector<float>& last_world() const { return cfg_.voxel_m > 0. ? voxels_ : world_; }
  const std::vector<float>& last_world_raw() const { return world_; }
  int last_segments() const { return last_segments_; }

 private:
  struct Waiting {
    int64_t stamp_ns, arrival_ns, start_ns;
    bool has_offsets;
    double base, lo, hi;
    std::chrono::steady_clock::time_point started;
  };

  void reject(const std::string& reason) {
    ++rejected_;
    if ((!last_rejection_ || reason != *last_rejection_) && warn_) warn_("LiDAR input rejected: " + reason);
    last_rejection_ = reason;
  }

  void process(Waiting w) {
    const bool waited_out = now_() - w.arrival_ns > cfg_.max_pose_wait_ns;
    Transform world_from_base;
    try {
      world_from_base = poses_.at(w.stamp_ns);
    } catch (const PoseNotYet&) {
      if (waited_out) {
        pending_.reset();
        ++dropped_no_pose_;
      } else {
        pending_ = w;
      }
      return;
    } catch (const PoseUnavailable& e) {
      pending_.reset();
      ++dropped_no_pose_;
      return reject(std::string("no pose for the cloud time: ") + e.what());
    }
    const Transform world_from_lidar = compose(world_from_base, cfg_.base_from_lidar);
    for (int k = 0; k < 3; ++k) base_xyz_[k] = world_from_base.t[k];   // the vehicle at this scan (2D flight band)
    std::optional<Plan> plan;
    last_segments_ = 0;
    if (w.has_offsets) {
      try {
        plan = deskew_plan(w.lo, w.hi, w.base, w.start_ns, [this](int64_t t) { return poses_.at(t); },
                           cfg_.base_from_lidar);
        ++deskewed_;
        last_segments_ = plan->count;
      } catch (const PoseNotYet&) {
        if (!waited_out) {                                 // the end of the scan has no pose yet: wait for it
          pending_ = w;
          return;
        }
        ++deskew_fallbacks_;
      } catch (const PoseUnavailable&) {
        ++deskew_fallbacks_;
      } catch (const InvalidInput&) {
        ++deskew_fallbacks_;
      }
    }
    pending_.reset();
    if (!plan) plan = single_plan(world_from_lidar);
    backend_->transform(*plan, world_);
    WorldCloud raw{w.stamp_ns, {world_from_lidar.t[0], world_from_lidar.t[1], world_from_lidar.t[2]}, &world_};
    WorldCloud out = raw;
    if (cfg_.voxel_m > 0.) {
      voxel_downsample(world_, cfg_.voxel_m, voxels_);
      out.xyz = &voxels_;
    }
    if (cloud_sink_) cloud_sink_(out);                     // origin first, then the cloud (the sink's order)
    ++published_;
    points_kept_ = int64_t(world_.size() / 3);
    points_out_ = int64_t(out.xyz->size() / 3);
    update_ground(raw);                                    // the ground from every point: its 5 cm bins need them
    update_world(raw);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w.started).count();
    processing_ms_ = ms;
    timing_.add(ms);
  }

  void update_world(const WorldCloud& c) {
    if (!vworld_.enabled()) return;
    vworld_.add(*c.xyz, c.stamp_ns, c.origin);
    world_voxels_ = int64_t(vworld_.size());
    const int64_t period = cfg_.world_hz > 0. ? int64_t(1e9 / cfg_.world_hz) : 0;
    // 20 % slack: scans stamped on arrival (the console's Livox driver) come 90-110 ms apart, and a strict 100 ms
    // gate dropped every other one at world_hz 10.
    if (!world_sink_ || (last_world_ns_ && c.stamp_ns - last_world_ns_ < period * 8 / 10)) return;
    last_world_ns_ = c.stamp_ns;
    world_shown_ = int64_t(vworld_.centres(centres_));
    world_sink_(c.stamp_ns, centres_);
  }

  void update_ground(const WorldCloud& c) {
    if (!cfg_.ground) return;
    std::optional<GroundEstimate> estimate;
    try {
      estimate = estimate_ground(c.xyz->data(), c.xyz->size() / 3, c.origin);
      if (estimate) ground_.add(c.stamp_ns, *estimate);
    } catch (const InvalidInput&) {
      return;
    }
    ground_current_ = ground_.current(c.stamp_ns);
    if (!ground_current_ || !ground_sink_) return;
    const auto& g = *ground_current_;
    Json j;
    j.add("schema", kGroundSchema).add("frame", kWorldFrame).add("source", "lidar")
        .precise("sensor_height_above_ground_m", c.origin[2] - g.z_m);
    if (estimate) {
      Json e;
      e.precise("z_m", estimate->z_m).precise("spread_m", estimate->spread_m).add("points", estimate->points)
          .precise("inlier_fraction", estimate->inlier_fraction);
      j.object("latest", e);
    } else {
      j.null("latest");
    }
    std::string s = j.str();
    const std::string cur = current_json(g);                // **current: its fields at the top level
    s = s.substr(0, s.size() - 1) + "," + cur.substr(1);
    ground_sink_(s);
  }

  static std::string current_json(const GroundTracker::Current& g) {
    Json j;
    j.precise("z_m", g.z_m).precise("spread_m", g.spread_m).add("scans", g.scans).precise("age_s", g.age_s)
        .add("stamp_ns", g.stamp_ns);
    return j.str();
  }

  double seconds_since_start(std::chrono::steady_clock::time_point t) const {
    return std::chrono::duration<double>(t - start_).count() + 1.;
  }

  PipelineConfig cfg_;
  std::unique_ptr<Backend> backend_;
  Clock now_;
  CloudSink cloud_sink_;
  GroundSink ground_sink_;
  Log warn_;
  VoxelWorld vworld_;
  PoseBuffer poses_;
  GroundTracker ground_;
  std::optional<GroundTracker::Current> ground_current_;
  std::optional<Waiting> pending_;
  std::optional<int64_t> reset_count_;
  std::vector<float> world_, voxels_, centres_;
  WorldSink world_sink_;
  int64_t last_world_ns_ = 0, world_voxels_ = 0, world_shown_ = 0;
  double base_xyz_[3] = {0., 0., 0.};
  int last_segments_ = 0;
  const std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
  // status (the Python node's fields)
  int64_t clouds_ = 0, published_ = 0, dropped_no_pose_ = 0, rejected_ = 0, points_in_ = 0, returns_ = 0,
          points_out_ = 0, points_kept_ = 0, pose_resets_ = 0, deskewed_ = 0, deskew_fallbacks_ = 0;
  std::optional<std::string> last_rejection_;
  const char* stamp_source_ = nullptr;
  std::optional<double> rate_hz_, last_arrival_s_, processing_ms_, stamp_offset_s_, scan_span_ms_;
  std::string deskew_state_ = "on";
  SampleWindow timing_{300};
};

}  // namespace track_fly_drivers::lidar
