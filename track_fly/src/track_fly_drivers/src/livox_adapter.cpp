// livox_adapter_native: the C++ (CPU or CUDA) version of track_fly's livox_adapter (ros_livox.py).
//
// Same inputs, outputs, parameters and status as the Python node, so the launch file can swap one for the
// other (lidar_adapter:=native):
//   in   cloud_topic (/livox/lidar)               sensor_msgs/PointCloud2, livox_ros_driver2 layout
//        odometry_topic (/track_fly/vehicle/odometry)   nav_msgs/Odometry track_fly_world -> base_link
//        status_topic (/track_fly/vehicle/status)       std_msgs/String JSON, odometry.reset_count
//   out  /track_fly/lidar/world_cloud     float32 x y z in track_fly_world (deskewed)
//        /track_fly/lidar/sensor_origin   the LiDAR in the world at the cloud's stamp
//        /track_fly/lidar/status          track_fly.lidar_status.v1 (+ implementation, backend, device)
//        /track_fly/lidar/ground          track_fly.ground.v1
// Extra parameters: backend (cuda | auto | cpu; default cuda: every scan on the GPU, the CPU if CUDA is
// unusable or fails; auto = per scan the faster one, measured while running, see lidar::AutoBackend),
// cuda_zero_copy (auto | on | off; auto = on for an integrated GPU like the Orin's) and voxel_m (default 0.25: the
// world cloud is one point per occupied 0.25 m cube, the mean of its points; 0 publishes every point). The ground
// height is measured on every point either way.
// Composed in one process with mid360_driver (launch: drivers:=native), the cloud is handed over without
// serialisation (intra-process). Sensor data in, sensor data out: nothing here talks to the autopilot.
#include <json/json.h>
#include <yaml-cpp/yaml.h>

#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include <geometry_msgs/msg/point_stamped.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/string.hpp>

#include "track_fly_drivers/lidar_adapter_cuda.hpp"
#include "track_fly_drivers/lidar_adapter_pipeline.hpp"
#include "track_fly_drivers/status.hpp"

namespace track_fly_drivers {

using namespace lidar;

namespace {

// lidar.ignore_boxes_m from vehicle_mounts.yaml: body-frame boxes [x_min, x_max, y_min, y_max, z_min, z_max] whose
// LiDAR returns are the airframe (landing legs). Missing = none.
std::vector<std::vector<double>> load_ignore_boxes(const std::string& path) {
  const YAML::Node boxes = YAML::LoadFile(path)["lidar"]["ignore_boxes_m"];
  std::vector<std::vector<double>> out;
  if (!boxes || boxes.IsNull()) return out;
  if (!boxes.IsSequence() || boxes.size() > std::size_t(Filter::kMaxBodyBoxes))
    throw std::invalid_argument("lidar.ignore_boxes_m: a list of at most 4 boxes");
  for (const auto& b : boxes) {
    if (!b.IsSequence() || b.size() != 6)
      throw std::invalid_argument("lidar.ignore_boxes_m: each box is [x_min, x_max, y_min, y_max, z_min, z_max]");
    out.push_back(b.as<std::vector<double>>());
  }
  return out;
}

// mounts.lidar_mount: base_link <- LiDAR from vehicle_mounts.yaml (body-fixed Z-Y-X roll, pitch, yaw).
std::pair<std::string, Transform> load_lidar_mount(const std::string& path) {
  const YAML::Node root = YAML::LoadFile(path);
  const YAML::Node section = root["lidar"];
  if (!root["camera"] || !root["camera"].IsMap() || !section || !section.IsMap())
    throw std::invalid_argument("mount configuration needs camera and lidar sections");
  const std::string frame = section["frame"] ? section["frame"].as<std::string>() : "livox_frame";
  if (frame.empty() || frame.size() > 128 || frame.find_first_of(" \t\r\n") != std::string::npos)
    throw std::invalid_argument("invalid LiDAR frame name");
  double angles[3];
  const char* names[3] = {"roll_deg", "pitch_deg", "yaw_deg"};
  for (int i = 0; i < 3; ++i) {
    angles[i] = section[names[i]] ? section[names[i]].as<double>() : 0.;
    if (!std::isfinite(angles[i]) || std::abs(angles[i]) > 180.)
      throw std::invalid_argument("mount angles must be finite degrees within +/-180");
    angles[i] *= M_PI / 180.;
  }
  const YAML::Node t = section["translation_m"];
  if (!t || !t.IsSequence() || t.size() != 3)
    throw std::invalid_argument("mount translation must be three finite metres within 5 m of base_link");
  Transform m;
  for (int i = 0; i < 3; ++i) {
    m.t[i] = t[i].as<double>();
    if (!std::isfinite(m.t[i]) || std::abs(m.t[i]) > 5.)
      throw std::invalid_argument("mount translation must be three finite metres within 5 m of base_link");
  }
  const double cr = std::cos(angles[0] / 2), sr = std::sin(angles[0] / 2);
  const double cp = std::cos(angles[1] / 2), sp = std::sin(angles[1] / 2);
  const double cy = std::cos(angles[2] / 2), sy = std::sin(angles[2] / 2);
  const double q[4] = {sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
                       cr * cp * cy + sr * sp * sy};
  const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  for (int i = 0; i < 4; ++i) m.q[i] = q[i] / n;
  return {frame, m};
}

int64_t stamp_ns(const builtin_interfaces::msg::Time& t) { return int64_t(t.sec) * 1'000'000'000 + t.nanosec; }

builtin_interfaces::msg::Time to_stamp(int64_t ns) {
  builtin_interfaces::msg::Time t;
  t.sec = int32_t(ns / 1'000'000'000);
  t.nanosec = uint32_t(ns % 1'000'000'000);
  return t;
}

}  // namespace

class LivoxAdapter : public rclcpp::Node {
 public:
  explicit LivoxAdapter(const rclcpp::NodeOptions& options) : rclcpp::Node("track_fly_livox", options) {
    const bool enabled = declare_parameter<bool>("enabled", false);
    const auto cloud_topic = declare_parameter<std::string>("cloud_topic", "/livox/lidar");
    const auto odometry_topic = declare_parameter<std::string>("odometry_topic", "/track_fly/vehicle/odometry");
    const auto vehicle_status_topic = declare_parameter<std::string>("status_topic", "/track_fly/vehicle/status");
    const bool deskew = declare_parameter<bool>("deskew", true);
    const bool ground = declare_parameter<bool>("ground_estimate", true);
    const auto mounts_file = declare_parameter<std::string>("mounts_file", "");
    const auto lidar_frame = declare_parameter<std::string>("lidar_frame", "");
    const double min_range = declare_parameter<double>("min_range_m", .3);
    const double max_range = declare_parameter<double>("max_range_m", 40.);
    const auto box = declare_parameter<std::vector<double>>("self_box_m", {-.75, .75, -.75, .75, -.6, .35});
    const int64_t max_tag_level = declare_parameter<int64_t>("max_tag_level", -1);
    const auto stamp_policy = declare_parameter<std::string>("stamp_policy", "auto");
    const double max_pose_wait_s = declare_parameter<double>("max_pose_wait_s", .3);
    const auto backend_name = declare_parameter<std::string>("backend", "cuda");
    const auto zero_copy = declare_parameter<std::string>("cuda_zero_copy", "auto");
    // One point per occupied voxel_m cube (the mean of its points) instead of every point; 0 publishes every point.
    const double voxel_m = declare_parameter<double>("voxel_m", 0.25);
    // The voxel world on /track_fly/lidar/voxel_world: cubes seen within world_ttl_s (0, the default: the latest scan
    // only), within world_radius_m of the LiDAR, shown after world_min_hits scans, world_hz times a second.
    // world_radius_m 0 turns it off.
    const double world_voxel_m = declare_parameter<double>("world_voxel_m", 0.25);
    const double world_radius_m = declare_parameter<double>("world_radius_m", 25.);
    const double world_ttl_s = declare_parameter<double>("world_ttl_s", 0.);     // 0: the latest scan only (no trails)
    const int64_t world_min_hits = declare_parameter<int64_t>("world_min_hits", 1);
    const double world_hz = declare_parameter<double>("world_hz", 10.);     // every scan
    // The 2D flight band: voxel-world cubes that reach into [vehicle z - band_below_m, vehicle z + band_above_m],
    // flattened onto XY (an XY-plane test at one height). Published with the voxel world on
    //   /track_fly/lidar/flight_band       PointCloud2, one point per occupied XY cell, at the vehicle's height
    //   /track_fly/lidar/flight_band_grid  nav_msgs/OccupancyGrid around the vehicle (100 occupied, 0 not seen
    //                                      occupied: there is no free-space tracking), band_radius_m each way
    //   /track_fly/lidar/vehicle_position  PointCloud2 of one point: base_link at that scan
    band_below_m_ = declare_parameter<double>("band_below_m", 0.30);
    band_above_m_ = declare_parameter<double>("band_above_m", 0.30);
    band_radius_m_ = declare_parameter<double>("band_radius_m", 15.0);
    if (!(band_below_m_ >= 0.) || !(band_above_m_ >= 0.) || !(band_radius_m_ > 0.) || band_radius_m_ > 100.)
      throw std::invalid_argument("flight band: band_below_m, band_above_m >= 0, band_radius_m in (0, 100]");
    if (!enabled) {
      RCLCPP_INFO(get_logger(), "Livox adapter disabled; no interfaces created");
      return;
    }
    if (mounts_file.empty())
      throw std::invalid_argument("mounts_file is required: the LiDAR pose on the vehicle must be declared");
    for (const auto& topic : {cloud_topic, odometry_topic})
      if (!topic_is_allowed(topic)) throw std::invalid_argument("refusing topic '" + topic + "'");

    PipelineConfig cfg;
    const auto [mount_frame, mount] = load_lidar_mount(mounts_file);
    cfg.base_from_lidar = mount;
    cfg.lidar_frame = lidar_frame.empty() ? mount_frame : lidar_frame;
    cfg.filter.min_range = min_range;
    cfg.filter.max_range = max_range;
    cfg.filter.use_box = !box.empty();
    if (cfg.filter.use_box) {
      if (box.size() != 6) throw std::invalid_argument("self box must be (x_min, x_max, y_min, y_max, z_min, z_max)");
      for (int i = 0; i < 6; ++i) cfg.filter.box[i] = float(box[std::size_t(i)]);
    }
    cfg.filter.max_tag_level = max_tag_level < 0 ? -1 : int(max_tag_level);
    const auto ignore = load_ignore_boxes(mounts_file);
    cfg.filter.n_body_boxes = int(ignore.size());
    for (std::size_t b = 0; b < ignore.size(); ++b) {
      for (int k = 0; k < 6; ++k) cfg.filter.body_boxes[b][k] = float(ignore[b][std::size_t(k)]);
      RCLCPP_INFO(get_logger(), "ignore box %zu (base_link): x %.2f..%.2f  y %.2f..%.2f  z %.2f..%.2f", b + 1,
                  ignore[b][0], ignore[b][1], ignore[b][2], ignore[b][3], ignore[b][4], ignore[b][5]);
    }
    if (max_tag_level > 2) throw std::invalid_argument("tag filtering needs a tag field and a level of 0, 1 or 2");
    cfg.stamp_policy = stamp_policy;
    cfg.max_pose_wait_ns = int64_t(max_pose_wait_s * 1e9);
    cfg.deskew = deskew;
    cfg.ground = ground;
    if (!(voxel_m >= 0.) || voxel_m > 5.) throw std::invalid_argument("voxel_m must be 0 (every point) or up to 5 m");
    cfg.voxel_m = voxel_m;
    if (!(world_voxel_m > 0.) || world_voxel_m > 5. || !(world_radius_m >= 0.) || world_radius_m > 100. ||
        !(world_ttl_s >= 0.) || world_min_hits < 1 || !(world_hz > 0.))
      throw std::invalid_argument("voxel world: world_voxel_m in (0, 5], world_radius_m in [0, 100], world_ttl_s >= 0, "
                                  "world_min_hits >= 1, world_hz > 0");
    cfg.world_voxel_m = world_voxel_m;
    cfg.world_radius_m = world_radius_m;
    cfg.world_ttl_s = world_ttl_s;
    cfg.world_min_hits = int(world_min_hits);
    cfg.world_hz = world_hz;

    std::unique_ptr<Backend> backend;
    CudaInfo cuda;
    if (backend_name != "auto" && backend_name != "cpu" && backend_name != "cuda")
      throw std::invalid_argument("backend must be auto, cpu or cuda");
    if (backend_name != "cpu") {
      auto gpu = make_cuda_backend(cuda, zero_copy);
      if (gpu) {
        // cuda: every scan on the GPU, the CPU only if CUDA fails; auto: the faster of the two per scan.
        auto mixed = std::make_unique<AutoBackend>(std::make_unique<CpuBackend>(), std::move(gpu), 20,
                                                   backend_name == "cuda");
        auto_ = mixed.get();
        backend = std::move(mixed);
      } else {
        cuda_note_ = cuda.error;
        RCLCPP_WARN(get_logger(), "backend:=%s but CUDA is not usable (%s): processing on the CPU",
                    backend_name.c_str(), cuda.error.c_str());
      }
    }
    if (!backend) backend = std::make_unique<CpuBackend>();
    backend_mode_ = backend_name;
    device_ = cuda.available ? cuda.device + (cuda.zero_copy ? ", zero-copy" : "") : std::string("CPU only");

    pipeline_ = std::make_unique<Pipeline>(cfg, std::move(backend), [this] { return now().nanoseconds(); });
    const auto sensor_qos = rclcpp::SensorDataQoS();
    cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/track_fly/lidar/world_cloud", sensor_qos);
    origin_pub_ = create_publisher<geometry_msgs::msg::PointStamped>("/track_fly/lidar/sensor_origin", sensor_qos);
    status_pub_ = create_publisher<std_msgs::msg::String>("/track_fly/lidar/status", 5);
    ground_pub_ = create_publisher<std_msgs::msg::String>("/track_fly/lidar/ground", 5);
    world_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/track_fly/lidar/voxel_world", sensor_qos);
    band_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/track_fly/lidar/flight_band", sensor_qos);
    band_grid_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>("/track_fly/lidar/flight_band_grid", 5);
    vehicle_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/track_fly/lidar/vehicle_position", sensor_qos);
    pipeline_->set_world_sink([this](int64_t stamp, const std::vector<float>& c) {
      world_pub_->publish(xyz_cloud(stamp, c));
      publish_band(stamp, c);
    });
    pipeline_->set_sinks([this](const WorldCloud& c) { publish(c); },
                         [this](const std::string& json) {
                           std_msgs::msg::String m;
                           m.data = json;
                           ground_pub_->publish(m);
                         },
                         [this](const std::string& text) { RCLCPP_WARN(get_logger(), "%s", text.c_str()); });
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        odometry_topic, sensor_qos, [this](nav_msgs::msg::Odometry::ConstSharedPtr m) { on_odometry(*m); });
    cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        cloud_topic, sensor_qos, [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr m) { on_cloud(*m); });
    if (!vehicle_status_topic.empty())
      vehicle_status_sub_ = create_subscription<std_msgs::msg::String>(
          vehicle_status_topic, 5, [this](std_msgs::msg::String::ConstSharedPtr m) { on_vehicle_status(*m); });
    status_timer_ = create_wall_timer(std::chrono::seconds(1), [this] { publish_status(); });
    RCLCPP_INFO(get_logger(), "Livox adapter (native, backend %s, GPU: %s) listening on %s (frame %s, stamp policy %s)%s",
                backend_name.c_str(), device_.c_str(), cloud_topic.c_str(), cfg.lidar_frame.c_str(),
                stamp_policy.c_str(), cuda_note_.empty() ? "" : (" - CUDA: " + cuda_note_).c_str());
  }

 private:
  void on_cloud(const sensor_msgs::msg::PointCloud2& m) {
    Layout layout;
    layout.width = m.width;
    layout.height = m.height;
    layout.point_step = m.point_step;
    layout.row_step = m.row_step;
    layout.is_bigendian = m.is_bigendian;
    layout.fields.reserve(m.fields.size());
    for (const auto& f : m.fields) layout.fields.push_back({f.name, f.offset, f.datatype, f.count});
    try {
      pipeline_->on_cloud(m.header.frame_id, stamp_ns(m.header.stamp), layout, m.data.data(), m.data.size());
    } catch (const std::runtime_error& e) {         // a CUDA failure: report it, keep the node up
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "LiDAR processing failed: %s", e.what());
      last_error_ = e.what();
    }
  }

  void on_odometry(const nav_msgs::msg::Odometry& m) {
    Transform pose;
    const auto& p = m.pose.pose.position;
    const auto& q = m.pose.pose.orientation;
    pose.t[0] = p.x; pose.t[1] = p.y; pose.t[2] = p.z;
    pose.q[0] = q.x; pose.q[1] = q.y; pose.q[2] = q.z; pose.q[3] = q.w;
    try {
      pipeline_->on_odometry(m.header.frame_id, m.child_frame_id, stamp_ns(m.header.stamp), pose);
    } catch (const std::runtime_error& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "LiDAR processing failed: %s", e.what());
      last_error_ = e.what();
    }
  }

  void on_vehicle_status(const std_msgs::msg::String& m) {
    ::Json::Value root;
    ::Json::CharReaderBuilder builder;
    std::string errors;
    std::unique_ptr<::Json::CharReader> reader(builder.newCharReader());
    if (!reader->parse(m.data.data(), m.data.data() + m.data.size(), &root, &errors) || !root.isObject()) return;
    const ::Json::Value& odometry = root["odometry"];
    if (!odometry.isObject()) return;
    const ::Json::Value& resets = odometry["reset_count"];
    if (resets.type() != ::Json::intValue && resets.type() != ::Json::uintValue) return;   // ints only, as the Python
    pipeline_->on_reset_count(resets.asInt64());
  }

  void publish(const WorldCloud& c) {
    geometry_msgs::msg::PointStamped origin;
    origin.header.stamp = to_stamp(c.stamp_ns);
    origin.header.frame_id = kWorldFrame;
    origin.point.x = c.origin[0];
    origin.point.y = c.origin[1];
    origin.point.z = c.origin[2];
    origin_pub_->publish(origin);                          // origin first: consumers pair by stamp
    cloud_pub_->publish(xyz_cloud(c.stamp_ns, *c.xyz));
  }

  // The voxel world's cubes in the vehicle's height band, flattened onto XY (see band_below_m).
  void publish_band(int64_t stamp_ns, const std::vector<float>& centres) {
    const double* b = pipeline_->base_position();
    const double v = pipeline_->world_voxel_m(), lo = b[2] - band_below_m_, hi = b[2] + band_above_m_;
    const double inv = 1. / v;
    const int half = int(std::ceil(band_radius_m_ * inv));
    const int64_t gx0 = int64_t(std::floor(b[0] * inv)) - half, gy0 = int64_t(std::floor(b[1] * inv)) - half;
    const int side = 2 * half + 1;
    std::vector<int8_t> grid(std::size_t(side) * side, 0);
    band_xyz_.clear();
    for (std::size_t i = 0; i + 2 < centres.size(); i += 3) {
      const double z = centres[i + 2];
      if (z + v / 2 < lo || z - v / 2 > hi) continue;      // the cube does not reach into the band
      const int64_t gx = int64_t(std::floor(centres[i] * inv)) - gx0, gy = int64_t(std::floor(centres[i + 1] * inv)) - gy0;
      if (gx < 0 || gy < 0 || gx >= side || gy >= side) continue;
      int8_t& cell = grid[std::size_t(gy) * side + std::size_t(gx)];
      if (cell) continue;                                  // one point per XY cell
      cell = 100;
      band_xyz_.insert(band_xyz_.end(), {centres[i], centres[i + 1], float(b[2])});
    }
    band_pub_->publish(xyz_cloud(stamp_ns, band_xyz_));
    vehicle_pub_->publish(xyz_cloud(stamp_ns, {float(b[0]), float(b[1]), float(b[2])}));
    auto g = std::make_unique<nav_msgs::msg::OccupancyGrid>();
    g->header.stamp = to_stamp(stamp_ns);
    g->header.frame_id = kWorldFrame;
    g->info.map_load_time = g->header.stamp;
    g->info.resolution = float(v);
    g->info.width = uint32_t(side);
    g->info.height = uint32_t(side);
    g->info.origin.position.x = double(gx0) * v;
    g->info.origin.position.y = double(gy0) * v;
    g->info.origin.position.z = b[2];
    g->info.origin.orientation.w = 1.;
    g->data = std::move(grid);
    band_grid_pub_->publish(std::move(g));
  }

  std::unique_ptr<sensor_msgs::msg::PointCloud2> xyz_cloud(int64_t stamp_ns, const std::vector<float>& xyz) {
    auto msg = std::make_unique<sensor_msgs::msg::PointCloud2>();
    msg->header.stamp = to_stamp(stamp_ns);
    msg->header.frame_id = kWorldFrame;
    const std::size_t n = xyz.size() / 3;
    msg->height = 1;
    msg->width = uint32_t(n);
    const char* names[3] = {"x", "y", "z"};
    for (uint32_t i = 0; i < 3; ++i) {
      sensor_msgs::msg::PointField f;
      f.name = names[i];
      f.offset = 4 * i;
      f.datatype = sensor_msgs::msg::PointField::FLOAT32;
      f.count = 1;
      msg->fields.push_back(f);
    }
    msg->is_bigendian = false;
    msg->point_step = 12;
    msg->row_step = uint32_t(12 * n);
    msg->is_dense = false;                                  // as the Python's message (default)
    msg->data.resize(12 * n);
    if (n) std::memcpy(msg->data.data(), xyz.data(), 12 * n);
    return msg;
  }

  void publish_status() {
    Json extra;
    extra.add("backend_mode", backend_mode_).add("device", device_);
    if (auto_) {
      extra.add("cpu_ms_avg", auto_->cost_ms(0)).add("cuda_ms_avg", auto_->cost_ms(1))
          .add("backend_switches", auto_->switches()).add("cuda_retired", auto_->cuda_retired());
    }
    if (!cuda_note_.empty()) extra.add("cuda_unavailable", cuda_note_);
    if (!last_error_.empty()) extra.add("last_error", last_error_);
    const std::string e = extra.str();
    std_msgs::msg::String m;
    m.data = pipeline_->status_json(e.substr(1, e.size() - 2));
    status_pub_->publish(m);
  }

  std::unique_ptr<Pipeline> pipeline_;
  AutoBackend* auto_ = nullptr;                  // owned by the pipeline when backend:=auto found a GPU
  std::string device_, cuda_note_, last_error_, backend_mode_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_pub_, world_pub_, band_pub_, vehicle_pub_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr band_grid_pub_;
  double band_below_m_ = 0.3, band_above_m_ = 0.3, band_radius_m_ = 15.;
  std::vector<float> band_xyz_;
  rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr origin_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_, ground_pub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr vehicle_status_sub_;
  rclcpp::TimerBase::SharedPtr status_timer_;
};

}  // namespace track_fly_drivers

RCLCPP_COMPONENTS_REGISTER_NODE(track_fly_drivers::LivoxAdapter)
