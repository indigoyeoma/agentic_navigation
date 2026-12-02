// Native Livox MID-360 driver for Track Fly: UDP packets -> PointCloud2 + Imu, in C++.
//
// Outputs (same layout and conventions as the lab console's livox_ros_driver2, xfer_format 0, so
// livox_adapter and the patched FAST-LIO read them unchanged):
//   cloud_topic   sensor_msgs/PointCloud2  26-byte points x y z intensity tag line timestamp, frame_id
//   imu_topic     sensor_msgs/Imu          gyro rad/s, acceleration in g (as the Livox driver), imu_frame_id
//   status_topic  std_msgs/String JSON     track_fly.lidar_driver_status.v1, 1 Hz
//
// Input modes (parameter `mode`):
//   sdk      Livox SDK2 discovers the sensor, sets its work mode, point type, scan pattern and IMU
//            (configure_sensor), and hands over its packets. Needs the MID-360's host ports free: the
//            console's livox_ros_driver2 must not be running.
//   passive  Own UDP sockets on the host address the sensor was configured to send to, with kernel
//            receive timestamps. Sends nothing to the sensor (no discovery, no configuration): it relies
//            on the MID-360 streaming to its configured host, as it does after power-up.
//
// Timing (parameter `clock`, see clock_mapper.hpp): `auto` uses a PTP/GPS-synchronised packet time when
// it is plausibly the host clock and otherwise maps the sensor's own clock onto the host clock; `arrival`
// reproduces livox_ros_driver2 (host time when the packet is handled), for comparison. Frames are cut at
// multiples of frame_period_ms of sensor time and published as soon as the first packet of the next
// frame arrives.
//
// This node talks to the LiDAR only. It has no publisher or client on any autopilot interface and
// refuses topics that contain "mavros" (test_no_actuation.py checks the source as well).
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <mutex>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <std_msgs/msg/string.hpp>

#include "track_fly_drivers/clock_mapper.hpp"
#include "track_fly_drivers/livox_wire.hpp"
#include "track_fly_drivers/status.hpp"

#ifdef TRACK_FLY_HAVE_LIVOX_SDK
#include <cstddef>
#include <livox_lidar_api.h>
#include <livox_lidar_def.h>
static_assert(sizeof(LivoxLidarEthernetPacket) == sizeof(track_fly_drivers::WireHeader) + 1,
              "SDK packet header differs from the wire header");
static_assert(offsetof(LivoxLidarEthernetPacket, timestamp) == offsetof(track_fly_drivers::WireHeader, timestamp),
              "SDK packet timestamp offset");
static_assert(offsetof(LivoxLidarEthernetPacket, data) == sizeof(track_fly_drivers::WireHeader),
              "SDK packet data offset");
static_assert(sizeof(LivoxLidarCartesianHighRawPoint) == sizeof(track_fly_drivers::WireHighPoint) &&
              sizeof(LivoxLidarCartesianLowRawPoint) == sizeof(track_fly_drivers::WireLowPoint) &&
              sizeof(LivoxLidarImuRawPoint) == sizeof(track_fly_drivers::WireImu),
              "SDK raw point sizes");
#endif

namespace track_fly_drivers {
namespace {

int64_t realtime_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::system_clock::now().time_since_epoch()).count();
}

// Host address and ports from a Livox SDK2 JSON config (MID360.host_net_info); empty when absent.
struct NetConfig {
  std::string host_ip;
  int point_port = 0, imu_port = 0, cmd_port = 0, push_port = 0;
};

NetConfig read_net_config(const std::string& path) {
  NetConfig net;
  std::ifstream stream(path);
  if (!stream) return net;
  std::stringstream text;
  text << stream.rdbuf();
  const std::string s = text.str();
  auto string_value = [&](const char* key) {
    std::smatch m;
    std::regex re(std::string("\"") + key + "\"\\s*:\\s*\"([^\"]*)\"");
    return std::regex_search(s, m, re) ? m[1].str() : std::string();
  };
  // host_net_info keys come after lidar_net_info's; take the host section only.
  const auto host = s.find("host_net_info");
  const std::string tail = host == std::string::npos ? s : s.substr(host);
  auto int_value = [&](const char* key) {
    std::smatch m;
    std::regex re(std::string("\"") + key + "\"\\s*:\\s*([0-9]+)");
    return std::regex_search(tail, m, re) ? std::stoi(m[1].str()) : 0;
  };
  net.host_ip = string_value("point_data_ip");
  net.point_port = int_value("point_data_port");
  net.imu_port = int_value("imu_data_port");
  net.cmd_port = int_value("cmd_data_port");
  net.push_port = int_value("push_msg_port");
  return net;
}

// Name of the interface that holds `ip`, or "" when none does.
std::string interface_with(const std::string& ip) {
  struct ifaddrs* list = nullptr;
  if (getifaddrs(&list) != 0) return "";
  std::string found;
  for (auto* it = list; it != nullptr; it = it->ifa_next) {
    if (!it->ifa_addr || it->ifa_addr->sa_family != AF_INET) continue;
    char text[INET_ADDRSTRLEN];
    inet_ntop(AF_INET, &reinterpret_cast<sockaddr_in*>(it->ifa_addr)->sin_addr, text, sizeof(text));
    if (ip == text) { found = it->ifa_name; break; }
  }
  freeifaddrs(list);
  return found;
}

// Open a UDP socket bound to ip:port. Returns the fd, or -errno.
int open_udp(const std::string& ip, int port, int receive_buffer, bool kernel_stamps) {
  const int fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
  if (fd < 0) return -errno;
  if (receive_buffer > 0) setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &receive_buffer, sizeof(receive_buffer));
  if (kernel_stamps) {
    const int on = 1;
    setsockopt(fd, SOL_SOCKET, SO_TIMESTAMPNS, &on, sizeof(on));
  }
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_port = htons(static_cast<uint16_t>(port));
  if (inet_pton(AF_INET, ip.c_str(), &address.sin_addr) != 1) {
    close(fd);
    return -EINVAL;
  }
  if (bind(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
    const int error = errno;
    close(fd);
    return -error;
  }
  return fd;
}

const char* clock_name(int policy) {
  static const char* names[] = {"auto", "mapped", "sensor", "arrival"};
  return names[policy];
}

}  // namespace

class Mid360Driver : public rclcpp::Node {
 public:
  explicit Mid360Driver(const rclcpp::NodeOptions& options) : rclcpp::Node("track_fly_mid360", options) {
    mode_ = declare_parameter<std::string>("mode", "sdk");
    std::string config_path = declare_parameter<std::string>("config_path", "");
    std::string host_ip = declare_parameter<std::string>("host_ip", "");
    int point_port = declare_parameter<int>("point_port", 0);
    int imu_port = declare_parameter<int>("imu_port", 0);
    frame_id_ = declare_parameter<std::string>("frame_id", "livox_frame");
    imu_frame_id_ = declare_parameter<std::string>("imu_frame_id", "livox_frame");
    const auto cloud_topic = declare_parameter<std::string>("cloud_topic", "/livox/lidar");
    const auto imu_topic = declare_parameter<std::string>("imu_topic", "/livox/imu");
    const auto status_topic = declare_parameter<std::string>("status_topic", "/track_fly/lidar_driver/status");
    publish_imu_ = declare_parameter<bool>("publish_imu", true);
    const double period_ms = declare_parameter<double>("frame_period_ms", 100.);
    const std::string clock = declare_parameter<std::string>("clock", "auto");
    const bool drop_no_return = declare_parameter<bool>("drop_no_return", false);
    const double transport_delay_us = declare_parameter<double>("transport_delay_us", 0.);
    receive_buffer_ = declare_parameter<int>("receive_buffer_bytes", 8 * 1024 * 1024);
    configure_sensor_ = declare_parameter<bool>("configure_sensor", true);
    point_type_ = declare_parameter<std::string>("point_type", "high");
    scan_pattern_ = declare_parameter<std::string>("scan_pattern", "non_repetitive");
    enable_imu_ = declare_parameter<bool>("enable_imu", true);
    sdk_console_log_ = declare_parameter<bool>("sdk_console_log", false);
    const int cloud_depth = declare_parameter<int>("cloud_qos_depth", 5);
    const int imu_depth = declare_parameter<int>("imu_qos_depth", 50);

    if (mode_ != "sdk" && mode_ != "passive") throw std::invalid_argument("mode must be sdk or passive");
    static const std::vector<std::string> clocks = {"auto", "mapped", "sensor", "arrival"};
    const auto found = std::find(clocks.begin(), clocks.end(), clock);
    if (found == clocks.end()) throw std::invalid_argument("clock must be auto, mapped, sensor or arrival");
    clock_policy_ = static_cast<int>(found - clocks.begin());
    if (!(period_ms >= 10. && period_ms <= 1000.)) throw std::invalid_argument("frame_period_ms must be 10..1000");
    if (point_type_ != "high" && point_type_ != "low") throw std::invalid_argument("point_type must be high or low");
    if (scan_pattern_ != "non_repetitive" && scan_pattern_ != "repetitive" && scan_pattern_ != "repetitive_low")
      throw std::invalid_argument("scan_pattern must be non_repetitive, repetitive or repetitive_low");
    for (const auto& topic : {cloud_topic, imu_topic, status_topic}) {
      if (!topic_is_allowed(topic)) {
        throw std::invalid_argument("refusing topic '" + topic + "': the driver never publishes under mavros");
      }
    }
    if (frame_id_.empty() || imu_frame_id_.empty()) throw std::invalid_argument("frame ids must not be empty");

    if (config_path.empty()) {
      config_path = ament_index_cpp::get_package_share_directory("track_fly") + "/config/mid360_config.json";
    }
    config_path_ = config_path;
    const NetConfig net = read_net_config(config_path);
    host_ip_ = host_ip.empty() ? net.host_ip : host_ip;
    point_port_ = point_port ? point_port : net.point_port;
    imu_port_ = imu_port ? imu_port : net.imu_port;
    cmd_port_ = net.cmd_port;
    push_port_ = net.push_port;
    if (host_ip_.empty() || point_port_ <= 0 || imu_port_ <= 0) {
      throw std::invalid_argument("no host address or ports: give host_ip/point_port/imu_port or a config_path "
                                  "with MID360.host_net_info (" + config_path + ")");
    }

    ClockMapperConfig clock_config;
    clock_config.transport_delay_ns = static_cast<int64_t>(transport_delay_us * 1e3);
    mapper_ = ClockMapper(clock_config);
    AssemblerConfig assembler_config;
    assembler_config.frame_period_ns = static_cast<int64_t>(period_ms * 1e6);
    assembler_config.drop_no_return = drop_no_return;
    assembler_ = FrameAssembler(assembler_config);
    period_ns_ = assembler_config.frame_period_ns;

    // Reliable, like livox_ros_driver2: the patched FAST-LIO subscribes reliably to the IMU by default,
    // and best-effort subscribers (livox_adapter) still match a reliable publisher.
    cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(cloud_topic, rclcpp::QoS(cloud_depth));
    if (publish_imu_) imu_pub_ = create_publisher<sensor_msgs::msg::Imu>(imu_topic, rclcpp::QoS(imu_depth));
    status_pub_ = create_publisher<std_msgs::msg::String>(status_topic, 5);

    publisher_ = std::thread([this] { publish_loop(); });
    flush_timer_ = create_wall_timer(std::chrono::milliseconds(20), [this] { flush_stale(); });
    status_timer_ = create_wall_timer(std::chrono::seconds(1), [this] { publish_status(); });
    start_timer_ = create_wall_timer(std::chrono::seconds(2), [this] { try_start(); });
    try_start();
    RCLCPP_INFO(get_logger(), "MID-360 driver (%s mode, clock %s) for %s:%d/%d -> %s%s", mode_.c_str(),
                clock.c_str(), host_ip_.c_str(), point_port_, imu_port_, cloud_topic.c_str(),
                publish_imu_ ? (" and " + imu_topic).c_str() : "");
  }

  ~Mid360Driver() override {
    stopping_ = true;
    queue_cv_.notify_all();
    for (auto& t : receivers_) if (t.joinable()) t.join();
    for (int fd : sockets_) close(fd);
#ifdef TRACK_FLY_HAVE_LIVOX_SDK
    if (sdk_running_) {
      LivoxLidarSdkUninit();
      sdk_running_ = false;
      sdk_owner().store(nullptr);
    }
#endif
    if (publisher_.joinable()) publisher_.join();
  }

  // ---- packets, from either input --------------------------------------------------------------
  void on_packet(const uint8_t* buffer, std::size_t size, int64_t arrival_ns) {
    std::string why;
    const auto packet = parse_packet(buffer, size, &why);
    std::lock_guard<std::mutex> lock(mutex_);
    last_packet_ns_ = arrival_ns;
    if (!packet) {
      ++rejected_;
      last_rejection_ = why;
      return;
    }
    const WireHeader& h = packet->header;
    time_type_ = h.time_type;
    const int64_t sensor_ns = static_cast<int64_t>(h.timestamp);
    if (mapper_.observe(sensor_ns, arrival_ns)) {
      ++clock_resets_;
      assembler_.clear();            // the open frame's times are on the old mapping
    }
    residual_ms_.add(double(mapper_.last_residual_ns()) * 1e-6);
    const int64_t host_ns = host_time(h, sensor_ns, arrival_ns);
    if (h.data_type == kImu) {
      imu_sequence_.update(h.udp_cnt);
      imu_rate_.tick(arrival_ns);
      if (imu_pub_) publish_imu(*packet, host_ns);
      return;
    }
    point_sequence_.update(h.udp_cnt);
    packet_rate_.tick(arrival_ns);
    point_rate_.tick(arrival_ns, h.dot_num);
    std::vector<Frame> done;
    assembler_.add(*packet, sensor_ns, host_ns, done);
    for (auto& frame : done) enqueue(std::move(frame));
  }

 private:
  // Host time of the packet's first sample under the clock policy (mutex_ held).
  int64_t host_time(const WireHeader& h, int64_t sensor_ns, int64_t arrival_ns) {
    const bool synced = h.time_type == kPtp || h.time_type == kGps;
    switch (clock_policy_) {
      case 3:  // arrival: what livox_ros_driver2 does without PTP
        clock_source_ = "arrival";
        return arrival_ns;
      case 2:  // sensor: trust the packet time as host time
        clock_source_ = "sensor";
        return sensor_ns;
      case 1:  // mapped
        clock_source_ = "mapped";
        return causal(h, *mapper_.map(sensor_ns), arrival_ns);
      default:  // auto
        if (synced && std::llabs(arrival_ns - sensor_ns) < 1'000'000'000LL) {
          clock_source_ = "sensor (synchronised)";
          return sensor_ns;
        }
        clock_source_ = "mapped";
        return causal(h, *mapper_.map(sensor_ns), arrival_ns);
    }
  }

  // Every point of a packet was captured before the packet arrived: a mapped first-point time is never
  // later than the arrival minus the packet's own span (the mapper's line can overshoot by microseconds).
  static int64_t causal(const WireHeader& h, int64_t mapped_ns, int64_t arrival_ns) {
    const auto span = static_cast<int64_t>(point_interval_ns(h) * double(h.dot_num > 0 ? h.dot_num - 1 : 0));
    return std::min(mapped_ns, arrival_ns - span);
  }

  void publish_imu(const Packet& packet, int64_t host_ns) {
    const WireImu sample = imu_sample(packet);
    auto msg = std::make_unique<sensor_msgs::msg::Imu>();
    msg->header.stamp = rclcpp::Time(host_ns);
    msg->header.frame_id = imu_frame_id_;
    msg->angular_velocity.x = sample.gyro_x;
    msg->angular_velocity.y = sample.gyro_y;
    msg->angular_velocity.z = sample.gyro_z;
    msg->linear_acceleration.x = sample.acc_x;
    msg->linear_acceleration.y = sample.acc_y;
    msg->linear_acceleration.z = sample.acc_z;
    imu_pub_->publish(std::move(msg));
    ++imu_published_;
  }

  // ---- frames: the receive path hands them over, one thread serialises and publishes -------------
  void enqueue(Frame frame) {
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      if (queue_.size() >= 2) {
        queue_.pop_front();          // the publisher is behind: keep the newest
        ++frames_dropped_;
      }
      queue_.push_back(std::move(frame));
    }
    queue_cv_.notify_one();
  }

  void flush_stale() {
    std::optional<Frame> frame;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      // Nothing more arrived for this frame for a frame period after its last point: the sensor stopped
      // or the rest of the frame was lost. Publish what there is rather than hold it.
      if (assembler_.has_points() && realtime_ns() - assembler_.open_last_point_ns() > period_ns_ + 50'000'000) {
        frame = assembler_.flush();
        ++frames_flushed_;
      }
    }
    if (frame) enqueue(std::move(*frame));
  }

  void publish_loop() {
    while (true) {
      Frame frame;
      {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        queue_cv_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
        if (stopping_) return;
        frame = std::move(queue_.front());
        queue_.pop_front();
      }
      auto msg = std::make_unique<sensor_msgs::msg::PointCloud2>();
      msg->header.stamp = rclcpp::Time(frame.stamp_ns);
      msg->header.frame_id = frame_id_;
      msg->height = 1;
      msg->width = static_cast<uint32_t>(frame.points.size());
      msg->fields.reserve(std::size(kCloudFields));
      for (const auto& spec : kCloudFields) {
        sensor_msgs::msg::PointField field;
        field.name = spec.name;
        field.offset = spec.offset;
        field.datatype = spec.datatype;
        field.count = 1;
        msg->fields.push_back(field);
      }
      msg->is_bigendian = false;
      msg->point_step = sizeof(CloudPoint);
      msg->row_step = msg->point_step * msg->width;
      msg->is_dense = true;
      msg->data.resize(std::size_t(msg->row_step));
      std::memcpy(msg->data.data(), frame.points.data(), msg->data.size());
      cloud_pub_->publish(std::move(msg));
      const int64_t now = realtime_ns();
      std::lock_guard<std::mutex> lock(stats_mutex_);
      ++frames_published_;
      cloud_rate_.tick(now);
      publish_delay_ms_.add(double(now - frame.last_point_ns) * 1e-6);
      last_frame_points_ = frame.points.size();
      last_frame_returns_ = frame.returns;
      last_frame_packets_ = frame.packets;
      last_frame_span_ms_ = double(frame.last_point_ns - frame.stamp_ns) * 1e-6;
      frames_overflowed_ += frame.overflow != 0;
    }
  }

  // ---- input start-up (retried every 2 s until it works) -------------------------------------------
  void try_start() {
    if (started_) return;
    const std::string interface = host_ip_ == "127.0.0.1" ? "lo" : interface_with(host_ip_);
    if (interface.empty()) {
      set_error("no network interface has the address " + host_ip_ +
                " that the MID-360 sends to (is the LiDAR's Ethernet link up and configured?)");
      return;
    }
    interface_ = interface;
    if (mode_ == "passive") {
      start_passive();
    } else {
      start_sdk();
    }
  }

  void start_passive() {
    const int points = open_udp(host_ip_, point_port_, receive_buffer_, true);
    const int imu = open_udp(host_ip_, imu_port_, receive_buffer_, true);
    if (points < 0 || imu < 0) {
      if (points >= 0) close(points);
      if (imu >= 0) close(imu);
      const int error = points < 0 ? -points : -imu;
      set_error(std::string("cannot open the MID-360 data ports: ") + std::strerror(error) +
                (error == EADDRINUSE ? " (another Livox driver holds them, e.g. the console's livox_ros_driver2)"
                                     : ""));
      return;
    }
    sockets_ = {points, imu};
    for (int fd : sockets_) receivers_.emplace_back([this, fd] { receive_loop(fd); });
    started_ = true;
    clear_error();
    start_timer_->cancel();
    RCLCPP_INFO(get_logger(), "listening passively on %s %s:%d (points) and :%d (IMU)", interface_.c_str(),
                host_ip_.c_str(), point_port_, imu_port_);
  }

  void receive_loop(int fd) {
    std::vector<uint8_t> buffer(65536);
    alignas(cmsghdr) char control[256];
    while (!stopping_) {
      pollfd p{fd, POLLIN, 0};
      if (poll(&p, 1, 200) <= 0) continue;
      iovec io{buffer.data(), buffer.size()};
      msghdr message{};
      message.msg_iov = &io;
      message.msg_iovlen = 1;
      message.msg_control = control;
      message.msg_controllen = sizeof(control);
      const ssize_t size = recvmsg(fd, &message, 0);
      if (size <= 0) continue;
      int64_t arrival = 0;
      for (cmsghdr* c = CMSG_FIRSTHDR(&message); c != nullptr; c = CMSG_NXTHDR(&message, c)) {
        if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_TIMESTAMPNS) {
          timespec ts;
          std::memcpy(&ts, CMSG_DATA(c), sizeof(ts));
          arrival = int64_t(ts.tv_sec) * 1'000'000'000LL + ts.tv_nsec;
        }
      }
      if (arrival == 0) arrival = realtime_ns();
      on_packet(buffer.data(), std::size_t(size), arrival);
    }
  }

#ifdef TRACK_FLY_HAVE_LIVOX_SDK
  static std::atomic<Mid360Driver*>& sdk_owner() {
    static std::atomic<Mid360Driver*> owner{nullptr};
    return owner;
  }

  static void sdk_points(uint32_t, uint8_t, LivoxLidarEthernetPacket* data, void* self) {
    const int64_t arrival = realtime_ns();
    if (data == nullptr || self == nullptr) return;
    static_cast<Mid360Driver*>(self)->on_packet(reinterpret_cast<const uint8_t*>(data), data->length, arrival);
  }

  static void sdk_info_change(const uint32_t handle, const LivoxLidarInfo* info, void* self) {
    if (info == nullptr || self == nullptr) return;
    static_cast<Mid360Driver*>(self)->on_sensor(handle, *info);
  }

  static void sdk_push(const uint32_t, const uint8_t, const char* info, void* self) {
    if (info == nullptr || self == nullptr) return;
    auto* driver = static_cast<Mid360Driver*>(self);
    std::lock_guard<std::mutex> lock(driver->stats_mutex_);
    driver->push_info_ = std::string(info).substr(0, 2000);
  }

  static void sdk_control(livox_status status, uint32_t, LivoxLidarAsyncControlResponse* response, void* item) {
    auto* entry = static_cast<std::pair<Mid360Driver*, std::string>*>(item);
    if (entry == nullptr) return;
    const bool ok = status == kLivoxLidarStatusSuccess && (response == nullptr || response->ret_code == 0);
    {
      std::lock_guard<std::mutex> lock(entry->first->stats_mutex_);
      entry->first->sensor_config_[entry->second] =
          ok ? "ok" : "failed (status " + std::to_string(status) + ", code " +
                          std::to_string(response ? response->ret_code : -1) + ")";
    }
    delete entry;
  }

  void control(const std::string& name, livox_status sent) {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    sensor_config_[name] = sent == kLivoxLidarStatusSuccess ? "sent" : "not sent (" + std::to_string(sent) + ")";
  }

  void on_sensor(uint32_t handle, const LivoxLidarInfo& info) {
    {
      std::lock_guard<std::mutex> lock(stats_mutex_);
      sensor_sn_ = std::string(info.sn, strnlen(info.sn, sizeof(info.sn)));
      sensor_ip_ = std::string(info.lidar_ip, strnlen(info.lidar_ip, sizeof(info.lidar_ip)));
      sensor_type_ = info.dev_type;
      sensor_connected_ = true;
    }
    RCLCPP_INFO(get_logger(), "MID-360 %s at %s connected", sensor_sn_.c_str(), sensor_ip_.c_str());
    if (!configure_sensor_) return;
    auto item = [this](const char* name) { return new std::pair<Mid360Driver*, std::string>(this, name); };
    control("work_mode", SetLivoxLidarWorkMode(handle, kLivoxLidarNormal, sdk_control, item("work_mode")));
    control("point_type", SetLivoxLidarPclDataType(
        handle, point_type_ == "high" ? kLivoxLidarCartesianCoordinateHighData : kLivoxLidarCartesianCoordinateLowData,
        sdk_control, item("point_type")));
    const LivoxLidarScanPattern pattern =
        scan_pattern_ == "repetitive" ? kLivoxLidarScanPatternRepetive
        : scan_pattern_ == "repetitive_low" ? kLivoxLidarScanPatternRepetiveLowFrameRate
                                            : kLivoxLidarScanPatternNoneRepetive;
    control("scan_pattern", SetLivoxLidarScanPattern(handle, pattern, sdk_control, item("scan_pattern")));
    control("imu", enable_imu_ ? EnableLivoxLidarImuData(handle, sdk_control, item("imu"))
                               : DisableLivoxLidarImuData(handle, sdk_control, item("imu")));
  }

  void start_sdk() {
    // Probe the host ports first: the SDK reports a port clash only on its console.
    for (int port : {point_port_, imu_port_, cmd_port_, push_port_}) {
      if (port <= 0) continue;
      const int fd = open_udp(host_ip_, port, 0, false);
      if (fd < 0) {
        set_error("MID-360 host port " + std::to_string(port) + " is not free: " + std::strerror(-fd) +
                  (-fd == EADDRINUSE ? " (another Livox driver holds it, e.g. the console's livox_ros_driver2)" : ""));
        return;
      }
      close(fd);
    }
    Mid360Driver* expected = nullptr;
    if (!sdk_owner().compare_exchange_strong(expected, this)) {
      set_error("the Livox SDK is already used by another driver in this process");
      return;
    }
    if (!sdk_console_log_) DisableLivoxSdkConsoleLogger();
    if (!LivoxLidarSdkInit(config_path_.c_str())) {
      LivoxLidarSdkUninit();
      sdk_owner().store(nullptr);
      set_error("Livox SDK2 could not start with " + config_path_);
      return;
    }
    SetLivoxLidarPointCloudCallBack(sdk_points, this);
    SetLivoxLidarImuDataCallback(sdk_points, this);    // same packet format, data_type 0
    SetLivoxLidarInfoChangeCallback(sdk_info_change, this);
    SetLivoxLidarInfoCallback(sdk_push, this);
    if (!LivoxLidarSdkStart()) {
      LivoxLidarSdkUninit();
      sdk_owner().store(nullptr);
      set_error("Livox SDK2 did not start");
      return;
    }
    sdk_running_ = true;
    started_ = true;
    clear_error();
    start_timer_->cancel();
    LivoxLidarSdkVer version{};
    GetLivoxLidarSdkVer(&version);
    sdk_version_ = std::to_string(version.major) + "." + std::to_string(version.minor) + "." +
                   std::to_string(version.patch);
    RCLCPP_INFO(get_logger(), "Livox SDK2 %s started on %s (%s)", sdk_version_.c_str(), interface_.c_str(),
                config_path_.c_str());
  }
#else
  void start_sdk() {
    set_error("this build has no Livox SDK2 (liblivox_lidar_sdk_shared): use mode:=passive");
  }
#endif

  void set_error(const std::string& error) {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    if (error != last_error_) RCLCPP_WARN(get_logger(), "%s", error.c_str());
    last_error_ = error;
  }
  void clear_error() {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    last_error_.clear();
  }

  // ---- status ------------------------------------------------------------------------------------
  void publish_status() {
    const int64_t now = realtime_ns();
    Json clock, frames, input, sensor, config;
    bool streaming;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      streaming = last_packet_ns_ > 0 && now - last_packet_ns_ < 1'000'000'000LL;
      clock.add("policy", clock_name(clock_policy_))
          .add("source", clock_source_)
          .add("time_type", time_type_ == kNoSync ? "none (sensor boot clock)" : time_type_ == kPtp ? "PTP/gPTP" : "GPS")
          .add("mapped_offset_s", double(mapper_.offset_ns()) * 1e-9)
          .add("drift_ppm", mapper_.drift_ppm())
          .add("resets", clock_resets_)
          .add("arrival_delay_ms_p50", residual_ms_.percentile(50))
          .add("arrival_delay_ms_p95", residual_ms_.percentile(95))
          .add("arrival_delay_ms_max", residual_ms_.percentile(100));
      input.add("point_packets_hz", packet_rate_.rate(now))
          .add("points_hz", point_rate_.rate(now))
          .add("imu_hz", imu_rate_.rate(now))
          .add("point_packets_lost", point_sequence_.lost())
          .add("imu_packets_lost", imu_sequence_.lost())
          .add("counter_restarts", point_sequence_.restarts() + imu_sequence_.restarts())
          .add("reordered_packets", point_sequence_.reordered() + imu_sequence_.reordered())
          .add("rejected", rejected_)
          .add("last_rejection", last_rejection_)
          .add("late_points", assembler_.late_points());
    }
    std::string error, push;
    {
      std::lock_guard<std::mutex> lock(stats_mutex_);
      frames.add("published", frames_published_)
          .add("rate_hz", cloud_rate_.rate(now))
          .add("dropped", frames_dropped_)
          .add("flushed_partial", frames_flushed_)
          .add("overflowed", frames_overflowed_)
          .add("points", uint64_t(last_frame_points_))
          .add("returns", uint64_t(last_frame_returns_))
          .add("packets", uint64_t(last_frame_packets_))
          .add("span_ms", last_frame_span_ms_)
          .add("publish_after_last_point_ms_p50", publish_delay_ms_.percentile(50))
          .add("publish_after_last_point_ms_p95", publish_delay_ms_.percentile(95));
      sensor.add("connected", sensor_connected_ || streaming)
          .add("serial", sensor_sn_)
          .add("ip", sensor_ip_)
          .add("device_type", int(sensor_type_));
      for (const auto& [name, state] : sensor_config_) config.add(name, state);
      error = last_error_;
      push = push_info_;
    }
    sensor.object("configuration", config);
    Json status;
    status.add("schema", "track_fly.lidar_driver_status.v1")
        .add("driver", "track_fly_drivers/mid360_driver (C++)")
        .add("mode", mode_)
        .add("sdk_version", sdk_version_)
        .add("interface", interface_)
        .add("host", host_ip_ + ":" + std::to_string(point_port_) + "/" + std::to_string(imu_port_))
        .add("started", started_.load())
        .add("streaming", streaming)
        .add("last_error", error)
        .object("sensor", sensor)
        .object("clock", clock)
        .object("input", input)
        .object("frames", frames)
        .add("imu_published", imu_published_.load())
        .add("sensor_push_info", push);
    std_msgs::msg::String msg;
    msg.data = status.str();
    status_pub_->publish(msg);
  }

  // Parameters.
  std::string mode_, config_path_, host_ip_, interface_, frame_id_, imu_frame_id_, point_type_, scan_pattern_;
  std::string sdk_version_;
  int point_port_ = 0, imu_port_ = 0, cmd_port_ = 0, push_port_ = 0, receive_buffer_ = 0;
  int clock_policy_ = 0;
  bool publish_imu_ = true, configure_sensor_ = true, enable_imu_ = true, sdk_console_log_ = false;
  int64_t period_ns_ = 100'000'000;

  // Packet path (mutex_).
  std::mutex mutex_;
  ClockMapper mapper_;
  FrameAssembler assembler_;
  SequenceCounter point_sequence_, imu_sequence_;
  RateMeter packet_rate_, point_rate_, imu_rate_;
  SampleWindow residual_ms_{4000};
  uint64_t rejected_ = 0, clock_resets_ = 0;
  std::string last_rejection_, clock_source_ = "none yet";
  uint8_t time_type_ = 0;
  int64_t last_packet_ns_ = 0;

  // Publisher thread (queue_mutex_) and its statistics (stats_mutex_).
  std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  std::deque<Frame> queue_;
  std::thread publisher_;
  std::mutex stats_mutex_;
  uint64_t frames_published_ = 0, frames_dropped_ = 0, frames_flushed_ = 0, frames_overflowed_ = 0;
  RateMeter cloud_rate_;
  SampleWindow publish_delay_ms_{200};
  std::size_t last_frame_points_ = 0, last_frame_returns_ = 0, last_frame_packets_ = 0;
  double last_frame_span_ms_ = 0.;
  std::string last_error_, push_info_, sensor_sn_, sensor_ip_;
  uint8_t sensor_type_ = 0;
  bool sensor_connected_ = false;
  std::map<std::string, std::string> sensor_config_;
  std::atomic<uint64_t> imu_published_{0};

  // Inputs.
  std::atomic<bool> stopping_{false}, started_{false};
  bool sdk_running_ = false;
  std::vector<int> sockets_;
  std::vector<std::thread> receivers_;

  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr imu_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::TimerBase::SharedPtr flush_timer_, status_timer_, start_timer_;
};

}  // namespace track_fly_drivers

RCLCPP_COMPONENTS_REGISTER_NODE(track_fly_drivers::Mid360Driver)
