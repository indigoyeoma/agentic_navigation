// Native Intel RealSense D435i driver for Track Fly, in C++ on librealsense2.
//
// Outputs (the same topics, encodings, frame and status schema as track_fly/ros_realsense.py, so the
// detector, ranging and dashboard read either):
//   <camera_ns>/color/image_raw                   sensor_msgs/Image rgb8
//   <camera_ns>/color/camera_info                 sensor_msgs/CameraInfo (plumb_bob, zero distortion, as the Python node)
//   <camera_ns>/aligned_depth_to_color/image_raw  sensor_msgs/Image 16UC1 millimetres (depth:=true)
//   status_topic                                  std_msgs/String JSON track_fly.camera_status.v1 (+ native fields)
//
// What the native driver controls that the Python node and realsense2_camera leave to defaults:
//   * latency: frames are delivered by librealsense's callback into a queue of one (the newest frame
//     wins) and published at once; the device's internal frame queue is set to frames_queue_size;
//   * time: global_time_enabled gives host-synchronised hardware timestamps; stamp_point:=mid_exposure
//     moves the stamp to the middle of the exposure from the frame metadata (the time the pose should
//     be looked up at), frame (default) keeps the frame timestamp the other drivers use;
//   * exposure: auto_exposure_priority:=false (default) keeps the frame rate fixed in dim light
//     instead of letting the camera lengthen exposures and drop to a lower rate; exposure, gain, white
//     balance, backlight compensation, power-line frequency, emitter and laser power are parameters
//     and can be changed while it runs (ros2 param set), each checked against the device's range;
//   * accounting: frames lost between the device and this node are counted from the hardware frame
//     counter; capture-to-callback and capture-to-publish latency are measured per frame.
// A camera that drops off USB is re-opened without restarting the node.
//
// Read-only with respect to the vehicle: publishes camera data and status only, and refuses topics
// that contain "mavros".
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include <librealsense2/rs.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/string.hpp>

#include "track_fly_drivers/status.hpp"

namespace track_fly_drivers {
namespace {

int64_t realtime_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::system_clock::now().time_since_epoch()).count();
}

struct OptionSpec {
  const char* parameter;
  rs2_option option;
  bool depth_sensor;   // false: the RGB sensor
};

// Order matters: an automatic mode is applied before the manual value it would override.
const OptionSpec kOptions[] = {
    {"auto_exposure", RS2_OPTION_ENABLE_AUTO_EXPOSURE, false},
    {"auto_exposure_priority", RS2_OPTION_AUTO_EXPOSURE_PRIORITY, false},
    {"exposure", RS2_OPTION_EXPOSURE, false},
    {"gain", RS2_OPTION_GAIN, false},
    {"auto_white_balance", RS2_OPTION_ENABLE_AUTO_WHITE_BALANCE, false},
    {"white_balance", RS2_OPTION_WHITE_BALANCE, false},
    {"backlight_compensation", RS2_OPTION_BACKLIGHT_COMPENSATION, false},
    {"power_line_frequency", RS2_OPTION_POWER_LINE_FREQUENCY, false},
    {"emitter_enabled", RS2_OPTION_EMITTER_ENABLED, true},
    {"laser_power", RS2_OPTION_LASER_POWER, true},
};

std::optional<double> as_number(const rclcpp::ParameterValue& value) {
  switch (value.get_type()) {
    case rclcpp::ParameterType::PARAMETER_DOUBLE: return value.get<double>();
    case rclcpp::ParameterType::PARAMETER_INTEGER: return double(value.get<int64_t>());
    case rclcpp::ParameterType::PARAMETER_BOOL: return value.get<bool>() ? 1. : 0.;
    default: return std::nullopt;
  }
}

}  // namespace

class RealSenseDriver : public rclcpp::Node {
 public:
  explicit RealSenseDriver(const rclcpp::NodeOptions& options) : rclcpp::Node("track_fly_realsense", options) {
    serial_ = declare_parameter<std::string>("serial", "");
    width_ = declare_parameter<int>("width", 640);
    height_ = declare_parameter<int>("height", 480);
    fps_ = declare_parameter<int>("fps", 30);
    depth_ = declare_parameter<bool>("depth", false);
    const auto ns = declare_parameter<std::string>("camera_ns", "/camera/camera");
    frame_id_ = declare_parameter<std::string>("frame_id", "camera_color_optical_frame");
    const auto status_topic = declare_parameter<std::string>("status_topic", "/track_fly/camera/status");
    queue_size_ = declare_parameter<int>("frames_queue_size", 2);
    global_time_ = declare_parameter<bool>("global_time", true);
    stamp_point_ = declare_parameter<std::string>("stamp_point", "frame");
    retry_s_ = declare_parameter<double>("retry_s", 2.);
    // Camera options: -1 leaves the device's own setting. Booleans as 0/1.
    // Dynamically typed, so `ros2 param set ... exposure 100` (an integer) and true/false are accepted.
    for (const auto& spec : kOptions) {
      const double initial = std::string(spec.parameter) == "auto_exposure_priority" ? 0. : -1.;
      rcl_interfaces::msg::ParameterDescriptor descriptor;
      descriptor.dynamic_typing = true;
      descriptor.description = "RealSense option; -1 leaves the device's setting";
      const auto value = declare_parameter(spec.parameter, rclcpp::ParameterValue(initial), descriptor);
      const auto number = as_number(value);
      if (!number) throw std::invalid_argument(std::string(spec.parameter) + " must be a number");
      option_values_[spec.parameter] = *number;
    }

    if (width_ < 160 || width_ > 1920 || height_ < 120 || height_ > 1080 || fps_ < 6 || fps_ > 90)
      throw std::invalid_argument("unsupported RealSense stream profile");
    if (stamp_point_ != "frame" && stamp_point_ != "mid_exposure")
      throw std::invalid_argument("stamp_point must be frame or mid_exposure");
    if (ns.empty() || ns.front() != '/' || frame_id_.empty())
      throw std::invalid_argument("camera_ns must be absolute and frame_id non-empty");
    const std::string base = ns.back() == '/' ? ns.substr(0, ns.size() - 1) : ns;
    const std::string topics[] = {base + "/color/image_raw", base + "/color/camera_info",
                                  base + "/aligned_depth_to_color/image_raw", status_topic};
    for (const auto& topic : topics) {
      if (!topic_is_allowed(topic))
        throw std::invalid_argument("refusing topic '" + topic + "': the driver never publishes under mavros");
    }
    const auto qos = rclcpp::SensorDataQoS();   // as the Python node: best effort, keep last
    rgb_pub_ = create_publisher<sensor_msgs::msg::Image>(topics[0], qos);
    info_pub_ = create_publisher<sensor_msgs::msg::CameraInfo>(topics[1], qos);
    if (depth_) depth_pub_ = create_publisher<sensor_msgs::msg::Image>(topics[2], qos);
    status_pub_ = create_publisher<std_msgs::msg::String>(topics[3], 5);

    parameter_handle_ = add_on_set_parameters_callback(
        [this](const std::vector<rclcpp::Parameter>& changed) { return on_parameters(changed); });
    worker_ = std::thread([this] { run(); });
    status_timer_ = create_wall_timer(std::chrono::seconds(1), [this] { publish_status(); });
    RCLCPP_INFO(get_logger(), "RealSense driver: %dx%d at %d Hz%s -> %s", width_, height_, fps_,
                depth_ ? " with aligned depth" : "", topics[0].c_str());
  }

  ~RealSenseDriver() override {
    stopping_ = true;
    if (worker_.joinable()) worker_.join();
  }

 private:
  // ---- device life cycle (worker thread) -----------------------------------------------------------
  void run() {
    while (!stopping_) {
      try {
        open();
      } catch (const std::exception& error) {
        std::string message = error.what();
        if (message.find("busy") != std::string::npos || message.find("power state") != std::string::npos ||
            message.find("Resource") != std::string::npos) {
          message += " (the camera is open in another program, e.g. the console's realsense2_camera)";
        }
        set_error(message);
        close_device();
        wait(retry_s_);
        continue;
      }
      stream();            // returns when the device stops delivering or the node stops
      close_device();
      if (!stopping_) {
        ++restarts_;
        wait(retry_s_);
      }
    }
    close_device();
  }

  void wait(double seconds) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    while (!stopping_ && std::chrono::steady_clock::now() < until)
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }

  void open() {
    rs2::device_list devices = context_.query_devices();
    if (devices.size() == 0) throw std::runtime_error("no RealSense device connected");
    rs2::device device;
    bool found = false;
    for (auto&& candidate : devices) {
      if (serial_.empty() || serial_ == candidate.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER)) {
        device = candidate;
        found = true;
        break;
      }
    }
    if (!found) throw std::runtime_error("RealSense " + serial_ + " not connected");
    const std::string serial = device.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER);
    {
      std::lock_guard<std::mutex> lock(stats_mutex_);
      device_name_ = device.get_info(RS2_CAMERA_INFO_NAME);
      device_serial_ = serial;
      device_firmware_ = device.get_info(RS2_CAMERA_INFO_FIRMWARE_VERSION);
      usb_type_ = device.supports(RS2_CAMERA_INFO_USB_TYPE_DESCRIPTOR)
                      ? device.get_info(RS2_CAMERA_INFO_USB_TYPE_DESCRIPTOR) : "";
    }
    for (auto&& sensor : device.query_sensors()) {
      if (global_time_ && sensor.supports(RS2_OPTION_GLOBAL_TIME_ENABLED))
        sensor.set_option(RS2_OPTION_GLOBAL_TIME_ENABLED, 1.f);
      if (queue_size_ > 0 && sensor.supports(RS2_OPTION_FRAMES_QUEUE_SIZE))
        sensor.set_option(RS2_OPTION_FRAMES_QUEUE_SIZE, float(queue_size_));
    }
    color_sensor_ = device.first<rs2::color_sensor>();
    if (depth_) depth_sensor_ = device.first<rs2::depth_sensor>();
    apply_all_options();

    rs2::config config;
    config.enable_device(serial);
    config.enable_stream(RS2_STREAM_COLOR, width_, height_, RS2_FORMAT_RGB8, fps_);
    if (depth_) config.enable_stream(RS2_STREAM_DEPTH, width_, height_, RS2_FORMAT_Z16, fps_);
    pipeline_ = rs2::pipeline(context_);
    // Callback mode: librealsense hands every frame (or synchronised frameset) to us as soon as it is
    // complete; the newest replaces an unprocessed one.
    rs2::pipeline_profile profile = pipeline_->start(config, [this](rs2::frame frame) {
      const int64_t arrival = realtime_ns();
      {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        if (pending_) ++replaced_;
        pending_ = frame;
        pending_arrival_ns_ = arrival;
      }
      frame_cv_.notify_one();
    });
    auto intrinsics = profile.get_stream(RS2_STREAM_COLOR).as<rs2::video_stream_profile>().get_intrinsics();
    intrinsics_ = intrinsics;
    depth_scale_mm_ = depth_ ? depth_sensor_->get_depth_scale() * 1000. : 1.;
    if (depth_) align_.emplace(RS2_STREAM_COLOR);
    clear_error();
    RCLCPP_INFO(get_logger(), "%s %s (firmware %s, USB %s) streaming", device_name_.c_str(), serial.c_str(),
                device_firmware_.c_str(), usb_type_.c_str());
  }

  void close_device() {
    if (pipeline_) {
      try { pipeline_->stop(); } catch (...) {}
      pipeline_.reset();
    }
    {
      std::lock_guard<std::mutex> lock(frame_mutex_);
      pending_ = rs2::frame();
    }
    std::lock_guard<std::mutex> lock(option_mutex_);
    color_sensor_.reset();
    depth_sensor_.reset();
    align_.reset();
  }

  // Publish frames until none arrive for 2 s (unplugged, firmware hang) or the node stops.
  void stream() {
    auto last_frame = std::chrono::steady_clock::now();
    while (!stopping_) {
      rs2::frame frame;
      int64_t arrival = 0;
      {
        std::unique_lock<std::mutex> lock(frame_mutex_);
        frame_cv_.wait_for(lock, std::chrono::milliseconds(200), [this] { return bool(pending_); });
        if (pending_) {
          frame = pending_;
          pending_ = rs2::frame();
          arrival = pending_arrival_ns_;
        }
      }
      if (!frame) {
        if (std::chrono::steady_clock::now() - last_frame > std::chrono::seconds(2)) {
          set_error("no frames for 2 s: re-opening the camera");
          return;
        }
        continue;
      }
      last_frame = std::chrono::steady_clock::now();
      try {
        publish(frame, arrival);
      } catch (const std::exception& error) {
        set_error(std::string("frame dropped: ") + error.what());
      }
    }
  }

  // ---- one frame -------------------------------------------------------------------------------------
  void publish(rs2::frame frame, int64_t arrival_ns) {
    rs2::video_frame color = frame.as<rs2::video_frame>();
    rs2::depth_frame depth = rs2::frame().as<rs2::depth_frame>();
    if (auto set = frame.as<rs2::frameset>()) {
      if (align_) set = align_->process(set);
      color = set.get_color_frame();
      if (depth_) depth = set.get_depth_frame();
    }
    if (!color || color.get_profile().stream_type() != RS2_STREAM_COLOR) return;

    // Capture time: the device's host-synchronised stamp when it is plausible, else the arrival.
    const auto domain = color.get_frame_timestamp_domain();
    const double device_ms = color.get_timestamp();
    int64_t stamp_ns = static_cast<int64_t>(std::llround(device_ms * 1e6));
    std::string source = "device";
    double mid_offset_ms = std::nan("");
    if (color.supports_frame_metadata(RS2_FRAME_METADATA_FRAME_TIMESTAMP) &&
        color.supports_frame_metadata(RS2_FRAME_METADATA_SENSOR_TIMESTAMP)) {
      // Both in device microseconds: how long before the frame timestamp the exposure's middle was.
      mid_offset_ms = double(color.get_frame_metadata(RS2_FRAME_METADATA_FRAME_TIMESTAMP) -
                             color.get_frame_metadata(RS2_FRAME_METADATA_SENSOR_TIMESTAMP)) * 1e-3;
      if (stamp_point_ == "mid_exposure" && mid_offset_ms >= 0. && mid_offset_ms < 200.) {
        stamp_ns -= static_cast<int64_t>(std::llround(mid_offset_ms * 1e6));
        source = "device (mid-exposure)";
      }
    }
    const double lag_s = double(arrival_ns - stamp_ns) * 1e-9;
    const bool host_domain = domain == RS2_TIMESTAMP_DOMAIN_GLOBAL_TIME || domain == RS2_TIMESTAMP_DOMAIN_SYSTEM_TIME;
    if (!host_domain || lag_s < -.02 || lag_s > .5) {
      stamp_ns = arrival_ns;
      source = "arrival";
    }
    const rclcpp::Time stamp(stamp_ns);

    auto image = std::make_unique<sensor_msgs::msg::Image>();
    image->header.stamp = stamp;
    image->header.frame_id = frame_id_;
    image->height = static_cast<uint32_t>(color.get_height());
    image->width = static_cast<uint32_t>(color.get_width());
    image->encoding = "rgb8";
    image->is_bigendian = 0;
    image->step = image->width * 3;
    image->data.resize(std::size_t(image->step) * image->height);
    const auto* pixels = static_cast<const uint8_t*>(color.get_data());
    const int stride = color.get_stride_in_bytes();
    if (stride == int(image->step)) {
      std::memcpy(image->data.data(), pixels, image->data.size());
    } else {
      for (uint32_t row = 0; row < image->height; ++row)
        std::memcpy(image->data.data() + std::size_t(row) * image->step, pixels + std::size_t(row) * stride, image->step);
    }

    auto info = std::make_unique<sensor_msgs::msg::CameraInfo>();
    info->header = image->header;
    info->width = image->width;
    info->height = image->height;
    info->distortion_model = "plumb_bob";
    info->d = {0., 0., 0., 0., 0.};          // the colour stream is published rectified (as the Python node)
    const auto& k = intrinsics_;
    info->k = {k.fx, 0., k.ppx, 0., k.fy, k.ppy, 0., 0., 1.};
    info->r = {1., 0., 0., 0., 1., 0., 0., 0., 1.};
    info->p = {k.fx, 0., k.ppx, 0., 0., k.fy, k.ppy, 0., 0., 0., 1., 0.};

    std::unique_ptr<sensor_msgs::msg::Image> depth_image;
    if (depth_ && depth) {
      depth_image = std::make_unique<sensor_msgs::msg::Image>();
      depth_image->header = image->header;
      depth_image->height = static_cast<uint32_t>(depth.get_height());
      depth_image->width = static_cast<uint32_t>(depth.get_width());
      depth_image->encoding = "16UC1";
      depth_image->is_bigendian = 0;
      depth_image->step = depth_image->width * 2;
      const std::size_t count = std::size_t(depth_image->width) * depth_image->height;
      depth_image->data.resize(count * 2);
      const auto* raw = static_cast<const uint16_t*>(depth.get_data());
      auto* out = reinterpret_cast<uint16_t*>(depth_image->data.data());
      if (std::abs(depth_scale_mm_ - 1.) < 1e-6) {
        std::memcpy(out, raw, count * 2);
      } else {
        for (std::size_t i = 0; i < count; ++i)
          out[i] = static_cast<uint16_t>(std::min(65535., std::round(raw[i] * depth_scale_mm_)));
      }
    }

    rgb_pub_->publish(std::move(image));
    info_pub_->publish(std::move(info));
    if (depth_image) depth_pub_->publish(std::move(depth_image));
    const int64_t published = realtime_ns();

    std::lock_guard<std::mutex> lock(stats_mutex_);
    ++frames_;
    depth_frames_ += depth_image ? 1 : 0;
    rate_.tick(published);
    capture_to_callback_ms_.add(double(arrival_ns - stamp_ns) * 1e-6);
    capture_to_publish_ms_.add(double(published - stamp_ns) * 1e-6);
    stamp_source_ = source;
    domain_ = rs2_timestamp_domain_to_string(domain);
    last_stamp_ns_ = stamp_ns;
    last_publish_ns_ = published;
    if (std::isfinite(mid_offset_ms)) mid_exposure_offset_ms_ = mid_offset_ms;
    if (color.supports_frame_metadata(RS2_FRAME_METADATA_FRAME_COUNTER)) {
      const auto counter = color.get_frame_metadata(RS2_FRAME_METADATA_FRAME_COUNTER);
      if (last_counter_ >= 0 && counter > last_counter_ + 1 && counter - last_counter_ < 10000)
        counter_gaps_ += uint64_t(counter - last_counter_ - 1);
      last_counter_ = counter;
    }
    exposure_us_ = color.supports_frame_metadata(RS2_FRAME_METADATA_ACTUAL_EXPOSURE)
                       ? std::optional<double>(double(color.get_frame_metadata(RS2_FRAME_METADATA_ACTUAL_EXPOSURE)))
                       : std::nullopt;
    gain_ = color.supports_frame_metadata(RS2_FRAME_METADATA_GAIN_LEVEL)
                ? std::optional<double>(double(color.get_frame_metadata(RS2_FRAME_METADATA_GAIN_LEVEL)))
                : std::nullopt;
  }

  // ---- camera options --------------------------------------------------------------------------------
  std::optional<rs2::sensor> sensor_for(const OptionSpec& spec) {
    if (spec.depth_sensor) {
      if (depth_sensor_) return rs2::sensor(*depth_sensor_);
      return std::nullopt;
    }
    if (color_sensor_) return rs2::sensor(*color_sensor_);
    return std::nullopt;
  }

  // Apply one option; returns "" or why it was not applied.
  std::string apply_option(const OptionSpec& spec, double value) {
    if (value < 0.) return "";                      // leave the device's setting
    auto sensor = sensor_for(spec);
    if (!sensor) return "";                         // not open yet: applied when it opens
    if (!sensor->supports(spec.option)) return std::string(spec.parameter) + " is not supported by this camera";
    const rs2::option_range range = sensor->get_option_range(spec.option);
    if (value < range.min || value > range.max)
      return std::string(spec.parameter) + " must be within " + std::to_string(range.min) + ".." +
             std::to_string(range.max);
    try {
      sensor->set_option(spec.option, float(value));
    } catch (const std::exception& error) {
      return std::string(spec.parameter) + ": " + error.what();
    }
    return "";
  }

  void apply_all_options() {
    std::lock_guard<std::mutex> lock(option_mutex_);
    for (const auto& spec : kOptions) {
      const std::string problem = apply_option(spec, option_values_[spec.parameter]);
      option_errors_[spec.parameter] = problem;
      if (!problem.empty()) RCLCPP_WARN(get_logger(), "%s", problem.c_str());
    }
  }

  rcl_interfaces::msg::SetParametersResult on_parameters(const std::vector<rclcpp::Parameter>& changed) {
    rcl_interfaces::msg::SetParametersResult result;
    result.successful = true;
    std::lock_guard<std::mutex> lock(option_mutex_);
    for (const auto& parameter : changed) {
      for (const auto& spec : kOptions) {
        if (parameter.get_name() != spec.parameter) continue;
        const auto number = as_number(parameter.get_parameter_value());
        if (!number) {
          result.successful = false;
          result.reason = std::string(spec.parameter) + " must be a number";
          return result;
        }
        const double value = *number;
        const std::string problem = apply_option(spec, value);
        if (!problem.empty()) { result.successful = false; result.reason = problem; return result; }
        option_values_[spec.parameter] = value;
        option_errors_[spec.parameter].clear();
      }
    }
    return result;
  }

  // ---- status -----------------------------------------------------------------------------------------
  void set_error(const std::string& error) {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    if (error != last_error_) RCLCPP_WARN(get_logger(), "%s", error.c_str());
    last_error_ = error;
  }
  void clear_error() {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    last_error_.clear();
  }

  void publish_status() {
    const int64_t now = realtime_ns();
    Json status, device, latency, options, current;
    {
      std::lock_guard<std::mutex> lock(option_mutex_);
      for (const auto& spec : kOptions) {
        Json item;
        item.add("requested", option_values_[spec.parameter]);
        auto sensor = sensor_for(spec);
        if (sensor && sensor->supports(spec.option)) {
          try { item.add("value", double(sensor->get_option(spec.option))); } catch (...) { item.null("value"); }
        } else {
          item.null("value");
        }
        item.add("error", option_errors_[spec.parameter]);
        options.object(spec.parameter, item);
      }
    }
    std::lock_guard<std::mutex> lock(stats_mutex_);
    const bool streaming = last_publish_ns_ > 0 && now - last_publish_ns_ < 1'000'000'000LL;
    device.add("name", device_name_).add("serial", device_serial_).add("firmware", device_firmware_)
        .add("usb", usb_type_);
    latency.add("capture_to_callback_ms_p50", capture_to_callback_ms_.percentile(50))
        .add("capture_to_callback_ms_p95", capture_to_callback_ms_.percentile(95))
        .add("capture_to_publish_ms_p50", capture_to_publish_ms_.percentile(50))
        .add("capture_to_publish_ms_p95", capture_to_publish_ms_.percentile(95))
        .add("capture_to_publish_ms_max", capture_to_publish_ms_.percentile(100));
    current.add("exposure_us", exposure_us_).add("gain", gain_)
        .add("mid_exposure_before_stamp_ms", mid_exposure_offset_ms_);
    status.add("schema", "track_fly.camera_status.v1")
        .add("source", "realsense")
        .add("driver", "track_fly_drivers/realsense_driver (C++)")
        .add("streaming", streaming);
    if (last_publish_ns_ > 0) status.add("age_s", double(now - last_publish_ns_) * 1e-9);
    else status.null("age_s");
    status.add("frames", frames_)
        .add("depth_frames", depth_frames_)
        .add("rate_hz", rate_.rate(now))
        .add("stamp_source", stamp_source_)
        .add("timestamp_domain", domain_)
        .add("calibrated", true)
        .add("dropped_reads", replaced_.load())
        .add("frames_lost_by_counter", counter_gaps_)
        .add("restarts", restarts_.load())
        .add("last_error", last_error_)
        .object("device", device)
        .object("latency", latency)
        .object("camera", current)
        .object("options", options);
    std_msgs::msg::String msg;
    msg.data = status.str();
    status_pub_->publish(msg);
  }

  // Parameters.
  std::string serial_, frame_id_, stamp_point_;
  int width_ = 640, height_ = 480, fps_ = 30, queue_size_ = 2;
  bool depth_ = false, global_time_ = true;
  double retry_s_ = 2.;

  // Device (worker thread; options also from the parameter callback under option_mutex_).
  rs2::context context_;
  std::optional<rs2::pipeline> pipeline_;
  std::optional<rs2::color_sensor> color_sensor_;
  std::optional<rs2::depth_sensor> depth_sensor_;
  std::optional<rs2::align> align_;
  rs2_intrinsics intrinsics_{};
  double depth_scale_mm_ = 1.;
  std::mutex option_mutex_;
  std::map<std::string, double> option_values_;
  std::map<std::string, std::string> option_errors_;

  // Hand-over from librealsense's callback.
  std::mutex frame_mutex_;
  std::condition_variable frame_cv_;
  rs2::frame pending_;
  int64_t pending_arrival_ns_ = 0;
  std::atomic<uint64_t> replaced_{0};

  // Statistics.
  std::mutex stats_mutex_;
  uint64_t frames_ = 0, depth_frames_ = 0, counter_gaps_ = 0;
  long long last_counter_ = -1;
  std::atomic<uint64_t> restarts_{0};
  RateMeter rate_;
  SampleWindow capture_to_callback_ms_{300}, capture_to_publish_ms_{300};
  std::string stamp_source_, domain_, last_error_, device_name_, device_serial_, device_firmware_, usb_type_;
  int64_t last_stamp_ns_ = 0, last_publish_ns_ = 0;
  std::optional<double> exposure_us_, gain_, mid_exposure_offset_ms_;

  std::atomic<bool> stopping_{false};
  std::thread worker_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr rgb_pub_, depth_pub_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr info_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::TimerBase::SharedPtr status_timer_;
  OnSetParametersCallbackHandle::SharedPtr parameter_handle_;
};

}  // namespace track_fly_drivers

RCLCPP_COMPONENTS_REGISTER_NODE(track_fly_drivers::RealSenseDriver)
