// Actual ROG probabilistic mapping + ROS input contract; no ROS runtime.
#include <rog_map/prob_map.h>
#include <rog_map_ros/track_fly_free_ray_input.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

static void require(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}

class TestMap : public rog_map::ProbMap {
 public:
    explicit TestMap(const char *path) {
        cfg_ = rog_map::Config(path);
        initProbMap();
        setFreeOnlyRays(true);
    }
    void verifyRejectedConfiguration() {
        cfg_.intensity_thresh = 1;
        bool rejected = false;
        try { setFreeOnlyRays(true); } catch (const std::invalid_argument &) { rejected = true; }
        require(rejected, "positive intensity threshold accepted");
        cfg_.intensity_thresh = 0; cfg_.point_filt_num = 2; rejected = false;
        try { setFreeOnlyRays(true); } catch (const std::invalid_argument &) { rejected = true; }
        require(rejected, "point subsampling accepted");
        cfg_.point_filt_num = 1; cfg_.raycasting_en = false; rejected = false;
        try { setFreeOnlyRays(true); } catch (const std::invalid_argument &) { rejected = true; }
        require(rejected, "disabled raycasting accepted");
    }
};

static rog_map::PclPoint point(float x, float y, float z, float intensity) {
    rog_map::PclPoint p; p.x=x; p.y=y; p.z=z; p.intensity=intensity; return p;
}

static sensor_msgs::msg::PointCloud2 cloud_message() {
    sensor_msgs::msg::PointCloud2 msg;
    msg.header.frame_id = "world"; msg.header.stamp.sec = 1;
    msg.width=2; msg.height=1; msg.point_step=16; msg.row_step=32; msg.is_bigendian=false;
    const char *names[] = {"x", "y", "z", "intensity"};
    for (int i=0; i<4; ++i) {
        sensor_msgs::msg::PointField f; f.name=names[i]; f.offset=4*i;
        f.count=1; f.datatype=sensor_msgs::msg::PointField::FLOAT32; msg.fields.push_back(f);
    }
    const float values[8] = {2.f,0.f,1.5f,0.f,4.f,0.f,1.5f,-1.f};
    msg.data.resize(sizeof(values)); std::memcpy(msg.data.data(), values, sizeof(values));
    return msg;
}

int main(int argc, char **argv) {
    require(argc == 2, "expected test map configuration");
    auto valid=cloud_message();
    require(track_fly_rog::validFreeRayCloud(valid), "valid XYZI cloud rejected");
    auto bad=valid; bad.fields[3].datatype=sensor_msgs::msg::PointField::UINT8;
    require(!track_fly_rog::validFreeRayCloud(bad), "non-float intensity accepted");
    bad=valid; bad.fields.pop_back();
    require(!track_fly_rog::validFreeRayCloud(bad), "missing intensity accepted");
    bad=valid; bad.fields[3].offset=0;
    require(!track_fly_rog::validFreeRayCloud(bad), "overlapping fields accepted");
    bad=valid; float other=.5f; std::memcpy(bad.data.data()+12, &other, sizeof(other));
    require(!track_fly_rog::validFreeRayCloud(bad), "unsupported intensity accepted");
    bad=valid; float nan=std::nanf(""); std::memcpy(bad.data.data()+16, &nan, sizeof(nan));
    require(!track_fly_rog::validFreeRayCloud(bad), "nonfinite coordinate accepted");
    bad=valid; bad.data.pop_back();
    require(!track_fly_rog::validFreeRayCloud(bad), "truncated cloud accepted");

    TestMap map(argv[1]);
    const super_utils::Pose origin{super_utils::Vec3f(.05,.05,1.55),
                                  super_utils::Quatf(1.,0.,0.,0.)};
    const super_utils::Vec3f ray_inner(.05,1.05,1.55), ray_end(.05,3.05,1.55), beyond(.05,3.45,1.55);
    const super_utils::Vec3f occupied(2.05,.05,1.55), unrelated(.05,-2.05,1.55);
    rog_map::PointCloud free_only; free_only.push_back(point(.05f,3.05f,1.55f,-1.f));
    for (int i=0;i<40;++i) map.updateProbMap(free_only,origin);
    require(!map.isOccupied(ray_end), "free-only endpoint created phantom occupancy");
    require(map.isKnownFree(ray_inner), "verified free ray did not clear observed interior");
    require(map.isUnknown(beyond), "space beyond the measured endpoint was carved");
    require(map.isUnknown(unrelated), "unobserved space changed to free");

    rog_map::PointCloud hit; hit.push_back(point(2.05f,.05f,1.55f,0.f));
    for (int i=0;i<4;++i) map.updateProbMap(hit,origin);
    require(map.isOccupied(occupied), "real hit did not create occupied cell");
    rog_map::PointCloud clear; clear.push_back(point(4.05f,.05f,1.55f,-1.f));
    for (int i=0;i<160;++i) map.updateProbMap(clear,origin);
    require(map.isKnownFree(occupied), "repeated verified misses did not clear prior hit");

    rog_map::PointCloud mixed=clear; mixed.push_back(point(2.05f,.05f,1.55f,0.f));
    for (int i=0;i<160;++i) map.updateProbMap(mixed,origin);
    require(map.isOccupied(occupied), "concurrent hit failed precedence over miss");
    require(map.isUnknown(unrelated), "unobserved space changed after other rays");

    // Invalid points reject the whole direct map transaction: the valid -1
    // point preceding the invalid flag must not carve free space on its own.
    rog_map::PointCloud invalid;
    invalid.push_back(point(.05f,-3.05f,1.55f,-1.f));
    invalid.push_back(point(1.f,-1.f,1.55f,.5f));
    for (int i=0;i<100;++i) map.updateProbMap(invalid,origin);
    require(map.isUnknown(unrelated), "invalid point allowed partial free carving");
    invalid[1].intensity=0.f; invalid[1].x=std::nanf("");
    for (int i=0;i<100;++i) map.updateProbMap(invalid,origin);
    require(map.isUnknown(unrelated), "nonfinite point allowed partial free carving");

    // The disabled mode retains upstream semantics: negative intensity is not
    // a free-only sentinel and remains an occupied hit when not filtered.
    map.setFreeOnlyRays(false);
    const super_utils::Vec3f legacy_point(-2.05,.05,1.55);
    rog_map::PointCloud legacy;
    legacy.push_back(point(-2.05f,.05f,1.55f,-1.f));
    map.updateProbMap(legacy,origin);
    require(map.isOccupied(legacy_point), "disabled mode changed upstream hit semantics");
    map.verifyRejectedConfiguration();
    std::cout << "ROG free-only map, hit priority and ROS validation passed\n";
}
