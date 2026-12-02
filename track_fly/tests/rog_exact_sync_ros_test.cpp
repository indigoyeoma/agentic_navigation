#include "../patches/helpers/rog_exact_sync.hpp"
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <cassert>
#include <iostream>
#include <memory>

int main() {
    using Cloud = sensor_msgs::msg::PointCloud2::ConstSharedPtr;
    using Odom = nav_msgs::msg::Odometry::ConstSharedPtr;
    using Sync = track_fly_rog::ExactSync<Cloud, Odom>;
    using S = track_fly_rog::SyncStatus;
    auto cloud = std::make_shared<sensor_msgs::msg::PointCloud2>();
    cloud->header.frame_id = "world";
    cloud->header.stamp.sec = 1;
    cloud->header.stamp.nanosec = 5000000;
    cloud->width = 1; cloud->height = 1; cloud->point_step = 12; cloud->row_step = 12;
    cloud->data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    for (int i = 0; i < 3; ++i) {
        sensor_msgs::msg::PointField f;
        f.name = i == 0 ? "x" : i == 1 ? "y" : "z";
        f.offset = 4*i; f.count = 1; f.datatype = sensor_msgs::msg::PointField::FLOAT32;
        cloud->fields.push_back(f);
    }
    auto odom = std::make_shared<nav_msgs::msg::Odometry>();
    odom->header = cloud->header; odom->child_frame_id = "lidar";
    odom->pose.pose.position.x = 2.5;
    Sync sync;
    constexpr int64_t stamp = 1005000000;
    assert(sync.pushCloud(stamp, 1000000000, 50, cloud).status == S::queued);
    assert(sync.pushOdom(stamp, 1000000000, 60, odom).status == S::queued);
    auto paired = sync.advance(stamp, 70);
    assert(paired.status == S::paired && paired.pair);
    assert(paired.pair->cloud->header.frame_id == "world");
    assert(paired.pair->odom->child_frame_id == "lidar");
    assert(paired.pair->cloud->data[3] == 4);
    assert(paired.pair->odom->pose.pose.position.x == 2.5);
    assert(paired.pair->cloud_received_ns == 50 && paired.pair->odom_received_ns == 60);
    std::cout << "synthetic ROS cloud/odometry payload pairing passed\n";
}
