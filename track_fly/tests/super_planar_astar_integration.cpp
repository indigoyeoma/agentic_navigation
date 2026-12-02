// Exercise the real ROS2 ROG map and SUPER A* with synthetic observations.
// No simulator, vehicle, or motion publisher is involved.
#include <path_search/astar.h>
#include <ros_interface/ros2/ros2_interface.hpp>
#include <rclcpp/rclcpp.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace path_search;
using namespace super_utils;
static void require(bool ok, const char *reason) { if (!ok) throw std::runtime_error(reason); }
static bool success(RET_CODE r) { return r == REACH_GOAL || r == REACH_HORIZON; }
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    rclcpp::init(argc, argv);
    auto node = std::make_shared<rclcpp::Node>("track_fly_planar_astar_test");
    auto map = std::make_shared<rog_map::ROGMapROS>(node, argv[1]);
    auto ros = std::make_shared<ros_interface::Ros2Interface>(node);
    Astar astar(argv[1], ros, map);
    astar.setFineInfNeighbors(1);
    astar.enablePlanarSlab(1.55, 2.05);
    rog_map::vec_Vec3f path;
    const Vec3f a(-1.45,.05,1.85), b(1.45,.05,1.85);
    auto run = [&](const Vec3f& start, const Vec3f& goal, int flags, double horizon) {
        path.clear(); return astar.pointToPointPathSearch(start,goal,flags,horizon,path,1.);
    };
    int free_flag = ON_PROB_MAP | UNKNOWN_AS_FREE | DONT_USE_INF_NEIGHBOR;
    require(run(a, Vec3f(1.45,.05,1.50), free_flag, 5.) == INIT_ERROR,
            "out-of-band continuous endpoint accepted");
    require(astar.planarSlabRejected(), "missing slab rejection evidence");
    // 0.2m inf-grid center at 1.50 is outside; 0.1m prob-grid center 1.55 is inside.
    Vec3f edge(-1.45,.05,1.55);
    require(run(edge, b, ON_INF_MAP|UNKNOWN_AS_FREE|DONT_USE_INF_NEIGHBOR, 5.) == INIT_ERROR,
            "out-of-band inflated-grid endpoint accepted");
    require(astar.planarSlabRejected(), "coarse grid did not report slab rejection");
    auto rc = run(edge,b,free_flag,5.);
    require(success(rc) && !path.empty(), "fine-grid feasible path rejected");
    for (const auto &p : path) require(p.z() >= 1.55-1e-9 && p.z() <= 2.05+1e-9,
                                       "actual fine-grid route left slab");
    rc = run(a,b,free_flag,.5);
    require(rc == REACH_HORIZON && !path.empty(), "bounded horizon route not returned");
    for (const auto &p : path) require(p.z() >= 1.55-1e-9 && p.z() <= 2.05+1e-9,
                                       "actual horizon path left slab");
    // Untouched probability map is UNKNOWN and must not become known free.
    rc = run(a,b,ON_PROB_MAP|UNKNOWN_AS_OCCUPIED|DONT_USE_INF_NEIGHBOR,5.);
    require(!success(rc), "unknown path was accepted as known free");
    // Insert a real observed occupied voxel into ROG, then verify A* detours
    // around it without leaving the slab. Unknown-as-free is selected only
    // for this synthetic search; the preceding test separately checks that
    // UNKNOWN_AS_OCCUPIED still blocks unobserved space.
    rog_map::PointCloud cloud;
    rog_map::PclPoint hit;
    hit.x=.05f; hit.y=.05f; hit.z=1.85f; hit.intensity=1.f;
    cloud.push_back(hit);
    map->updateProbMap(cloud, std::make_pair(a, Quatf::Identity()));
    require(map->isOccupied(Vec3f(.05,.05,1.85)), "synthetic hit did not occupy ROG cell");
    rc = run(a,b,free_flag,5.);
    require(success(rc) && !path.empty(), "in-band obstacle detour was not found");
    bool detour = false;
    for (const auto &p : path) {
        require(p.z() >= 1.55-1e-9 && p.z() <= 2.05+1e-9,
                "obstacle detour left slab");
        require(!map->isOccupied(p), "route entered an occupied voxel");
        detour |= std::abs(p.y()-.05) > .05 || std::abs(p.z()-1.85) > .05;
    }
    require(detour, "actual search did not avoid synthetic obstacle");
    // Wider user-selected flight band admits the formerly excluded z=1.50,
    // while the actual returned path remains inside the new band.
    astar.enablePlanarSlab(1.15, 3.05);
    rc = run(a, Vec3f(1.45,.05,1.50), free_flag, 5.);
    require(success(rc), "wider user-selected flight band rejected valid endpoint");
    for (const auto &p : path) require(p.z() >= 1.15-1e-9 && p.z() <= 3.05+1e-9,
                                       "wider-band path left slab");
    std::cout << "actual A* planar endpoint, fine/coarse grid, detour, horizon and unknown tests passed\n";
    rclcpp::shutdown();
}
