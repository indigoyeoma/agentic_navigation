#pragma once
#include "super_visibility_cost.hpp"
#include <cstdint>
#include <limits>

namespace track_fly_visibility {
// Wire format v1, simulation only: version, target sec/nsec, map sec/nsec,
// target xyz, velocity xyz, world-from-lidar camera offset xyz, obstacle count,
// truncated flag, then count xyz triples. No payload field authorizes motion.
inline bool decodeSnapshot(const std::vector<double>& d, int64_t now_ns,
                           Snapshot& result, bool& truncated) {
    result = Snapshot{}; truncated = false;
    if (d.size() < 16 || d.size() > 16+128*3 || d[0] != 1. || now_ns <= 0) return false;
    for (double x : d) if (!std::isfinite(x)) return false;
    auto stamp = [](double sec, double ns, int64_t& out) {
        if (sec < 0 || sec > 2147483647. || std::floor(sec) != sec ||
            ns < 0 || ns >= 1e9 || std::floor(ns) != ns) return false;
        out = static_cast<int64_t>(sec)*1000000000LL+static_cast<int64_t>(ns);
        return out > 0;
    };
    int64_t target_ns, map_ns;
    if (!stamp(d[1],d[2],target_ns) || !stamp(d[3],d[4],map_ns) ||
        target_ns > now_ns || now_ns-target_ns > 500000000LL ||
        map_ns > now_ns || now_ns-map_ns > 500000000LL ||
        d[14] < 0 || d[14] > 128 || std::floor(d[14]) != d[14] ||
        (d[15] != 0. && d[15] != 1.)) return false;
    auto count=static_cast<std::size_t>(d[14]);
    if (d.size() != 16+3*count) return false;
    double speed_sq=0., offset_sq=0.;
    for (int i=0;i<3;++i) {
        if (std::abs(d[5+i]) > 10000.) return false;
        result.target[i]=d[5+i]; result.velocity[i]=d[8+i];
        result.camera_offset_world[i]=d[11+i];
        speed_sq += d[8+i]*d[8+i]; offset_sq += d[11+i]*d[11+i];
    }
    if (speed_sq > .25 || offset_sq > .25) { result=Snapshot{}; return false; }
    result.obstacles.reserve(count);
    for (std::size_t i=0;i<count;++i) {
        Vec3 p{d[16+3*i],d[17+3*i],d[18+3*i]};
        for (double v : p) if (std::abs(v) > 10000.) { result=Snapshot{}; return false; }
        // This is a soft-cost-only target-surface assumption, not segmentation:
        // real obstacles close to the selected belief may also be omitted.
        const double dx=p[0]-result.target[0], dy=p[1]-result.target[1];
        if (dx*dx+dy*dy <= .4*.4) { ++result.terminal_points_omitted; continue; }
        result.obstacles.push_back(p);
    }
    result.target_stamp_s = d[1]+d[2]*1e-9;
    result.map_stamp_s = d[3]+d[4]*1e-9;
    result.registered_world = true; result.enabled = true;
    result.sigma=.3; result.weight=10000.; result.prediction_horizon_s=1.25;
    truncated = d[15] == 1.;
    return true;
}
} // namespace track_fly_visibility
