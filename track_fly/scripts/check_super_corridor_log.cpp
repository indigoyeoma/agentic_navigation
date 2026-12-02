// Read the pinned SUPER LogOneReplan archive and reproduce its endpoint test.
// Build against the same SUPER headers and dependencies as the recording.
#include <fsm/fsm.h>
#include <cereal/types/vector.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

struct EndpointResult {
    bool inside = false;
    double best_raw = std::numeric_limits<double>::infinity();
    double normalized = std::numeric_limits<double>::quiet_NaN();
    size_t corridor = 0;
    Eigen::Vector4d plane = Eigen::Vector4d::Zero();
};

static EndpointResult inspect(const geometry_utils::PolytopeVec &sfcs, const Eigen::Vector3d &point) {
    EndpointResult result;
    Eigen::Vector4d pt; pt << point, 1.;
    for (size_t i = 0; i < sfcs.size(); ++i) {
        const auto planes = sfcs[i].GetPlanes();
        if (sfcs[i].empty() || planes.rows() == 0 || !planes.allFinite()) continue;
        Eigen::Index worst;
        const double raw = (planes * pt).maxCoeff(&worst);
        if (raw <= .01) result.inside = true; // matches Polytope::PointIsInside
        if (raw < result.best_raw) {
            result.best_raw = raw;
            result.corridor = i;
            result.plane = planes.row(worst).transpose();
            const double n = result.plane.head<3>().norm();
            result.normalized = n > 0 ? raw/n : std::numeric_limits<double>::quiet_NaN();
        }
    }
    return result;
}

// LogOneReplan exposes its exact serialized members through its public
// serialize() method. This read-only visitor avoids modifying SUPER headers.
struct Inspector {
    size_t index;
    bool all;
    bool found = false;

    template <typename... Args> void operator()(Args &...args) {
        auto fields = std::tie(args...);
        const auto &sfcs = std::get<8>(fields);
        const auto &head = std::get<9>(fields).col(0);
        const auto &tail = std::get<10>(fields).col(0);
        if (sfcs.size() <= 2 || !head.allFinite() || !tail.allFinite()) return;
        const auto h = inspect(sfcs, head), t = inspect(sfcs, tail);
        if (h.inside && t.inside) return;
        found = true;
        std::cout << std::setprecision(12) << "entry=" << index << " corridors=" << sfcs.size()
                  << " head=" << head.transpose() << " tail=" << tail.transpose() << '\n';
        auto print = [](const char *name, const EndpointResult &v) {
            std::cout << name << " inside=" << v.inside << " best_corridor=" << v.corridor
                      << " max_raw_residual=" << v.best_raw << " normalized_residual=" << v.normalized
                      << " limiting_plane=" << v.plane.transpose() << '\n';
        };
        print("head", h); print("tail", t);
    }
};

int main(int argc, char **argv) {
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        geometry_utils::PolytopeVec sfcs;
        for (int i = 0; i < 3; ++i) {
            super_utils::MatD4f planes(6, 4);
            planes << 1,0,0,-(i+1.), -1,0,0,double(i),
                      0,1,0,-1, 0,-1,0,-1, 0,0,1,-2, 0,0,-1,1;
            sfcs.emplace_back(planes);
        }
        const auto inside = inspect(sfcs, Eigen::Vector3d(.5, 0, 1.5));
        const auto outside = inspect(sfcs, Eigen::Vector3d(4., 0, 1.5));
        if (!inside.inside || outside.inside || std::abs(outside.best_raw-1.) > 1e-9 ||
            std::abs(outside.normalized-1.) > 1e-9 || outside.corridor != 2) {
            std::cerr << "synthetic endpoint test failed\n"; return 1;
        }
        std::cout << "synthetic endpoint test passed\n"; return 0;
    }
    if (argc < 2 || argc > 4) {
        std::cerr << "usage: check_super_corridor_log LOG.bin [START_INDEX] [--all]\n";
        return 2;
    }
    const size_t start = argc >= 3 && std::string(argv[2]) != "--all" ? std::stoull(argv[2]) : 0;
    const bool all = std::string(argv[argc-1]) == "--all";
    if (!std::ifstream(argv[1], std::ios::binary)) {
        std::cerr << "cannot open input archive\n"; return 2;
    }
    std::vector<super_planner::LogOneReplan> logs;
    try { BinaryFileHandler<decltype(logs)>::load(argv[1], logs); }
    catch (const std::exception &e) { std::cerr << "archive read failed: " << e.what() << '\n'; return 2; }
    std::cout << "entries=" << logs.size() << " (serialized replan_stamp is not initialized; no time is claimed)\n";
    size_t count = 0;
    for (size_t i = start; i < logs.size(); ++i) {
        Inspector inspect_log{i, all};
        logs[i].serialize(inspect_log);
        if (inspect_log.found) { ++count; if (!all) break; }
    }
    std::cout << "endpoint_failures_reported=" << count << '\n';
    return 0;
}
