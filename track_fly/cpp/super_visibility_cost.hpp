#pragma once
// Bounded smooth sampled line-of-sight surrogate. No collision, visibility,
// camera FOV or physical-flight certification is implied by a finite cost.
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace track_fly_visibility {
using Vec3 = std::array<double, 3>;
struct Result { double cost; Vec3 position_gradient; double time_gradient; };
struct Snapshot {
    bool enabled{false};
    bool registered_world{false};
    Vec3 target{}, velocity{}, camera_offset_world{};
    std::vector<Vec3> obstacles;
    std::size_t terminal_points_omitted{0};
    double target_stamp_s{0.}, map_stamp_s{0.}, trajectory_start_s{0.};
    double sigma{.3}, weight{0.}, prediction_horizon_s{1.25};
};

// All points share one explicitly registered frame. Target q(t) is supplied
// at the beginning of this one optimization, with time relative to that
// snapshot. Obstacles are *observed* map points, never Gazebo ground truth.
// The surrogate is planar: z is not used for obstruction scoring because the
// current source is a single 2-D lidar slice. Eight equally spaced ray nodes
// exclude the final 20% around the person.
// Up to 128 obstacles: at most 1024 Gaussian evaluations per quadrature node.
// Fixed nodes make this differentiable, but may miss intervening occluders.
inline Result evaluate(const Vec3& position, const Vec3& target_at_origin,
                       const Vec3& target_velocity, double target_elapsed,
                       const std::vector<Vec3>& obstacles, double sigma,
                       double weight) {
    Result out{0., {0., 0., 0.}, 0.};
    if (obstacles.size() > 128 || !std::isfinite(target_elapsed) ||
        !std::isfinite(sigma) || sigma < .05 || sigma > 2. ||
        !std::isfinite(weight) || weight < 0. || weight > 10000.)
        return {NAN, {NAN, NAN, NAN}, NAN};
    Vec3 target{};
    for (std::size_t i = 0; i < 3; ++i) {
        if (!std::isfinite(position[i]) || !std::isfinite(target_at_origin[i]) ||
            !std::isfinite(target_velocity[i])) return {NAN, {NAN, NAN, NAN}, NAN};
        target[i] = target_at_origin[i] + target_velocity[i] * target_elapsed;
    }
    const double inv_var = 1. / (sigma*sigma);
    for (const auto& obstacle : obstacles) {
        for (double x : obstacle) if (!std::isfinite(x)) return {NAN, {NAN, NAN, NAN}, NAN};
        for (int j = 1; j <= 8; ++j) {
            const double f = .1*j;
            Vec3 residual{};
            double squared = 0.;
            for (int k = 0; k < 2; ++k) {
                residual[k] = (1.-f)*position[k] + f*target[k] - obstacle[k];
                squared += residual[k]*residual[k];
            }
            const double cost = (weight/8.)*std::exp(-.5*squared*inv_var);
            out.cost += cost;
            for (int k = 0; k < 2; ++k) {
                const double g = -cost*inv_var*residual[k];
                out.position_gradient[k] += (1.-f)*g;
                out.time_gradient += f*g*target_velocity[k];
            }
        }
    }
    return out;
}
}  // namespace track_fly_visibility
