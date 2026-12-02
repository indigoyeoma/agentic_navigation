#pragma once
#include "super_visibility_cost.hpp"
#include <Eigen/Core>

namespace track_fly_visibility {
// Adds the smooth objective and exact coefficient and duration partials.
// `coefficients` stores ascending powers and 8 rows per position piece.
inline void addQuadrature(const Eigen::VectorXd &T,
                          const Eigen::Matrix<double, Eigen::Dynamic, 3> &coefficients,
                          const Snapshot &snapshot, double &cost,
                          Eigen::VectorXd &gradT,
                          Eigen::Matrix<double, Eigen::Dynamic, 3> &gradC) {
    if (!snapshot.enabled) return;
    const int steps = 8;
    double previous = snapshot.trajectory_start_s - snapshot.target_stamp_s;
    for (int i = 0; i < T.size(); ++i) {
        const Eigen::Matrix<double, 8, 3> c = coefficients.block<8, 3>(i * 8, 0);
        for (int j = 0; j <= steps; ++j) {
            const double alpha = double(j) / steps, local = alpha * T(i);
            Eigen::Matrix<double,8,1> beta0, beta1;
            beta0 << 1., local, pow(local,2), pow(local,3), pow(local,4), pow(local,5), pow(local,6), pow(local,7);
            beta1 << 0., 1., 2*local, 3*pow(local,2), 4*pow(local,3), 5*pow(local,4), 6*pow(local,5), 7*pow(local,6);
            const Eigen::Vector3d pos = c.transpose() * beta0;
            const Eigen::Vector3d vel = c.transpose() * beta1;
            const double raw_time = previous + local;
            const double fraction = std::tanh(raw_time / snapshot.prediction_horizon_s);
            const double predicted_time = snapshot.prediction_horizon_s * fraction;
            const Vec3 camera{pos.x()+snapshot.camera_offset_world[0],
                              pos.y()+snapshot.camera_offset_world[1],
                              pos.z()+snapshot.camera_offset_world[2]};
            const auto r = evaluate(camera, snapshot.target, snapshot.velocity,
                                    predicted_time, snapshot.obstacles,
                                    snapshot.sigma, snapshot.weight);
            const Eigen::Vector3d gp(r.position_gradient[0], r.position_gradient[1], r.position_gradient[2]);
            const double gt = r.time_gradient * (1.-fraction*fraction);
            const double node = (j == 0 || j == steps) ? .5 : 1.;
            const double step = T(i) / steps;
            cost += node * step * r.cost;
            gradC.block<8,3>(i*8,0) += beta0 * gp.transpose() * node * step;
            gradT(i) += node * (r.cost / steps + step * alpha * (gp.dot(vel) + gt));
            for (int k = 0; k < i; ++k) gradT(k) += node * step * gt;
        }
        previous += T(i);
    }
}
}  // namespace track_fly_visibility
