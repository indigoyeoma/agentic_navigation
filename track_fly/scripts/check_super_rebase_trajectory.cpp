// Synthetic actual SUPER polynomial / generation + measured-rebase contract.
#include <super_core/super_planner.h>
#include <fsm/track_fly_measured_rebase.hpp>
#include <cassert>
#include <cmath>
int main() {
    geometry_utils::Trajectory pos, yaw;
    Eigen::MatrixXd coeff = Eigen::MatrixXd::Zero(3, 8);
    coeff(0, 6) = .98; coeff(0, 7) = 5.35; coeff(1, 7) = 3.38; coeff(2, 7) = 1.94;
    pos.emplace_back(5., coeff);
    super_planner::ExpTraj exp;
    exp.setTrajectory(15., pos, yaw);
    super_planner::CmdTraj cmd;
    cmd.setTrajectory(exp, 15000000000ULL, 15010000000ULL);
    cmd.lock();
    auto p = cmd.posTraj().getPos(1.); // actual curve at source time 16.0 s
    assert(cmd.generation() == 1 && cmd.goalToken() == 15000000000ULL);
    cmd.unlock();
    assert(track_fly_rebase::deviationExceeds(p.x()-5.53, p.y()-3.21, p.z()-1.98, .75));
    track_fly_rebase::State recovery;
    recovery.trigger(16000000000ULL);
    assert(!recovery.ready(16400000000ULL, 15000000000ULL, 16390000000ULL, 0., 16100000000ULL));
    assert(recovery.ready(16400000000ULL, 16200000000ULL, 16390000000ULL, 0., 16100000000ULL));
    cmd.setTrajectory(exp, 16200000000ULL, 16400000000ULL);
    cmd.lock();
    assert(cmd.generation() == 2 && cmd.goalToken() == 16200000000ULL);
    cmd.unlock();
}
