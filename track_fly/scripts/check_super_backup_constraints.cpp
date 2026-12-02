#include <cmath>
#include <iostream>
#include <stdexcept>
#include <traj_opt/backup_traj_optimizer_s4.h>

using traj_opt::BackupTrajOpt;
static void check(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }

static Eigen::VectorXd run(double omega_weight, double thrust_weight, bool outside) {
    Eigen::VectorXd T(1); T << .3;
    Eigen::MatrixX3d coeffs = Eigen::MatrixX3d::Zero(8, 3);
    coeffs(0, 0) = outside ? 2. : 0.;
    coeffs(3, 0) = outside ? 0. : 10.;
    Eigen::Matrix<double, Eigen::Dynamic, 4> planes(1,4);
    planes << 1.,0.,0.,-1.;
    Eigen::VectorXd bounds(6); bounds << .35,.6,4.,.05,1.,5.;
    Eigen::VectorXd weights(7); weights << (outside ? 1. : 0.),0.,0.,0.,0.,omega_weight,thrust_weight;
    flatness::FlatnessMap map;
    map.reset(1.64, 9.81, .35, .35, .001, .0001);
    double cost = 0.; Eigen::VectorXd gradT = Eigen::VectorXd::Zero(1);
    Eigen::MatrixX3d gradC = Eigen::MatrixX3d::Zero(8,3);
    Eigen::VectorXd log = Eigen::VectorXd::Zero(15);
    BackupTrajOpt::constraintsFunctional(T, coeffs, planes, .01, 12, bounds, weights,
                                         map, cost, gradT, gradC, log);
    check(std::isfinite(cost) && gradT.allFinite() && gradC.allFinite() && log.allFinite(), "nonfinite result");
    return log;
}
int main() {
    auto pos = run(0., 0., true);
    check(std::abs(pos(1)-1.) < 1e-12, "position violation was not recorded");
    check(pos(6)==0. && pos(7)==0., "disabled angular and thrust fields are not zero");
    auto omega = run(1000., 0., false);
    check(omega(6)>0., "omega-only constraint was not evaluated");
    auto thrust = run(0., 1000., false);
    check(thrust(7)>0., "thrust-only constraint was not evaluated");
    std::cout << "BackOpt position, omega-only, thrust-only and disabled checks passed\n";
}
