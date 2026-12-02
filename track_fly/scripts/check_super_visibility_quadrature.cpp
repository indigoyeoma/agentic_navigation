#include "../cpp/super_visibility_quadrature.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
using namespace track_fly_visibility;
using Matrix = Eigen::Matrix<double, Eigen::Dynamic, 3>;
static double cost(const Eigen::VectorXd &times, const Matrix &coefficients,
                   const Snapshot &snapshot, Eigen::VectorXd *dt=nullptr, Matrix *dc=nullptr) {
    Eigen::VectorXd t = Eigen::VectorXd::Zero(times.size());
    Matrix c = Matrix::Zero(coefficients.rows(), 3);
    double value=0.; addQuadrature(times, coefficients, snapshot, value, t, c);
    if (dt) *dt=t;
    if (dc) *dc=c;
    return value;
}
int main() {
    Eigen::VectorXd times(2); times << .8, 1.2;
    Matrix coefficients=Matrix::Zero(16,3);
    coefficients(0,0)=.1; coefficients(0,2)=1.; coefficients(1,0)=.25;
    coefficients(8,0)=.3; coefficients(8,1)=.2; coefficients(8,2)=1.; coefficients(9,1)=.12;
    Snapshot snapshot; snapshot.enabled=true; snapshot.target={3.,.2,1.};
    snapshot.velocity={.1,-.2,0.}; snapshot.camera_offset_world={.22,0.,-.1};
    snapshot.obstacles={{1.,0.,.9},{1.5,.4,.8}}; snapshot.target_stamp_s=10.;
    snapshot.trajectory_start_s=10.2; snapshot.sigma=.4; snapshot.weight=1.2;
    Eigen::VectorXd dt; Matrix dc; cost(times,coefficients,snapshot,&dt,&dc);
    constexpr double epsilon=1e-6; double max_error=0.;
    for (int i=0;i<times.size();++i) {
        auto lo=times, hi=times; lo(i)-=epsilon; hi(i)+=epsilon;
        max_error=std::max(max_error,std::abs((cost(hi,coefficients,snapshot)-cost(lo,coefficients,snapshot))/(2*epsilon)-dt(i)));
    }
    for(int i=0;i<coefficients.rows();++i) for(int k=0;k<3;++k) {
        Matrix lo=coefficients, hi=coefficients; lo(i,k)-=epsilon; hi(i,k)+=epsilon;
        max_error=std::max(max_error,std::abs((cost(times,hi,snapshot)-cost(times,lo,snapshot))/(2*epsilon)-dc(i,k)));
    }
    assert(max_error<1e-7);
    snapshot.enabled=false;
    assert(cost(times,coefficients,snapshot)==0.);
    std::cout << "Actual two-piece coefficient and duration partials; max error " << max_error << '\n';
}
