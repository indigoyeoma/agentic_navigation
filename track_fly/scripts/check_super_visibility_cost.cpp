#include "../cpp/super_visibility_cost.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
using namespace track_fly_visibility;

// Independent two-piece trapezoidal integration. Position is intentionally
// fixed at each integration node so the explicit target-time contribution can
// be tested independently of SUPER's existing MINCO position/time chain rule.
static double integral(const std::array<double, 2>& t, std::array<double, 2>* gradient) {
    const std::vector<Vec3> obstacles{{1., .1, 1.}, {1.5, .4, 1.}};
    const Vec3 person{3., .1, 1.}, velocity{.12, -.2, 0.};
    if (gradient) *gradient = {0., 0.};
    double value = 0., preceding = .3;
    for (int i=0; i<2; ++i) {
        for (int j=0; j<=4; ++j) {
            double alpha = j/4., trap = (j==0 || j==4) ? .5 : 1.;
            Vec3 position{.2*i, .1*j, 1.};
            auto v = evaluate(position, person, velocity, preceding+alpha*t[i], obstacles, .4, 1.2);
            value += trap*t[i]*v.cost/4.;
            if (gradient) {
                (*gradient)[i] += trap*(v.cost + t[i]*alpha*v.time_gradient)/4.;
                for (int earlier=0; earlier<i; ++earlier)
                    (*gradient)[earlier] += trap*t[i]*v.time_gradient/4.;
            }
        }
        preceding += t[i];
    }
    return value;
}
int main() {
    std::mt19937 rng(321); std::uniform_real_distribution<double> random(-1., 1.);
    const double eps = 1e-6;
    double max_error = 0.;
    for (int n=0; n<300; ++n) {
        Vec3 p{random(rng), random(rng), random(rng)};
        Vec3 q{2.+random(rng), random(rng), random(rng)};
        Vec3 v{random(rng)*.4, random(rng)*.4, random(rng)*.4};
        std::vector<Vec3> obstacles{{random(rng), random(rng), random(rng)},
                                    {random(rng), random(rng), random(rng)}};
        double time = .5+random(rng)*.3;
        auto base = evaluate(p, q, v, time, obstacles, .6, 1.);
        for (int k=0; k<3; ++k) {
            auto lo=p, hi=p; lo[k]-=eps; hi[k]+=eps;
            const double finite=(evaluate(hi,q,v,time,obstacles,.6,1.).cost-
                                 evaluate(lo,q,v,time,obstacles,.6,1.).cost)/(2.*eps);
            max_error=std::max(max_error,std::abs(finite-base.position_gradient[k]));
        }
        const double finite=(evaluate(p,q,v,time+eps,obstacles,.6,1.).cost-
                             evaluate(p,q,v,time-eps,obstacles,.6,1.).cost)/(2.*eps);
        max_error=std::max(max_error,std::abs(finite-base.time_gradient));
    }
    std::array<double,2> t{.7,1.1}, grad{}; integral(t,&grad);
    for (int k=0; k<2; ++k) {
        auto lo=t,hi=t;lo[k]-=eps;hi[k]+=eps;
        max_error=std::max(max_error,std::abs((integral(hi,nullptr)-integral(lo,nullptr))/(2*eps)-grad[k]));
    }
    assert(max_error < 1e-7);
    auto blocked=evaluate({0.,0.,0.},{2.,0.,0.},{0.,0.,0.},0.,{{1.,0.,0.}},.2,1.);
    auto clear=evaluate({0.,0.,0.},{2.,0.,0.},{0.,0.,0.},0.,{{1.,2.,0.}},.2,1.);
    assert(blocked.cost > clear.cost);
    // A lateral optimization step can reduce this surrogate; this is not a
    // trajectory-optimizer or closed-loop behavior test.
    Vec3 viewpoint{0., .3, 0.};
    auto before=evaluate(viewpoint,{3.,0.,0.},{0.,0.,0.},0.,{{1.5,0.,0.}},.3,1.);
    viewpoint[1] -= .2 * before.position_gradient[1];
    auto after=evaluate(viewpoint,{3.,0.,0.},{0.,0.,0.},0.,{{1.5,0.,0.}},.3,1.);
    assert(after.cost < before.cost && viewpoint[1] > .3);
    assert(std::isnan(evaluate({0.,0.,0.},{2.,0.,0.},{0.,0.,0.},0.,{},0.,1.).cost));
    assert(std::isnan(evaluate({0.,0.,0.},{2.,0.,0.},{0.,0.,0.},0.,std::vector<Vec3>(129),.2,1.).cost));
    std::cout << "300 random cases plus multi-piece time gradients; max error " << max_error << '\n';
}
