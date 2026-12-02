#include <traj_opt/track_fly_visibility_snapshot.hpp>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

int main() {
    using namespace track_fly_visibility;
    std::vector<double> payload{1,2,0,1,900000000,3,.2,1.,0.,0.,0.,.22,0.,-.1,0,0};
    Snapshot result;
    bool truncated = false;
    auto check = [&](double vx, double vy, double limit, bool expected) {
        payload[8] = vx; payload[9] = vy;
        result.enabled = true;
        truncated = true;
        assert(decodeSnapshot(payload, 2000000000LL, result, truncated, limit) == expected);
        assert(result.enabled == expected);
        assert(!truncated);
    };
    payload[8] = .5;
    assert(decodeSnapshot(payload, 2000000000LL, result, truncated));
    payload[8] = .501;
    assert(!decodeSnapshot(payload, 2000000000LL, result, truncated));
    check(1.5, 0, 1.5, true);
    check(1.501, 0, 1.5, false);
    check(.9, 1.2, 1.5, true);
    check(1., 1.2, 1.5, false);
    check(.75, 0, .5, false);
    check(.1, 0, 0, false);
    check(.1, 0, -.5, false);
    check(.1, 0, 1.50001, false);
    check(.1, 0, std::numeric_limits<double>::infinity(), false);
    check(.1, 0, std::numeric_limits<double>::quiet_NaN(), false);
    std::cout << "Default, fast, vector magnitude and invalid speed bounds verified\n";
}
