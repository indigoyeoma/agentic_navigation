#include "../cpp/super_visibility_snapshot.hpp"
#include <cassert>
#include <iostream>
#include <limits>
using namespace track_fly_visibility;
int main() {
    const std::vector<double> good{1,2,0,1,900000000,3,.2,1.,0.,-.2,0.,.22,0.,-.1,1,1,1.4,.3,1.};
    Snapshot s; bool truncated=false;
    assert(decodeSnapshot(good,2000000000LL,s,truncated));
    assert(s.enabled && s.registered_world && truncated && s.obstacles.size()==1);
    assert(s.target_stamp_s==2. && s.map_stamp_s==1.9 && s.weight==10000. && s.sigma==.3);
    auto terminal=good; terminal[16]=3.1; terminal[17]=.2;
    assert(decodeSnapshot(terminal,2000000000LL,s,truncated));
    assert(s.obstacles.empty() && s.terminal_points_omitted==1);
    auto rejects=[&](std::vector<double> x, int64_t now=2000000000LL) {
        assert(!decodeSnapshot(x,now,s,truncated)); assert(!s.enabled);
    };
    auto x=good; x[0]=2; rejects(x);
    x=good; x[2]=1e9; rejects(x);
    x=good; x[3]=1; x[4]=0; rejects(x);
    x=good; x[1]=3; rejects(x);
    x=good; x[8]=.6; rejects(x);
    x=good; x[11]=.6; rejects(x);
    x=good; x[14]=129; rejects(x);
    x=good; x[14]=2; rejects(x);
    x=good; x[15]=.5; rejects(x);
    x=good; x[16]=std::numeric_limits<double>::quiet_NaN(); rejects(x);
    x=good; x[16]=10001.; rejects(x);
    rejects(good,0);
    std::cout << "valid snapshot decoded; malformed, stale, future, oversized and unbounded inputs rejected\n";
}
