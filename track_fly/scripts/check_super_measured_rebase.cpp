// Standalone regression for the opt-in native recovery protocol.
//
//   g++ -std=c++17 -I <SUPER>/super_planner/include scripts/check_super_measured_rebase.cpp -o /tmp/rebase && /tmp/rebase
#include <fsm/track_fly_measured_rebase.hpp>
#include <cassert>
#include <cstdio>
#include <limits>
int main() {
    using track_fly_rebase::State;
    // Recorded RGB42 matched sample and LiDAR-origin odometry, no actor truth.
    assert(!track_fly_rebase::deviationExceeds(5.35-5.34, 3.38-3.38, 1.94-1.94, .75));
    assert(track_fly_rebase::deviationExceeds(6.18-5.53, 2.82-3.21, 2.02-1.98, .75));
    State s;
    assert(!s.ready(2000000000ULL, 1900000000ULL, 1900000000ULL, 0., 1800000000ULL));
    // Trigger at node time 16.0 s on the odometry sample stamped 15.9 s.
    s.trigger(16000000000ULL, 15900000000ULL);
    assert(!s.ready(15900000000ULL, 16100000000ULL, 15900000000ULL, 0., 15800000000ULL)); // reversed clock
    assert(!s.ready(16300000000ULL, 16100000000ULL, 16290000000ULL, 0., 16100000000ULL)); // timeout not elapsed
    assert(!s.ready(16400000000ULL, 16000000000ULL, 16390000000ULL, 0., 16100000000ULL)); // old goal
    assert(!s.ready(16400000000ULL, 16100000000ULL, 16100000000ULL, 0., 16000000000ULL)); // stale odom
    assert(!s.ready(16400000000ULL, 16100000000ULL, 16390000000ULL, .051, 16100000000ULL)); // moving
    assert(!s.ready(16400000000ULL, 16100000000ULL, 16390000000ULL,
                    std::numeric_limits<double>::quiet_NaN(), 16100000000ULL));
    assert(!s.ready(16400000000ULL, 16100000000ULL, 16390000000ULL, .04, 16350000000ULL)); // stop too short
    assert(s.ready(16400000000ULL, 16100000000ULL, 16390000000ULL, .04, 16100000000ULL));
    // Stop evidence must come from samples after the one that showed the
    // deviation, not from that sample or earlier ones.
    assert(!s.ready(16400000000ULL, 16100000000ULL, 16390000000ULL, .04, 15900000000ULL));
    assert(!s.ready(16400000000ULL, 16100000000ULL, 16390000000ULL, .04, 15800000000ULL));

    // Recorded h10_follow failure: the rig was already held still when SUPER
    // triggered at node time 10.60 s; odometry lags by about 0.1 s, so the
    // next stopped sample is stamped 10.55 s, before the node-clock trigger.
    // The old rule `stopped_since >= trigger_ns` could never be met while the
    // vehicle stayed still; the stop is valid evidence because it follows the
    // deviating sample (10.50 s).
    State h;
    h.trigger(10600000000ULL, 10500000000ULL);
    assert(!h.ready(10900000000ULL, 10700000000ULL, 10850000000ULL, 0., 10550000000ULL)); // 350 ms not elapsed
    assert(h.ready(11000000000ULL, 10700000000ULL, 10950000000ULL, 0., 10550000000ULL));
    assert(h.ready(13000000000ULL, 12900000000ULL, 12950000000ULL, 0., 10550000000ULL));
    std::puts("measured rebase checks passed");
}
