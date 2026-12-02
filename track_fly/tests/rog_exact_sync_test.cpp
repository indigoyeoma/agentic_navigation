#include "../patches/helpers/rog_exact_sync.hpp"
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <string>

using Sync = track_fly_rog::ExactSync<std::string, std::string>;
using S = track_fly_rog::SyncStatus;
static constexpr int64_t SEC = 1000000000LL;
static constexpr int64_t MS = 1000000LL;

static void check_pair(const Sync::Result& result, int64_t stamp,
                       const std::string& cloud, const std::string& odom) {
    assert(result.status == S::paired && result.pair);
    assert(result.pair->stamp_ns == stamp && result.pair->cloud == cloud && result.pair->odom == odom);
}

int main() {
    {
        Sync sync;
        assert(sync.pushCloud(SEC, SEC, 0, "cloud-first").status == S::queued);
        auto first = sync.pushOdom(SEC, SEC, 1, "matching-odom");
        check_pair(first, SEC, "cloud-first", "matching-odom");
        assert(first.pair->cloud_received_ns == 0 && first.pair->odom_received_ns == 1);
        assert(sync.pushOdom(SEC+10*MS, SEC+10*MS, 2, "odom-first").status == S::queued);
        check_pair(sync.pushCloud(SEC+10*MS, SEC+10*MS, 3, "matching-cloud"),
                   SEC+10*MS, "matching-cloud", "odom-first");
        assert(sync.pushCloud(SEC+10*MS, SEC+10*MS, 4, "repeat").status == S::duplicate);
    }
    {
        Sync sync;
        assert(sync.pushCloud(SEC, SEC, 0, "old").status == S::queued);
        assert(sync.pushCloud(SEC+20*MS, SEC+20*MS, 1, "new").status == S::queued);
        assert(sync.pushCloud(SEC+10*MS, SEC+20*MS, 2, "reordered").status == S::out_of_order);
        assert(sync.pushOdom(SEC, SEC+20*MS, 3, "old-origin").status == S::queued);
        check_pair(sync.pushOdom(SEC+20*MS, SEC+20*MS, 4, "new-origin"),
                   SEC+20*MS, "new", "new-origin");
    }
    {
        Sync sync;
        auto future=SEC+50*MS;
        assert(sync.pushOdom(future, SEC, 0, "future-origin").status == S::queued);
        assert(sync.pushCloud(future, SEC, 1, "future-cloud").status == S::queued);
        assert(sync.advance(future-1, 2).status == S::queued);
        check_pair(sync.advance(future, 3), future, "future-cloud", "future-origin");
        assert(sync.pushCloud(future+101*MS, future, 4, "too-far").status == S::future);
    }
    {
        Sync sync;
        assert(sync.pushCloud(SEC+50*MS, SEC, 0, "clock-stalled").status == S::queued);
        assert(sync.pushCloud(SEC+50*MS, SEC, 200*MS, "duplicate").status == S::duplicate);
        assert(sync.advance(SEC, 251*MS).status == S::expired);
        assert(sync.pushOdom(SEC+50*MS, SEC+50*MS, 252*MS, "late-origin").status == S::queued);
        assert(sync.advance(SEC+50*MS, 253*MS).status == S::queued);
    }
    {
        Sync sync;
        assert(sync.pushCloud(SEC, SEC, 0, "source-stale").status == S::queued);
        assert(sync.advance(SEC+251*MS, 1).status == S::expired);
        assert(sync.pushOdom(SEC, SEC+251*MS, 2, "late").status == S::stale);
    }
    {
        Sync sync(2);
        assert(sync.pushOdom(SEC, SEC+2*MS, 0, "evicted").status == S::queued);
        assert(sync.pushOdom(SEC+2*MS, SEC+2*MS, 1, "latest").status == S::queued);
        // A reordered odometry sample may be cached if within bounded age.
        assert(sync.pushOdom(SEC+MS, SEC+2*MS, 2, "middle").status == S::queued);
        assert(sync.pushCloud(SEC, SEC+2*MS, 3, "no-evicted-origin").status == S::queued);
        check_pair(sync.pushCloud(SEC+MS, SEC+2*MS, 4, "middle-cloud"),
                   SEC+MS, "middle-cloud", "middle");
        assert(sync.pushOdom(SEC, SEC+2*MS, 5, "old").status == S::out_of_order);
    }
    {
        Sync sync;
        assert(sync.advance(0, 0).status == S::invalid_clock);
        assert(sync.pushCloud(SEC, SEC, 1, "x").status == S::queued);
        assert(sync.advance(SEC-1, 2).status == S::clock_fault);
        assert(sync.advance(SEC+1, 3).status == S::clock_fault);
    }
    {
        Sync sync;
        assert(sync.pushCloud(SEC, SEC, 100, "x").status == S::queued);
        assert(sync.advance(SEC+1, 99).status == S::clock_fault);
    }
    try { Sync invalid(0); assert(false); } catch (const std::invalid_argument&) {}
    try { Sync invalid(65); assert(false); } catch (const std::invalid_argument&) {}
    try { Sync invalid(8, 250*MS, 101*MS); assert(false); } catch (const std::invalid_argument&) {}
    std::cout << "exact cloud/odometry sync regression passed\n";
}
