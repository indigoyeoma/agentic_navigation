#pragma once
#include "super_visibility_cost.hpp"
#include <mutex>
namespace track_fly_visibility {
// Store only an immutable planning snapshot. Clock sampling while locked makes
// a callback published later unable to replace the snapshot of this plan.
class SnapshotStore {
    std::mutex mutex_;
    Snapshot snapshot_;
public:
    void set(const Snapshot& value) {
        std::lock_guard<std::mutex> lock(mutex_);
        snapshot_ = value;
    }
    template<class Clock> Snapshot capture(Clock clock, double& start_s) {
        std::lock_guard<std::mutex> lock(mutex_);
        Snapshot copy = snapshot_;
        start_s = clock();
        return copy;
    }
};
}
