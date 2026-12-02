#include <super_core/super_planner.h>
#include <atomic>
#include <cassert>
#include <iostream>
#include <thread>
int main() {
  super_planner::CmdTraj committed;
  geometry_utils::Trajectory p, y;
  super_planner::ExpTraj e;
  e.setTrajectory(1., p, y);
  committed.setTrajectory(e, 1000001, 1000002);
  committed.lock();
  assert(committed.generation() == 1 && committed.posTraj().start_WT == 1. &&
         committed.goalToken() == 1000001 && committed.commitStampNs() == 1000002);
  committed.unlock();
  std::atomic<bool> done{false}, mismatch{false};
  std::thread writer([&] {
    for (int i = 2; i <= 20001; ++i) {
      super_planner::ExpTraj next;
      next.setTrajectory(static_cast<double>(i), p, y);
      committed.setTrajectory(next, static_cast<uint64_t>(i) * 1000000 + 1,
                              static_cast<uint64_t>(i) * 1000000 + 2);
    }
    done = true;
  });
  std::thread reader([&] {
    while (!done.load()) {
      committed.lock();
      auto gen = committed.generation();
      auto stamp = committed.posTraj().start_WT;
      auto goal = committed.goalToken();
      auto commit = committed.commitStampNs();
      committed.unlock();
      if (gen != static_cast<uint32_t>(stamp) || goal != static_cast<uint64_t>(gen)*1000000+1 ||
          commit != static_cast<uint64_t>(gen)*1000000+2) mismatch = true;
    }
  });
  writer.join(); reader.join();
  assert(!mismatch.load());
  committed.lock(); assert(committed.generation() == 20001); committed.unlock();
  std::cout << "20,001 coherent locked goal tokens, commit times and trajectory generations\n";
}
