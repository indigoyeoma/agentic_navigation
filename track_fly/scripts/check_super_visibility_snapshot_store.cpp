#include "../cpp/super_visibility_snapshot_store.hpp"
#include <cassert>
#include <iostream>
#include <thread>
int main(){
    using namespace track_fly_visibility;
    SnapshotStore store; Snapshot first; first.enabled=true; first.target_stamp_s=1.; first.target[0]=1.;
    store.set(first); double time=0.;
    Snapshot captured=store.capture([]{return 1.1;},time);
    std::thread callback([&]{Snapshot newer=first;newer.target_stamp_s=1.2;newer.target[0]=2.;store.set(newer);});
    callback.join();
    assert(time==1.1 && captured.target_stamp_s==1. && captured.target[0]==1.);
    Snapshot next=store.capture([]{return 1.3;},time);
    assert(time==1.3 && next.target_stamp_s==1.2 && next.target[0]==2.);
    std::cout << "later callback does not alter planning snapshot; next plan receives it\n";
}
