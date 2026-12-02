// Evaluation only: sample the renderer's actor root WorldPose, never policy input.
#include <chrono>
#include <cmath>
#include <string>
#include <gz/plugin/Register.hh>
#include <gz/sim/System.hh>
#include <gz/sim/EntityComponentManager.hh>
#include <gz/sim/components/Actor.hh>
#include <gz/sim/components/Name.hh>
#include <gz/sim/components/Pose.hh>
#include <gz/transport/Node.hh>
#include <gz/msgs/pose.pb.h>

namespace track_fly {
class ActorTruth final : public gz::sim::System, public gz::sim::ISystemConfigure,
                         public gz::sim::ISystemPostUpdate {
 public:
  void Configure(const gz::sim::Entity &, const std::shared_ptr<const sdf::Element> &,
                 gz::sim::EntityComponentManager &, gz::sim::EventManager &) override {
    publisher = node.Advertise<gz::msgs::Pose>("/track_fly/evaluation/actor_pose");
  }
  void PostUpdate(const gz::sim::UpdateInfo &info,
                  const gz::sim::EntityComponentManager &ecm) override {
    if (info.paused || info.simTime < std::chrono::nanoseconds::zero()) return;
    if (last >= std::chrono::nanoseconds::zero() && info.simTime >= last &&
        info.simTime - last < std::chrono::milliseconds(50)) return;
    const gz::math::Pose3d *pose = nullptr;
    int found = 0;
    ecm.Each<gz::sim::components::Actor, gz::sim::components::Name,
             gz::sim::components::WorldPose>(
      [&](const gz::sim::Entity &, const gz::sim::components::Actor *,
          const gz::sim::components::Name *name,
          const gz::sim::components::WorldPose *world) {
        if (name->Data() == "person") { pose = &world->Data(); ++found; }
        return true;
      });
    if (found != 1 || !pose || !pose->Pos().IsFinite() || !pose->Rot().IsFinite()) return;
    gz::msgs::Pose msg;
    auto seconds = std::chrono::duration_cast<std::chrono::seconds>(info.simTime);
    auto *stamp = msg.mutable_header()->mutable_stamp();
    stamp->set_sec(seconds.count());
    stamp->set_nsec((info.simTime - seconds).count());
    auto *frame = msg.mutable_header()->add_data();
    frame->set_key("frame_id"); frame->add_value("track_fly_world");
    msg.mutable_position()->set_x(pose->Pos().X());
    msg.mutable_position()->set_y(pose->Pos().Y());
    msg.mutable_position()->set_z(pose->Pos().Z());
    msg.mutable_orientation()->set_x(pose->Rot().X());
    msg.mutable_orientation()->set_y(pose->Rot().Y());
    msg.mutable_orientation()->set_z(pose->Rot().Z());
    msg.mutable_orientation()->set_w(pose->Rot().W());
    publisher.Publish(msg);
    last = info.simTime;
  }
 private:
  gz::transport::Node node;
  gz::transport::Node::Publisher publisher;
  std::chrono::nanoseconds last{-1};
};
}
GZ_ADD_PLUGIN(track_fly::ActorTruth, gz::sim::System,
              track_fly::ActorTruth::ISystemConfigure,
              track_fly::ActorTruth::ISystemPostUpdate)
GZ_ADD_PLUGIN_ALIAS(track_fly::ActorTruth, "track_fly::ActorTruth")
