// Isolated synthetic one-corridor optimizer comparison, not a Gazebo scene.
#include <super_core/super_planner.h>
#include <ros_interface/ros2/ros2_interface.hpp>
#include <chrono>
#include <cmath>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    rclcpp::init(argc, argv);
    auto node = rclcpp::Node::make_shared("track_fly_visibility_optimizer_test");
    auto ros = std::make_shared<ros_interface::Ros2Interface>(node);
    traj_opt::Config config(argv[1], "exp_traj");
    config.max_vel=.35; config.max_acc=.6; config.max_jerk=4.;
    super_utils::MatD4f planes(6,4);
    planes << 1,0,0,-2, -1,0,0,-1, 0,1,0,-2, 0,-1,0,-2, 0,0,1,-2., 0,0,-1,1.;
    geometry_utils::PolytopeVec corridor{geometry_utils::Polytope(planes)};
    super_utils::StatePVAJ start=super_utils::StatePVAJ::Zero(), end=super_utils::StatePVAJ::Zero();
    start.col(0) << 0.,0.,1.5; end.col(0) << 1.,0.,1.5;
    super_utils::vec_E<super_utils::Vec3f> guide{{0.,0.,1.5},{.5,0.,1.5},{1.,0.,1.5}};
    std::vector<double> guide_t{0.,2.,4.};
    for (double weight : {0., 1., 1000., 5000., 10000.}) {
        traj_opt::ExpTrajOpt optimizer(config,ros);
        track_fly_visibility::Snapshot snapshot; snapshot.enabled=true; snapshot.registered_world=true;
        snapshot.target={3.,.1,1.5}; snapshot.velocity={0.,0.,0.};
        snapshot.camera_offset_world={.22,0.,-.1}; snapshot.obstacles={{1.7,.3,1.5}};
        snapshot.target_stamp_s=ros->getSimTime(); snapshot.map_stamp_s=snapshot.target_stamp_s;
        snapshot.trajectory_start_s=snapshot.target_stamp_s; snapshot.sigma=.3; snapshot.weight=weight;
        optimizer.setVisibilitySnapshot(snapshot);
        geometry_utils::Trajectory trajectory;
        auto local_corridor=corridor;
        const auto begin = std::chrono::steady_clock::now();
        bool ok=optimizer.optimize(start,end,guide,guide_t,local_corridor,trajectory);
        double elapsed_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        if (!ok) {std::cerr<<"optimizer failed weight="<<weight<<"\n"; return 1;}
        auto midpoint=trajectory.getPos(.5*trajectory.getTotalDuration());
        double score=0., min_clearance=1e9;
        for(int i=0;i<=100;++i){
            auto p=trajectory.getPos(trajectory.getTotalDuration()*i/100.);
            track_fly_visibility::Vec3 cam{p.x()+.22,p.y(),p.z()-.1};
            score += track_fly_visibility::evaluate(cam,snapshot.target,snapshot.velocity,0.,snapshot.obstacles,.3,1.).cost/101.;
            const double dx=snapshot.target[0]-cam[0], dy=snapshot.target[1]-cam[1];
            const double ux=snapshot.obstacles[0][0]-cam[0], uy=snapshot.obstacles[0][1]-cam[1];
            const double f=std::max(0.,std::min(1.,(ux*dx+uy*dy)/(dx*dx+dy*dy)));
            min_clearance=std::min(min_clearance,std::hypot(ux-f*dx,uy-f*dy));
        }
        std::cout << "weight="<<weight<<" pieces="<<trajectory.getPieceNum()
                  <<" duration="<<trajectory.getTotalDuration()<<" midpoint="<<midpoint.transpose()
                  <<" mean_sight_cost="<<score<<" min_sight_distance="<<min_clearance
                  <<" optimizer_ms="<<elapsed_ms<<"\n";
    }
    rclcpp::shutdown();
}
