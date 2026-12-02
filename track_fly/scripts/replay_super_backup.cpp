#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>
#include <yaml-cpp/yaml.h>
#include <rclcpp/rclcpp.hpp>
#include <ros_interface/ros2/ros2_interface.hpp>
#include <traj_opt/backup_traj_optimizer_s4.h>

int main(int argc, char **argv) {
    if (argc != 3) { std::cerr << "usage: replay capture.json config.yaml\n"; return 2; }
    auto data = YAML::LoadFile(argv[1]);
    std::vector<double> durations; std::vector<Eigen::MatrixXd> coeffs;
    for (const auto& piece : data["reference_pieces"]) {
        durations.push_back(piece["duration"].as<double>());
        Eigen::MatrixXd c(3,8);
        for (int r=0;r<3;++r) for (int k=0;k<8;++k) c(r,k)=piece["coefficients"][r][k].as<double>();
        coeffs.push_back(c);
    }
    geometry_utils::Trajectory ref(durations,coeffs);
    ref.start_WT=data["reference_start_wt"].as<double>();
    auto pp=data["planes"]; Eigen::Matrix<double,Eigen::Dynamic,4> planes(pp.size(),4);
    for (std::size_t r=0;r<pp.size();++r) for (int k=0;k<4;++k) planes(r,k)=pp[r][k].as<double>();
    geometry_utils::Polytope corridor(planes);
    Eigen::VectorXd end(3);for(int k=0;k<3;++k)end(k)=data["heuristic_end"][k].as<double>();
    const double t0=data["t0"].as<double>(),te=data["te"].as<double>(),ts=data["heuristic_ts"].as<double>();
    rclcpp::init(0,nullptr);
    auto node=std::make_shared<rclcpp::Node>("track_fly_backup_offline_replay");
    auto ros=std::make_shared<ros_interface::Ros2Interface>(node);
    for(double acc_weight : {100000.,1000000.,10000000.}) {
        for(double time_weight : {1200.,120.,12.}) {
            traj_opt::Config cfg(argv[2],"backup_traj");
            cfg.print_optimizer_log=false;cfg.save_log_en=false;
            cfg.penna_acc=acc_weight;cfg.penna_t=time_weight;cfg.penna_thr=100000.;
            if (std::abs(cfg.max_acc-.6)>1e-12) throw std::runtime_error("unexpected acceleration bound");
            traj_opt::BackupTrajOpt opt(cfg,ros); geometry_utils::Trajectory result;
            double duration=data["heuristic_duration"].as<double>(),out_ts=0.;
            auto started=std::chrono::steady_clock::now();
            bool ok=opt.optimize(ref,t0,te,ts,end,duration,corridor,result,out_ts);
            double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
            double max_raw=-1e99;
            if(ok) for(double t=0;t<=result.getTotalDuration();t+=.005) {
                auto p=result.getPos(t);
                for (int i=0;i<planes.rows();++i)max_raw=std::max(max_raw,planes.row(i).head<3>().dot(p)+planes(i,3));
            }
            std::cout<<"REPLAY acc_weight="<<acc_weight<<" time_weight="<<time_weight
                     <<" success="<<ok<<" elapsed_ms="<<ms<<" switch="<<out_ts
                     <<" duration="<<(ok?result.getTotalDuration():0.)
                     <<" max_vel="<<(ok?result.getMaxVelRate():0.)
                     <<" max_acc="<<(ok?result.getMaxAccRate():0.)
                     <<" max_sfc_raw="<<(ok?max_raw:0.)<<std::endl;
        }
    }
    rclcpp::shutdown();
}
