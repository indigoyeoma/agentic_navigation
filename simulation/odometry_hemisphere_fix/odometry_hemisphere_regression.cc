// Exercise the actual function compiled from the patched official source.
#include "OdometryPublisher.cc"
#include <cmath>
#include <iostream>
#include <stdexcept>

// Verbatim original finite-difference function, used only as a bug witness.
math::Vector3d OriginalAngularVelocity(
    const math::Pose3d &_lastPose, const math::Pose3d &_currentPose,
    std::chrono::duration<double> _dt)
{
  // Compute the first order finite difference between current and previous
  // rotation as quaternion.
  const math::Quaterniond rotationDiff =
    _currentPose.Rot() * _lastPose.Rot().Inverse();

  math::Vector3d rotationAxis;
  double rotationAngle;
  rotationDiff.AxisAngle(rotationAxis, rotationAngle);

  const math::Vector3d angularVelocity =
    (rotationAngle / _dt.count()) * rotationAxis;

  return _currentPose.Rot().RotateVectorReverse(angularVelocity);
}



int main()
{
  constexpr double dt = 0.001;
  int checks = 0;
  auto require = [&](bool condition, const char *message) {
    ++checks;
    if (!condition) throw std::runtime_error(message);
  };
  double moving = 0.0;
  double oldMoving = 0.0;
  double fast = 0.0;
  for (const double yaw : {0.0, 2.0943951023931953, 3.13, -3.13})
  {
    const math::Pose3d last(0, 0, 0, 0, 0, yaw);
    math::Pose3d identical = last;
    identical.Rot() = -identical.Rot();
    const auto still = OdometryPublisherPrivate::CalculateAngularVelocity(
      last, identical, std::chrono::duration<double>(dt));
    require(still.Length() < 1e-8, "q/-q generated nonzero angular velocity");
    for (const double rate : {0.35, 2.4, -2.4})
    {
      math::Pose3d current(0, 0, 0, 0, 0, yaw+rate*dt);
      current.Rot() = -current.Rot();
      const auto measured = OdometryPublisherPrivate::CalculateAngularVelocity(
        last, current, std::chrono::duration<double>(dt));
      require(std::abs(measured.Z()-rate) < 1e-6, "physical yaw rate changed");
      require(std::hypot(measured.X(),measured.Y()) < 1e-8, "spurious roll/pitch rate");
      if (rate == 0.35) { moving = measured.Z();
        oldMoving = OriginalAngularVelocity(last,current,std::chrono::duration<double>(dt)).Length(); }
      if (rate == 2.4) { fast = measured.Length();
        require(fast > 1.2, "real fast rotation was clamped below the unchanged guard"); }
    }
  }
  require(oldMoving > 1.2, "original sign-flip bug was not reproduced");
  std::cout << "{\"passed\":true,\"checks\":" << checks
    << ",\"stationary_sign_flip_rate\":0,\"moving_sign_flip_rate\":" << moving
    << ",\"original_sign_flip_rate\":" << oldMoving
    << ",\"real_fast_rate\":" << fast
    << ",\"angular_guard\":1.2,\"rate_clamping\":false}\n";
}
