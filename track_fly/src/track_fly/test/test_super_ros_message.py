"""Optional test against SUPER's actual built ROS 2 interface package."""
import pytest

from track_fly.super_trace import SuperTraceValidator


def test_actual_super_position_command_message():
    PositionCommand = pytest.importorskip('mars_quadrotor_msgs.msg').PositionCommand
    msg = PositionCommand()
    msg.header.frame_id = 'world'
    msg.header.stamp.sec = 1
    msg.position.x = 2.0
    msg.velocity.y = 0.4
    msg.trajectory_flag = 2  # SUPER's ROS2 publisher uses 2 for backup.
    sample = SuperTraceValidator().observe(msg, now_ns=1_050_000_000)
    assert sample.position == (2., 0., 0.)
    assert sample.velocity == (0., .4, 0.) and sample.backup
