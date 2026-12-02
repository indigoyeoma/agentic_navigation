"""FAST-LIO2 is used with a small patch (patches/fast-lio-cc3c9e8-track-fly.patch; docs/lio.md).

The patch must stay what the documentation says it is: input handling and outputs for this sensor, no
change to the estimator, and nothing that could carry a command. When the workspace checkout is present
it must be exactly the pinned commit plus this patch, so that the build can be reproduced.
"""
from pathlib import Path
import re
import subprocess

import pytest

REPO = Path(__file__).resolve().parents[1]
PATCH = REPO/'patches/fast-lio-cc3c9e8-track-fly.patch'
COMMIT = 'cc3c9e8b1469b33b8072764d6db2348ed6dc597f'
# Inside Agentic_Navigation the checkout is the project's own workspace; standing alone, Track Fly's.
CHECKOUT = next((path for path in (REPO.parent/'ros_ws/src/FAST_LIO', Path.home()/'track_fly_ws/native/src/FAST_LIO')
                 if (path/'.git').exists()), Path.home()/'track_fly_ws/native/src/FAST_LIO')


def added_lines():
    return [line[1:] for line in PATCH.read_text().splitlines() if line.startswith('+') and not line.startswith('+++')]


def test_patch_touches_only_build_input_and_output_code():
    files = set(re.findall(r'^\+\+\+ b/(\S+)', PATCH.read_text(), flags=re.M))
    assert files == {'CMakeLists.txt', 'package.xml', 'src/laserMapping.cpp', 'src/preprocess.cpp', 'src/preprocess.h'}
    # The estimator (IMU processing, the Kalman filter, the map) is untouched.
    assert not any('IMU_Processing' in name or 'IKFoM' in name or 'ikd' in name for name in files)


def test_patch_adds_one_status_publisher_and_no_command_interface():
    added = '\n'.join(added_lines())
    publishers = re.findall(r'create_publisher<([^>]+)>\("([^"]+)"', added)
    assert publishers == [('std_msgs::msg::String', '/lio_status')]
    for forbidden in ('mavros', 'mavlink', 'Twist', 'PositionTarget', 'setpoint', 'cmd_vel', 'create_client',
                      'OverrideRCIn', 'system('):
        assert forbidden not in added, forbidden
    assert 'livox_pc2_handler' in added and 'fast_lio.status.v1' in added


def test_workspace_checkout_is_the_pinned_commit_plus_this_patch():
    if not (CHECKOUT/'.git').exists():
        pytest.skip('FAST_LIO is not checked out in the workspace')
    git = lambda *args: subprocess.run(('git', '-C', str(CHECKOUT)) + args, capture_output=True, text=True,
                                       check=True).stdout
    assert git('rev-parse', 'HEAD').strip() == COMMIT
    assert git('diff') == PATCH.read_text()
