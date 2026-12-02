"""No tool in this copy of Track Fly may speak MAVLink (Agentic_Navigation's copy).

Track Fly's own repository has two reviewed test tools that fly ArduPilot SITL over MAVLink
(scripts/verify_ardupilot_sitl.py, scripts/sitl_flight/). Agentic_Navigation leaves them out: Gazebo is its only
simulator. ``src/track_fly/test/test_no_actuation.py`` keeps every MAVLink library out of the package; this keeps
them out of the scripts too. A script that imports pymavlink fails here until it is reviewed.
"""
from pathlib import Path
import re

REPO = Path(__file__).resolve().parents[1]


def test_no_script_speaks_mavlink():
    found = {str(path.relative_to(REPO)) for path in REPO.glob('scripts/**/*.py')
             if re.search(r'\bpymavlink\b|\bmavutil\b', path.read_text())}
    assert found == set()
