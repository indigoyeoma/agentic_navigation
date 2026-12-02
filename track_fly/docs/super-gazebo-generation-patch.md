# Gazebo SUPER committed trajectory generation experiment

`patches/super-2ad3419-gazebo-trajectory-generation.patch` applies to pinned
SUPER `2ad3419c127a617c6d7df6925e81a14175a9c096` after this repository's
Jazzy/GCC and simulation-clock patches. It is an isolated simulation experiment;
it has not been validated for an aircraft or integrated with the command gate.

Each successful trajectory commit increments a nonzero uint32 generation while
the existing `CmdTraj` mutex protects the whole update. A failed backup commit
does not increment the generation. Polynomial publication copies position,
yaw, and generation under that mutex. Each `PositionCommand` gets the generation
and sec/nanosec simulation timestamp captured within the same lock as the
trajectory evaluation. Polynomial heartbeats also acquire the lock and report
its generation. An exhausted counter throws rather than wrapping. This change
uses message fields already present in the upstream ROS 2 messages.

The generation identifies a trajectory only **within one SUPER process**. There
is no session identifier, durable counter, or protection against DDS replay from
an earlier process. DDS topics can reorder or drop independently; receivers must
bind data to an independently authenticated process session, wait for the exact
matching polynomial, check timestamp freshness and detect resets. The stamp is
the clock instant passed as a double to SUPER's evaluator, not a guarantee of
arbitrary nanosecond numerical precision. This patch does not establish freshness
of maps or targets, verify a curve's safety, authorize a command, or correct the
current gate's latched goal-staleness behavior.

Build a separate checkout using `docs/super-ros2-contract.md`, apply this patch
after the two prerequisite patches, and run:

```sh
python scripts/check_super_generation.py --super-source /path/to/separate/SUPER
```

The C++ harness performs 20,001 commits with a concurrent reader, verifying that
the generation and trajectory start copied under the lock remain consistent.
It checks the mutex association rather than ROS publication, race freedom of the
entire planner, restart identity, missing DDS messages, or evaluated command
numerics. An isolated Jazzy build and this harness were tested; live ROS message
correlation and failure-injection tests remain necessary before gate use.
