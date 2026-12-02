# SUPER backup optimizer diagnostic

The current prototype stack uses
`patches/super-2ad3419-gazebo-backup-integrated-diagnostic.patch`, followed by
`patches/super-2ad3419-gazebo-backup-remove-duplicate.patch`; the complete
order is in [the Gazebo build instructions](gazebo-follow-controller.md#run-the-prototype).
The integrated patch includes the backup constraint fix as well as diagnostics
and optional one-shot problem capture. Do not apply the older standalone backup
diagnostic or constraint-fix patches on top of it.

The integrated patch records the sampled corridor-plane residual in the
position-violation check and evaluates angular-rate and thrust penalties when
either is enabled. The follow-on removes a redundant second optimization call.
These changes affect the optimizer; this is no longer a logging-only patch.
The diagnostic reports sampled plane residual, velocity, acceleration,
angular rate and thrust, along with rejection thresholds and optimizer status.
Positive raw plane residual means the sample lies outside that plane; its
magnitude is not necessarily a distance if the normal is not unit length.
These are optimizer samples, not a continuous enclosure or safety proof.

A failed problem can be captured once by explicitly setting
`TRACK_FLY_BACKUP_CAPTURE_FILE` to an output path; optional
`TRACK_FLY_BACKUP_CAPTURE_MIN_X` restricts which failure is captured. The
capture records optimizer inputs and can be used with
`scripts/replay_super_backup.py`. It does not by itself establish a successful
plan or physical flight behavior.
