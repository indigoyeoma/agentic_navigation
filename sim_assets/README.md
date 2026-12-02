# sim_assets: what the Gazebo runner's own scenes need

Used by `scripts/gazebo_scenes.py` (`bash scripts/run_gazebo.sh <dir> --course hidden_person ...`). Taken from the
user's reference simulation in `../simulation/` (an x86 / ROS Jazzy project, kept there unchanged as the reference):

| Here | From | Notes |
| --- | --- | --- |
| `models/person_standing/` (mesh, textures, `model.sdf`, `model.config`) | `simulation/gazebo_models_person/person_standing/` | The standing person: **Marina Kollmitz, Open Robotics gazebo_models, CC BY 3.0** (`LICENSE`, copied from `simulation/gazebo_models_person/LICENSE`; `README.upstream.md` is that repository's README). Unchanged. |
| `gui/hidden_person_focus.config` | `simulation/rea_super_sim/gui/hidden_wall_focus.config` | The Gazebo window's viewpoint (`--gui`): an observer camera between the start and the block. Unchanged. |

The scene's geometry (the dark block, the person's place and collider, the green arena) is rebuilt in
`scripts/gazebo_scenes.py` with the numbers of `simulation/hidden_person_shell_world.py` (`square_block=True`) and
`simulation/research_green_arena.py`.
