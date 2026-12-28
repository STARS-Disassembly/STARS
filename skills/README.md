# Code-based skills

A code-based skill removes one kind of component from its start pose and sorts it, without a model call. The five skills here, one per component kind, were written by the model, each from one recorded demonstration of that kind.

## Files

| File | What it is |
|---|---|
| `<kind>.csv` | the skill, one waypoint per row |
| `relative_counts.json` | for each kind, the number of waypoints that move with the start pose |

## The CSV format

The first row is a header and is skipped. Every other row is one waypoint, visited in order. A row with fewer than 14 columns is skipped by the executor.

| Column | Name | Meaning |
|---|---|---|
| 1 | `timestamp` | time since the first waypoint in seconds, not used |
| 2 to 7 | `j0` to `j5` | joint angles of the arm at the waypoint in rad, read but not used for the motion |
| 8 to 10 | `tcp_x`, `tcp_y`, `tcp_z` | position of the tool in the robot base frame in m |
| 11 to 13 | `tcp_rx`, `tcp_ry`, `tcp_rz` | orientation of the tool in the robot base frame as a rotation vector in rad |
| 14 | `gripper_pos` | gripper command from 0 (fully open) to 255 (fully closed) |
| 15 | `skill_id` | not used, 0 in these files |
| 16 | `image_file` | empty in these files. The text `verification_wp` marks a waypoint after which the executor checks the grasp. |

The executor moves the tool in straight lines between waypoints. When the gripper command changes from one row to the next, it sends the new command before the move to the next waypoint.

`relative_counts.json` holds `{"<kind>": n}` for the five kinds. The first `n` waypoints of a kind are relative: the executor moves them with the start pose, so that the first waypoint falls on the pose of the tool at the start and the others keep their pose relative to it. The remaining waypoints are fixed poses in the robot base frame, at the sorting place of the kind. The fixed poses hold for our cell only.

The executor is part of the robot runtime and is not in this repository. [docs/RUNTIME_INTERFACE.md](../docs/RUNTIME_INTERFACE.md) describes what it must do. `rsi.demo_skill` writes a skill from a demonstration of your own ([docs/RSI.md](../docs/RSI.md)).
