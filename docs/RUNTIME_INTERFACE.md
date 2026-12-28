# The interface of the robot runtime

The four entry programs of this repository (`frontier_approach`, `frontier_then_skill`, `frontier_skill_test`, `frontier_then_vla`) hold no driver. They load a second package, the robot runtime, which talks to the arm, the gripper, the cameras and the joystick, and which executes the code-based skills. Our runtime is SEA-VLA. It is not part of this repository. This document says what the programs take from it, so that you can provide the same on your own cell.

Units throughout: metres, radians, seconds. A **pose** is six numbers, the position x, y, z and the rotation vector rx, ry, rz of the tool in the base frame of the robot. **Joints** are the six joint angles of the arm. The gripper is commanded from 0 (open) to 255 (closed) and read back from 0 (open) to 1 (closed). The five component kinds are named `cpu_fan`, `ram`, `connector`, `graphic_card`, `cpu`.

## 1. What the runtime is

One folder with two Python packages, `src` and `scripts`, and a folder `configs`. It contains

- the clients of the robot node (arm and gripper) and of the two camera nodes,
- the joystick agent and the thread that moves the arm with it,
- the return of the arm to a start, and the stops,
- the executor of the CSV skills, with the skill files of the cell,
- what the baseline VLA needs: the client of its policy server and the rollout loop,
- the classes that name the folders of a run and keep its progress.

**Two things of our cell stand in the programs as fixed hashes, and a reader cannot have them.** All four entries accept only our own `configs/home_position.json`, and the two entries with skills accept only our own executor and our own skill files. On another cell you replace these hashes in the code by those of your files (section 3.6). There is no option for it.

## 2. How the programs find it

The folder is named by the environment variable `SEA_VLA_ROOT` or by the option `--donor-root`. Without either it is the folder `SEA-VLA` beside this repository.

| Entry | Arm, gripper, cameras, joystick | Skill executor and skill files | Policy server of a VLA |
|---|---|---|---|
| `frontier_approach` | yes | no | no |
| `frontier_then_skill` | yes | yes, runs the runtime's own skill of the kind | no |
| `frontier_skill_test` | yes | yes, compares a candidate with the runtime's own skill | no |
| `frontier_then_vla` | yes | no | yes |

A run on the robot needs `--live --confirm-hardware` and a terminal with a keyboard. Its files go to `data/frontier_approach/`, or to another folder named by `--output-root`, which must be absolute and not inside the runtime's folder. The model is reached through the Codex CLI and not through the runtime. `frontier_skill_test` uses no model.

These work without the runtime:

- reading and checking the library files in `caliper/`,
- the tests that do not need it (`python -m pytest tests`; the others are skipped),
- the tests of `frontier_approach`, with the small stand-in runtime in `tests/runtime_stand_in/`, whose README gives the command,
- every command `python -m frontier_disassembly.rsi.*`.

`--sim` replaces the devices by simulated ones and still loads the runtime's modules.

## 3. What the entries take from the runtime

### 3.1 Loading

The programs put the runtime's folder first on `sys.path` and import 17 modules by name. A module that cannot be imported, or that comes from another folder, ends the program before any connection (`REFUSED`, exit code 2). All 17 must be there in all four entries, also those that an entry does not use. Where the last column of the table says so, an empty module is enough.

| Module | Needed by |
|---|---|
| `src.comms.robot_node`, `src.comms.camera_node` | all four |
| `src.agents.joystick_agent`, `src.agents.joystick_resolver`, `src.stage_b_pre.teleop_capture` | all four |
| `scripts.run_stage_b_pre_collection` | all four |
| `src.agents.safety`, `src.stage_b_pre.config` | all four |
| `src.stage_b_rollout_eval.eval_plan`, `.eval_writer`, `.eval_runner` | all four; the rollout in `eval_runner` only `frontier_then_vla` |
| `scripts.run_inference` | `frontier_then_vla`; in the others only the name `create_adapter` must exist |
| `src.agents.vla_agent`, `src.stage_b_rollout_eval.eval_feedback` | `frontier_then_vla`; `vla_agent.OpenPIAdapter` also with `--sim`; otherwise an empty module is enough |
| `scripts.run_stage_b_rollout_eval`, `src.stage_b_pre.inference_runner`, `src.stage_b_pre.schemas` | loaded and hashed, not used; an empty module is enough |

The two skill entries also need `src.skills.csv_skill_executor` and the pose functions it uses (section 5).

### 3.2 All four entries

**Clients**

| Name | Call | What it must be |
|---|---|---|
| `robot_node.ZMQClientRobot` | `(port=, host=)` | client of the robot node, section 4.1. The programs open one for commands and one for reading the state, and a new one for each emergency stop. |
| `camera_node.ZMQClientCamera` | `(port=, host=, camera_name=)` with `"wrist"` and `"base"` | client of a camera node, section 4.2. `base` is the side camera. |

**Joystick.** It is opened when the operator first moves the arm by hand, for a new start, a reference start pose, a success region, the workspace volume or the clearance height.

| Name | Call | What it must do |
|---|---|---|
| `joystick_resolver.load_mapping`, `.resolve_left_right` | `(path of configs/joystick_mapping.json)` | find which stick is left and which is right. An exception means that the joystick is refused, and the arm does not move. |
| `joystick_agent.JoystickAgent` | `(button_map_path=)` | start and calibrate the sticks. The programs wait 3.5 s until `calibration_complete` is true, or, if there is no such attribute, until `_left_center` has changed. |
| | `reload_button_map(path)`, `reset_motion()`, `close()` | change the button map; forget the motion so far; close |
| | `_poll_once()` | `None`, or a pair whose first entry is the event. Three events are used: `finish_recording` (the pose is taken), `home_and_save` (the arm goes to the home), `interrupt` (the program halts). The programs' messages call the first two buttons R34 and L34. |
| `teleop_capture.TeleopCaptureController` | `(agent, robot)`, `set_active(True or False)` | turn the sticks into tool velocities. `set_active(False)` stops the arm. |
| `teleop_capture.TeleopThread` | `(controller)`, `start()`, `stop()`, `join(timeout=)`, `is_alive()`, `last_error` | a `threading.Thread` that runs the controller. The programs do not go home while one is alive. |

**Motion**, all in `scripts.run_stage_b_pre_collection`

| Name | What it must do |
|---|---|
| `_move_home_with_event(obj)` | the return to a start. `obj` has `robot`, `obs_client`, `home_joints` (6) and `home_gripper` (0 to 255). If the arm is already there within the two tolerances below, nothing moves. Otherwise: lift the tool by `POST_TRIAL_LIFT_Z_M` straight up, move the joints to `home_joints`, set the gripper to `home_gripper`. If the lift fails, raise an exception and do not move the joints. |
| `POST_TRIAL_LIFT_Z_M` | the lift, 0.10 m in ours. It must be read at the time of the call, since the programs replace it by a smaller value where the full lift would go above their height limit. |
| `HOME_JOINT_TOL_RAD`, `HOME_GRIPPER_TOL` | when the arm counts as at a start; 0.02 rad and 12 of 255 in ours |
| `TELEOP_GRIPPER_SPEED` | speed of the gripper under the joystick, 80 of 255 in ours |
| `LiveCollector._full_stop(obj)` | every stop of the client, one after the other, each also after a failure of the one before |
| `LiveCollector._release_servo_mode_for_handoff(obj)` | end joint servoing (`servo_stop`) before another kind of motion; must do no harm when nothing is servoing |
| `LiveCollector._stop_after_model_rollout(obj, stop_source)`, `._passive_policy_stop_settle(obj)` | the gentle stop, after a rollout of the VLA and after a fault |

The four `LiveCollector` functions are taken from the class and bound to an object that has `robot`, `obs_client`, `cameras`, `safety`, `args.model_type`, `home_joints` and `home_gripper`. No `LiveCollector` is created.

**Records**

| Name | Call | What it must be |
|---|---|---|
| `config.COMPONENT_SEQUENCE` | | the five kinds in the order of the menu |
| `config.TASK_INSTRUCTIONS` | | a dictionary from kind to the sentence for the VLA (`frontier_then_vla`) |
| `safety.SafetyMonitor` | `()` | the step limiter of the VLA; created in every session |
| `safety.session_joint_execution` | `(mode, monitor)` | a dictionary that describes the limiter, for the records. It may be missing, except in `frontier_then_vla` with its default mode `coordinated`. |
| `eval_plan.ModelSpec` | keywords `model_id`, `checkpoint_path`, `server_host`, `server_port`, `notes`, `model_type`, `unnorm_key`, `openpi_base` | a dataclass with these fields |
| `eval_plan.EvalTrialSpec` | keywords `run_id`, `model_id`, `config_id`, `component`, `trial_index`, `component_index`, `global_index` | a dataclass with these fields and the property `eval_trial_id`, one text per trial |
| `eval_plan.EvalProgressTracker` | `(path)` | the progress file of a run |
| `eval_writer.RolloutEvalWriter` | `(output_root, run_id)` | creates `<output_root>/run_<run_id>`. Members: `run_dir`, `run_id`, `model_dir(model_id)`, `trial_dir(trial)` = `<run>/<model>/<config>/<kind>/trial_NNN`, `progress_path()`, `save_models_registry([ModelSpec])`, and for the VLA `save_trial(...)`. |
| `eval_runner.RolloutEvalConfig` | the settings of a VLA rollout as keywords (`experiment_a.main`) | a dataclass with `to_dict()`. The program refuses to start if a value comes back changed. |

### 3.3 `frontier_then_skill`

`LiveCollector._build_skill_executor(obj)` returns the executor for `obj.robot` and `obj.obs_client` with the runtime's own skill files (section 5). The working directory is the runtime's folder while it is built and while it runs. After a successful approach the program calls `execute` once.

### 3.4 `frontier_skill_test`

The same executor. The program then creates a second one of the same class with the files of the candidate:

`CSVSkillExecutor(skill_csvs={kind: path}, robot_client=, obs_client=, relative_counts={kind: n}, execution_configs=, move_speed=)`

and refuses it if the acceleration, the execution settings or the grasp threshold are not those of the first. Section 6 describes the test.

### 3.5 `frontier_then_vla`

The policy server is expected at 127.0.0.1, port 8000 (`--policy-host`, `--policy-port`).

| Name | Call | What it must do |
|---|---|---|
| `run_inference.create_adapter` | `(args)` with `server_host`, `server_port`, `model_type`, `openpi_base`, `unnorm_key`, `image_size`, `fps`, `max_steps`, `open_loop_horizon`, `inference_obs_mode`, `inference_obs_max_wait_ms`, `joint_execution_mode`, `probe` | return the adapter below |
| adapter | `infer(obs, prompt)` | ask with the side image, the wrist image, the state and the sentence only. It is used once, as a check: a server of a three-view model must refuse such a request with an error that names `observation/wrist_roi_image`. |
| | `apply_action(action, obs, robot, safety)` | limit the step and send one action with `robot.command_joint_state` |
| | `open_loop_horizon`, `policy` | the number of actions carried out per request; the client of the server |
| `adapter.policy` | `infer(request)` | a dictionary with `actions`, an array of n rows of 7: six absolute joint angles and the gripper from 0 to 1. The request has `observation/image`, `observation/wrist_image` and `observation/wrist_roi_image` (256 x 256 x 3, `uint8`), `observation/state` (six joints and the gripper, `float32`) and `prompt`. |
| | `get_server_metadata()`, `close()` | a dictionary, which may be empty; it must not change during a session |
| `run_inference.get_obs` | `(obs_client, cameras, obs_mode=, max_wait_s=)` | one observation with `base_rgb`, `wrist_rgb`, `joint_positions`, `gripper_position` |
| `run_inference.build_frame` | `(obs, cameras, image_size)` | one frame of the record |
| `vla_agent._resize_rgb` | `(image, 256)` | the resized image |
| `vla_agent.VLAAgent` | `(adapter, fps, prompt, task=kind, safety_monitor=)`; `STOP_PARAMS` | the stop rule of the VLA. `STOP_PARAMS[kind or "default"]["grip_thresh"]` is the gripper value above which an action means stop. |
| `eval_runner.HardwareHandles` | `(robot=, obs_client=, cameras=, safety_monitor=, home_joints=, home_gripper=)` | a container of these |
| `eval_runner.RolloutEvalRunner` | keywords as in `experiment_a._build_runner`; `_run_one_trial(trial, model, move_home_before=False)` | the rollout loop: observe, ask, apply, until a stop; then stop the arm, ask the label, save. It returns `model_stop_token`, `manual_stop`, `timeout` or `unsafe_abort`. |
| `run_stage_b_pre_collection._build_query_diag_fn_for_test` | `()` | a function that adds diagnostics to a request's record |
| `eval_feedback.EvalFeedback` | `(label=, note=, operator=, auto_assigned=)`; `UNCERTAIN_LABEL`, `UNSAFE_ABORT_AUTO_LABEL` | the label of a rollout |

### 3.6 Files in the runtime's `configs/`

| File | Format | Used by | Another content |
|---|---|---|---|
| `home_position.json` | `joints_rad`: six numbers; `gripper_pos`: 0 to 255 | all four | **refused** before any connection |
| `button_mapping.json`, `button_mapping_stage_b_correction.json` | your own; the programs pass only the path to the joystick agent. The second is active while the arm is moved by hand. | all four | accepted, the hash is recorded |
| `joystick_mapping.json` | your own; only the path is passed to the resolver | all four | accepted, the hash is recorded |
| `skills/<kind>.csv` | see `skills/README.md` | the two skill entries | **refused** |
| `skills/relative_counts.json` | `{"<kind>": n}` for the five kinds, the number of waypoints that move with the start pose | the two skill entries | **refused** |
| `skills/execution_config.json` | settings per kind, and `_default` for all: `blend_radius_m`, `first_seg_slow_n_wps`, `first_seg_slow_speed_mps`, `grasp_settle_s`, `first_absolute_use_movej`, and for the grasp check, which the entries switch off, `verify_at_wp_idx` and `grasp_threshold`. Other keys that begin with `_` are comments. | the two skill entries | **refused** |

Where the hashes stand:

- `EXPECTED_HOME_SHA` in `src/frontier_disassembly/experiment_a.py`, the sha256 of `home_position.json`.
- `SKILL_ASSET_SHA256` in `src/frontier_disassembly/experiment_a_skill.py`, ten files: the executor `src/skills/csv_skill_executor.py`, `scripts/run_stage_b_pre_collection.py`, the five skill files, `relative_counts.json`, `execution_config.json` and `home_position.json`.

A mismatch prints the file and ends the program with exit code 2. There is no fallback. The two skill entries also refuse if the loaded executor does not hold exactly the five kinds, or if its waypoints and counts are not those of the files.

The files of the 17 modules and the four files at the top of the table are hashed at the start and at the end of a session. No fixed value is required for the modules. `run_manifest.json` says whether anything changed in between.

## 4. The nodes

The programs see only the client classes. The transport behind them is yours. Ours is described here because the default ports belong to it.

### 4.1 Robot node

ZeroMQ request and reply. A request is a pickled dictionary `{"method": name, "args": {...}}`, the reply is the pickled result, and an error at the client raises an exception. Unpickling executes what it receives, so these ports belong on the loopback address or a closed network. Two servers run beside each other: commands on port 6000 (`--robot-port`), and a read-only one for the state on port 6002 (`--obs-port`), which goes on answering while a command runs. The host is 127.0.0.1 unless `--robot-host` says otherwise.

| Method | Arguments | Returns or does |
|---|---|---|
| `get_observations` | | a dictionary: `joint_positions` (the first six are the joints), `gripper_position` (the first is 0 to 1); for the VLA also `ee_pos_quat` (position, quaternion x y z w); optional `obs_timestamp` |
| `get_observations_at` | `target_time` | the same, nearest to that time (VLA) |
| `get_tcp_pose_raw` | | the pose |
| `get_joint_state` | | six joints and the gripper (skill executor, VLA) |
| `move_linear` | `pose`, `speed`, `accel`, `asynchronous` | straight move of the tool. With `asynchronous=True` it returns at once, and the server must answer `get_tcp_pose_raw` and `stop_linear` while the arm moves. With `False` it returns when the move is over. |
| `move_linear_path` | `path`, `asynchronous` | straight moves blended into one path; each point has nine numbers: the pose, speed, acceleration, blend radius (skill executor) |
| `move_joints` | `joints`, `speed`, `accel` | joint move; returns when it is over |
| `set_gripper`, `set_gripper_speed` | `pos`; `speed` | 0 to 255 |
| `command_cartesian_velocity` | `velocity` (6), `acceleration`, `time_running`, `gripper_vel` | tool velocity (joystick) |
| `command_joint_state` | six joints and the gripper | one step of joint servoing (VLA) |
| `servo_stop` | | end of joint servoing |
| `speed_stop`, `stop_linear`, `stop_joints` | | stop a velocity motion, a straight move, a joint move |
| `close` | | close the client; not a request |

How the entries move the arm:

- One move of a decision is one `move_linear` at 0.05 m/s and 0.1 m/s². The program reads the pose 50 times a second. The move has arrived within 0.2 mm and 0.003 rad. A stop is sent only after a key, or when the move takes 3 s longer than expected.
- The arm has settled when the joints change by less than 0.002 rad over three readings and at least 0.1 s. After 3 s without that the program halts.
- `s` during a move sends `stop_linear`. `q` sends `stop_linear` and then `LiveCollector._full_stop` on the same client. After Ctrl+C or a fault the program opens a new client, calls `speed_stop`, `stop_linear`, `stop_joints`, and reports for each whether it was delivered. After `q`, Ctrl+C or a fault it halts without a return to the start.

**A stop from the program can act only if the server answers.** In our runtime the command server answers nothing while a move runs that returns only at its end. These are the lift and the joint move of a return to a start, and the joint move in the skill of the graphics card. During them only the physical emergency stop acts at once. Our client has no `stop_joints` either, and the third call is reported as failed. If you write your own node, let it answer the stops during every motion. Keep the physical emergency stop within reach in any case.

### 4.2 Camera nodes

ZeroMQ publish and subscribe, one node per camera, about 30 frames a second: the wrist camera on port 5000 (`--wrist-camera-port`) and the side camera, called `base`, on port 5001 (`--base-camera-port`). The host is 127.0.0.1 unless `--camera-host` says otherwise. A message is a pickled `(time, image, depth)`. The client keeps the newest one.

`read(img_size=None)` returns that triple. The image is 720 x 1280 x 3, `uint8`, RGB. The programs cut a fixed rectangle out of the wrist image and refuse another size. The time is in seconds on the clock of the computer that runs the program, and 0 before the first frame. The programs use a frame only if it is newer than the moment the arm settled, and halt if none comes within 2 s. The depth is not used.

## 5. The skill executor

`execute(name, trigger_tcp_raw=pose, interrupt_event=event)` runs one skill once and returns `(completed, info)`. The format of a skill file is in `skills/README.md`. One call of ours does the following:

1. It takes the pose at the trigger and computes the transform that puts the first waypoint there. The first `n` waypoints (`relative_counts.json`) are moved by it, the others stay fixed in the base frame.
2. It splits the waypoints wherever the gripper command changes. Before each part it sends the gripper command. If that command has changed and closes the gripper (above 100), it waits `grasp_settle_s` before the arm moves.
3. The first part runs as one blended path, with the first `first_seg_slow_n_wps` waypoints at `first_seg_slow_speed_mps`. Every later waypoint is one straight move at 0.15 m/s and 0.04 m/s², which has arrived within 2 mm and 0.02 rad. A move that has not arrived after 30 s is ended, and the skill goes on.
4. For a kind with `first_absolute_use_movej`, one joint of the arm is turned to its value in `home_position.json` before the first fixed waypoint.
5. It clears `interrupt_event` at the start and reads `interrupt_event.is_set()` during every move. When it is true, it sends `stop_linear` and returns `(False, info)`. The event is the program's own object, and reading it is what reads the operator's keys. An executor that does not read it cannot be stopped with `s` or `q`.
6. At the end it sends the last gripper command again and returns `(True, info)`. This says that the motion is complete, not that a part was grasped or placed.

The entries use more than `execute`. They switch off the runtime's own grasp and drop checks, and compare the loaded skills with the files. An executor of your own therefore needs:

| Member | What it is |
|---|---|
| `execute` | a Python function that calls `_segment_by_gripper` of its own module by name. The entries bind it again with a version of that function that marks no part for the grasp check. |
| `available_skills` | the names of the loaded skills |
| `_skills` | per kind the list of waypoints, each with `joints`, `tcp_pose`, `gripper_pos`, `is_verification` |
| `_relative_counts`, `_exec_configs`, `_default_exec_config`, `_grasp_thresholds`, `_move_speed`, `_move_accel` | the settings above |
| functions of its module: `load_skill_csv(path)`, `_segment_by_gripper(...)` | the reader of a file; the split at the gripper changes, whose parts have a field `has_verification` |
| functions of its module: `pose6d_to_homogeneous`, `homogeneous_to_pose6d`, `align_pose6d_rotvecs` | pose to 4 x 4 matrix, the reverse, and the choice of equal rotation vectors without jumps along a list of poses |

## 6. The skill test

`python -m frontier_disassembly.frontier_skill_test --live --confirm-hardware --kind <kind> --candidate <folder>/<kind>` runs a new skill file from several starts within the success region. No model is asked. The candidate is a folder with the name of the kind, as `rsi.demo_skill` writes it. It holds `<kind>.csv`, `relative_count.json` with `{"<kind>": n}`, and `manifest.json` with the `kind` and, under `files`, the sha256 of the other two. The files in `skills/` are not in this form. To test one of them, put it into such a folder. The test works as follows.

**Before it starts.** The hashes in the candidate's `manifest.json` must equal its files, every row must have at least 14 numbers, and `relative_count` must lie between 1 and the number of rows. Then the operator teaches or reuses the reference start pose of the part. A taught volume of the workspace and a taught clearance height must exist, and the arm must stand at or above that height.

**The seven starts.** Number 1 is the centre of the success region. Numbers 2 to 7 are the ends of the region along x, y and z of the reference start pose: x−, x+, y−, y+, z−, z+. The lowest start is not deeper than 4.9 mm below the reference start pose, since the floor is at 5 mm. A start that lies outside a region with an outline (the CPU) is not offered.

**The comparison with a hand-made skill.** Before anything moves, the program computes the path of the candidate and the path of the runtime's own skill of the kind from the same start, and refuses the candidate if

- a point is more than 20 mm to the side of the other path, or more than 3 mm below its lowest point there,
- a point leaves the outline of the taught volume, or is more than 0.80 m from the axis of the base,
- a point is above the height limit, or turned more than 100° from the home,
- the gripper never opens after a grasp, is not open at the end, or opens at a place more than 20 mm from where the other skill opens it.

A refusal is written down and nothing moves. **A new cell has no hand-made skill, and then this entry does not start.** You first teach one skill per kind by hand, put the files into the runtime's `configs/skills/`, and enter their hashes (section 3.6). The test then says whether a candidate stays close to your own skill. It cannot check a first skill.

**The keys**

| When | Keys |
|---|---|
| menu | Enter = the next start, 1 to 7 = that start, g = teach or reuse the reference start pose, j = a new start with the joystick, 0 = end |
| before each of the two moves to the start and before the skill | Enter = go, a = go, and do not ask before the second move (the skill is always asked), n = no, the trial ends, q = halt |
| while the arm moves | s = stop, q or Ctrl+C = emergency stop |
| after the skill | Enter = the arm returns, 0 = it stays and the program halts |
| result | 1 = off the board and in its place, 2 = off the board but not in its place, 3 = still on the board; then a note, which may be empty |

**The files**

| File | Fields |
|---|---|
| `<run>/skill_test/<config>/<kind>/trial_NNN/skill_test.json` | `schema`, `eval_trial_id`, `run_id`, `config_id`, `kind`, `candidate`, `golden` (the reference start pose), `region`, `start`, `session_start`, `clearance`, `volume_id`, `floor_z`, `planned_skill`, `legs` (the moves to the start), `gripper`, `at_start_vs_G`, `before_views`, `skill`, `outcome`, `wall_time_s`, `error` |
| `skill_test_outcome.json`, same folder | `schema`, `eval_trial_id`, `kind`, `csv_sha256`, `start`, `skill_outcome`, `reset`, `arm`, `views`, `settle`, `key`, `removed`, `sorted`, `note`, `input_closed`, `interrupted`, `operator_prompt`, `time` |
| images, same folder | the side view, the wrist view and its fixed crop before the skill and after it |
| `<run>/candidate/` | the three files of the candidate |
| `<run>/skill_test_summary.json` | `schema`, `kind`, `csv_sha256`, `relative_count_sha256`, `mode`, `output_root`, `attempts` (one line per trial), `unreadable`, `written_at` |

## 7. Checklist

To run this on your own cell you provide

1. a folder with the packages `src` and `scripts` and the 17 modules of section 3.1, named by `SEA_VLA_ROOT`;
2. a robot client with the methods of section 4.1, for an arm with six joints and a gripper commanded from 0 to 255, with a second connection that answers while the arm moves;
3. two camera clients, wrist and side, with images of 1280 x 720 and the time of the same computer;
4. a joystick agent with its thread, which you need to teach poses;
5. the return to a start and the stops of section 3.2;
6. `configs/home_position.json` with your home pose, and its hash in `EXPECTED_HOME_SHA`;
7. for the skill entries: the executor of section 5, one hand-made skill file per kind with `relative_counts.json` and `execution_config.json`, and the ten hashes in `SKILL_ASSET_SHA256`;
8. for `frontier_then_vla`: the policy server and the modules of section 3.5.

You also check the numbers of our cell that stand in the programs:

| What | Where | Ours |
|---|---|---|
| what the model is told about the cameras, the jaws and the tool | `CELL_FACTS` in `frontier_approach.py` | our two cameras and our gripper |
| rectangle cut out of the wrist image | `WRIST_ROI_BBOX_XYXY` in `experiment_b_roi.py`, and the same numbers in `CELL_FACTS` | x 555 to 1180, y 95 to 450 |
| limits of a move | `LIMITS` in `frontier_approach.py` | among others 0.30 m per move, 0.80 m from the axis of the base, 0.45 m to the side of the home, 0.08 m above the home |
| height at which the cable of the wrist camera ends | `CABLE_LIMIT_Z_M` in `frontier_approach.py` | 0.404 m |
| gripper opening of each kind at the start pose | `gripper_raw` in `configs/experiment_b.json` | 76 to 227 |
| success regions | taught on the cell (menu key r), stored in `data/success_regions/<kind>/`; without a taught one the program judges by the ranges in `configs/experiment_b.json`, which are not those of Table I | `regions/`, as in Table I of the paper; the programs do not read this folder |
| fixed waypoints of the skills | the rows of `skills/<kind>.csv` after the first n, with n from `skills/relative_counts.json` | the sorting places of our cell |

The versions of CALIPER in `caliper/` were also written on our cell. Their routines and notes name distances, headings and image directions that hold for our cameras and our gripper.
