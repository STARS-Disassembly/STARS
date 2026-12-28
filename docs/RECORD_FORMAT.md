# The files of the offline steps

The commands of `frontier_disassembly.rsi` read the trial records that `frontier_approach` writes. With records of the same form they work for another robot program. This page lists the fields they read and the files they write. All files are JSON. Lengths are in metres unless a name ends in `_mm`. Poses are `[x, y, z, rx, ry, rz]` with a rotation vector in radians, in the robot base frame. Times are Unix seconds.

## A trial

```
<runs>/run_<id>/astra/<config>/<kind>/trial_NNN/
    frontier_trial.json          the record
    step_00_side.png, ...        the images that were sent
    operator_verdict.json        the operator's verdict (read by count)
    frontier_post_trial.json     the model's turns after the trial (read by audit_rebuild)
```

The folder names matter: `<kind>` is a component kind of the config, and `NNN` is the number that `cases --new RUN:FIRST-LAST` counts.

### Fields of `frontier_trial.json`

| Field | cases | replay | revise | keep | count |
|---|---|---|---|---|---|
| `kind`: "trial", or another word for an episode that is none | x | | | | x |
| `component`: the component kind | | x | x | x | x |
| `outcome`: "done", "defer", "decision_limit" and "budget_exhausted" are ends by the trial's own decisions | x | | | | x |
| `information.library_version`, `.frozen`: the version is null when the trial had no library, and `cases` then leaves it out | x | | x | | x |
| `information.decision_limit` | x | | x | | |
| `information.board.direction_deg` (optional): the board's heading | | | x | | |
| `instructions`, `preamble[]`: the texts at the beginning of the trial, see below | | x | x | | |
| `budget`: moves allowed in the trial | | x | | | |
| `limits.floor_below_G_m`: how far the safety floor lies below the taught start pose | | | x | | |
| `steps[]`: one entry per decision, see below | x | x | x | x | x |
| `bounds_base_m`: the limits of a move, see below | x | x | x | x | x |
| `clearance_told.told_z`, `.taught_z` (optional): the clearance height the trial was told, and the one the operator taught. Without them, `bounds_base_m.clearance_z` is both. It is null when none was taught, and `cases` then leaves the trial out | x | | x | | x |
| `G_evaluator_only.tcp_pose`: the reference start pose, taught by hand | | x | x | x | x |
| `G_evaluator_only.id`, `.measured_at`: which teaching it is | x | | | | x |
| `start_measured.measured_at` | x | | | | x |
| `final_measured.tcp_pose`: where the gripper ended | | | x | | x |
| `final_vs_G`: the error of that pose; without it a trial is left out | x | | | | x |
| `success_region`: `shape` ("box" or "prism"), `bounds_mm` with `x`, `y`, `z` as `[low, high]`, and for a prism its outline seen from above, `outline_mm` | | x | x | x | x |
| `rotation_limits_deg.yaw`, `.tilt` | | x | x | x | x |

`replay` reads the reference start pose only after the reply came, to judge it. It is never in the text.

`audit_numbers` also reads `start_measured.tcp_pose`. `audit_split` also reads `final_vs_G`. `audit_rebuild` also reads `information.library_sha256`, the hash of the library file the episode was given: with it the base of a practice version is found.

**`preamble[]`** is a list of lines. The first is the goal of the trial. The line that begins with `LIBRARY (version` holds the library, and the line that begins with `LESSONS:` the lessons. `replay` puts the given library in the place of the first and the words for "no lessons" in the place of the second. The lines that begin with `YOUR ITEM` and `BOARD MEMORY 2` are optional. `revise` takes the description of the part and of the board from them.

**`steps[]`**, one per decision:

| Field | Meaning |
|---|---|
| `step`, `observation_id` | the number from 0, and the name of the observation in the texts |
| `measured.tcp_pose`, `measured.gripper_raw` | the robot state at the observation |
| `text_sent` | the whole text of the turn; the first begins with the preamble |
| `images_sent[]` | side view, wrist view, crop of the wrist view, in this order. An image is looked for beside the record first, by its file name |
| `decisions_offered[]` | the decisions the model could choose from |
| `reply` | `decision` ("MOVE", "SKILL", "DONE" or "DEFER"), `translation_m`, `rotation_rotvec_rad`, `skill_name`, `skill_args[]` (`name`, `value`), `skill_max_moves`, `reason`, `then_done` |
| `skill` | for a routine: `computed_moves[]`, `max_moves`, `moves[]` (`measured.tcp_pose` before the move, `move`, `refused`), `refused`, `error` |
| `refused` | why the controller refused a single move |
| `library_turns[]` (optional) | library revisions written during an exploration, read by `audit_rebuild` |

**`bounds_base_m`**: `floor_z`, `ceiling_z`, `home_xy`, `home_tcp`, `floor_rule` (the words of a refusal by the safety floor), `clearance_z`, and optionally `floor_allows_up` and `volume`.

### The two files beside it

- `operator_verdict.json`: `verdict` is "success", "failure" or null.
- `frontier_post_trial.json`: `turns[]` with `kind`, `reply` and `problems`. A turn of the kind "library" without problems is a revision of the library by online practice.

### Before you share records

These fields hold private data, and no command reads them. Remove them before you give records to others: `thread_id`, every `turn_id`, `information.knowledge_dir`, `information.astra_input_check.rollout`, `success_region.path`, `bounds_base_m.volume.path`. The entries of `images_sent[]` are absolute paths. Their file names are enough when the images lie beside the record.

## A library

`<folder>/library/vNNN.json`. The highest number is the current version. `notes` is one text with its paragraphs separated by empty lines. `skills[]` are the routines, each with `name`, `description`, `params[]`, `code` and `example_args[]`. `source` says how the version was made. After an offline update, `source.consolidation` names the base and, for each answer, the hash of its `turns.json`. `audit_rebuild` builds the version again from these. The two files in `caliper/` come without the replies, so `audit_rebuild` cannot rebuild them.

## What the commands write

No command writes over a case file, a replay, an answer, a verdict or a library. `revise` and `demo_skill` refuse a folder that holds an answer, `assemble` refuses a folder that exists, and `replay` skips a trial that has a result and refuses a folder with replays of another library. Only the texts of `keep --finding` and `--dry` are written anew each time.

**Case file** (`cases`): `kind`, `sessions[]`, `left_out[]` (`dir`, `reason`). A session has `id`, `group` ("new", "earlier_1", ...), `library_version` (null for online practice), `goal_id`, `goal_measured_at`, `note`, and `trials[]` (`dir`, `split`: "shown" or "held_out"), in time order.

**Replay folder** (`replay`): one file `<run>__<config>__<kind>__<trial>.json` per trial.

| Field | Meaning |
|---|---|
| `trial_dir`, `component` | the trial |
| `kdir`, `library_version`, `library_sha256` | the library it was replayed with |
| `model`, `effort`, `service_tier` | who was asked |
| `reply` | the decision, in the form of `steps[].reply` |
| `computed_moves[]`, `moves[]` | the moves the decision asks for, and those the controller would carry out |
| `refused`, `skill_error` | why it ended early, else null |
| `final_tcp`, `error`, `inside` | the pose it would reach, its error against the reference start pose, and the verdict |
| `elapsed_s`, `context_compactions` | about the request |

A replay with a refused move or a failed routine is not inside, while a robot trial is judged at the pose where the arm stayed; in both, for a kind with `refused_descent_counts`, a last descent refused by the safety floor counts as inside when the pose it aimed at is inside.

`served.jsonl` beside them has one line per thread, with the model that was asked for and the one that the client names.

**Answer folder** (`revise`): `turns.json` (every attempt with `text_sent`, `images`, `reply`, `problems`; after a start that was cut off, `attempt` begins at 1 again), `split.json` (the trials shown and held out), and `kdir/library/` with the base and the revised library.

**Verdict** (`keep --out`): `kind`, `kept`, `failed[]`, `rule`, `region` (the one given with `--region`, else null: each trial by its own record), `counts` (group, then all, shown and held out, each as `[base, answer, n]`), `base` and `answer` (version and hash of the two libraries), `trials[]`.

**`COPY.json`** (`assemble`): `library`, `base`, and `taken[]` with the answer folder, its `keep.json`, their hashes, and the paragraphs and routines changed.

**`FROZEN.json`** (`freeze`): `frozen_at`, `note`, `version`, and the hashes of the library (`library`), the programs (`program`), the active success regions (`regions`) and the config that gives the region of a kind for which none was taught (`config`).

`turns.json`, `COPY.json`, the case file and the replays hold paths of your machine. Look through them before you share them.

## The demonstration for `demo_skill`

`<work>/demo_ram/demo.json`, with `side_NNNN.png` and `wrist_NNNN.png` beside it for every frame in `image_frames`:

| Field | Meaning |
|---|---|
| `episode` | a name, written into the manifest |
| `fps`, `t0_unix` | the frame rate, and the time of frame 0 |
| `image_frames[]` | the frames that have images |
| `rows[]` | one per frame, from 0 without a gap: `frame`, `t` (seconds from frame 0), `tcp_pose`, `joint_positions` (six, in radians), `gripper_pos` |

The demonstration begins at the start pose and ends after the part was released at the sorting place.

From the summary of the skill test, `skill_test_summary.json`, the command reads `csv_sha256` (the skill that was tested) and `attempts[]`: `start.name`, `start.offset_mm`, `operator.key` ("1" off the board and in its place, "2" off the board but not in its place, "3" still on the board), `operator.note`, `skill_outcome`, `operator.views.side` and `.wrist` (the file names of the views taken after the skill), and `record`, the path of the test's record. The views lie beside that record.
