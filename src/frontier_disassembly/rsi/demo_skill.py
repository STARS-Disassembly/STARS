"""The code-based skill of one component kind: written by the model from one demonstration, and written again from its tests on the robot.

usage: python -m frontier_disassembly.rsi.demo_skill KIND DEMO_DIR OUT_DIR
       python -m frontier_disassembly.rsi.demo_skill KIND DEMO_DIR OUT_DIR --previous LAST_OUT_DIR --tests skill_test_summary.json

DEMO_DIR/demo.json is {"episode", "fps", "t0_unix", "image_frames": [frame], "rows": [{"frame", "t", "tcp_pose" (m, rad), "joint_positions",
"gripper_pos"}]}, with side_NNNN.png and wrist_NNNN.png beside it for every image frame. The start poses the skill must work from are the
kind's active success region. The model chooses frames of the demonstration as waypoints; an answer that cannot be run is sent back, up
to three attempts in all. The second form adds the last skill and, from the summary that frontier_skill_test wrote about it, the outcome
of each test with its last side view and its last wrist view; when every tested start succeeded, nothing is asked. The instructions
(rsi/texts/demo_skill.txt) name this cell's arm, gripper and executor: edit them for another cell.

Writes OUT_DIR/turns.json, OUT_DIR/<KIND>.csv in the executor's format, OUT_DIR/relative_count.json (how many waypoints move with the
part) and OUT_DIR/manifest.json. `frontier_skill_test --candidate OUT_DIR` takes the folder when its name is KIND."""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from . import common as C

STEP = 3  # the table gives every 3rd frame and the last
MAX_WAYPOINTS = 30
HEADER = ["timestamp", "j0", "j1", "j2", "j3", "j4", "j5", "tcp_x", "tcp_y", "tcp_z", "tcp_rx", "tcp_ry", "tcp_rz", "gripper_pos", "skill_id", "image_file"]
KEYS = {"1": "the part is off the board and in its place", "2": "the part is off the board, but not in its place", "3": "the part is still on the board"}
WAYPOINT = {"type": "object", "additionalProperties": False, "required": ["frame", "anchor", "gripper", "does"],
            "properties": {"frame": {"type": "integer"}, "anchor": {"type": "string", "enum": ["start", "base"]},
                           "gripper": {"type": "integer"}, "does": {"type": "string"}}}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["waypoints", "notes"],
          "properties": {"waypoints": {"type": "array", "items": WAYPOINT}, "notes": {"type": "string"}}}


def request(kind: str, demo_dir: Path, demo: dict[str, Any], cfg: dict[str, Any], bounds: dict[str, Any]) -> tuple[str, list[Path]]:
    """(text, images) of the request from the demonstration."""
    rows, entry = demo["rows"], cfg["kinds"][kind]
    table = ["frame t_s x_mm y_mm z_mm rx ry rz jaw"]
    for r in rows:
        if r["frame"] % STEP == 0 or r["frame"] == len(rows) - 1:
            xyz, rot = (" ".join(f"{1000 * v:.1f}" for v in r["tcp_pose"][:3]), " ".join(f"{v:.4f}" for v in r["tcp_pose"][3:]))
            table.append(f"{r['frame']} {r['t']:.2f} {xyz} {rot} {r['gripper_pos']}")
    images = [(n, cam) for n in demo["image_frames"] for cam in ("side", "wrist")]
    text = C.texts("demo_skill.txt")["request"].format(
        kind=kind, part=entry["part"], executor_note=f"\n{entry['executor_note']}" if "executor_note" in entry else "",
        **{a: f"from {lo:+.1f} to {hi:+.1f} mm" for a, (lo, hi) in bounds.items()},
        last=len(rows) - 1, seconds=rows[-1]["t"], fps=demo["fps"], step=STEP, n_rows=len(table) - 1, table="\n".join(table),
        n_images=len(images), images="\n".join(f"{i}. frame {n}, {cam} camera" for i, (n, cam) in enumerate(images, 1)))
    return text.rstrip(), [demo_dir / f"{cam}_{n:04d}.png" for n, cam in images]


def tests_block(previous: dict[str, Any], attempts: list[dict[str, Any]], n_before: int) -> tuple[str, list[Path]]:
    """(text, images) about the skill as it is and its tests; the images are numbered on after the ``n_before`` of the demonstration."""
    rows, images = [], []
    for a in attempts:
        views = {cam: Path(a["record"]).parent / a["operator"]["views"][cam] for cam in ("side", "wrist")}
        rows.append({"start": a["start"]["name"], "start_offset_mm": a["start"]["offset_mm"], "result": KEYS[a["operator"]["key"]],
                     "operator_note": a["operator"]["note"], "executor": a["skill_outcome"],
                     "images": {cam: n for n, cam in enumerate(views, n_before + len(images) + 1)}})
        images += views.values()
    text = C.texts("demo_skill.txt")["previous"].format(waypoints=json.dumps(previous["waypoints"]), n_images=len(images),
                                                        tests="\n".join(json.dumps(r) for r in rows))
    return text.rstrip(), images


def check_reply(reply: dict[str, Any], n_frames: int) -> list[str]:
    """What keeps a reply from being run, one sentence each."""
    frames, anchors = [w["frame"] for w in reply["waypoints"]], [w["anchor"] for w in reply["waypoints"]]
    problems = []
    if len(frames) > MAX_WAYPOINTS:
        problems.append(f"{len(frames)} waypoints, at most {MAX_WAYPOINTS} are allowed")
    outside = [f for f in frames if not 0 <= f < n_frames]
    if outside:
        problems.append(f"frames not in the demonstration (0 to {n_frames - 1}): {outside}")
    elif frames != sorted(frames):
        problems.append(f"the frames must not decrease from one waypoint to the next: {frames}")
    if frames[:1] != [0]:
        problems.append("the first waypoint must be frame 0")
    if set(anchors) != {"start", "base"}:
        problems.append('there must be at least one "start" and one "base" waypoint')
    elif anchors != sorted(anchors, reverse=True):
        problems.append(f'every "start" waypoint must come before every "base" waypoint: {anchors}')
    grip = [w["gripper"] for w in reply["waypoints"] if not 0 <= w["gripper"] <= 255]
    if grip:
        problems.append(f"gripper commands must be 0 to 255: {grip}")
    return problems


def build(out: Path, kind: str, demo: dict[str, Any], waypoints: list[dict[str, Any]], about: dict[str, Any]) -> None:
    """The skill's files: a row per waypoint with the pose and joints of its frame."""
    path, count = out / f"{kind}.csv", out / "relative_count.json"
    with path.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for w in waypoints:
            r = demo["rows"][w["frame"]]
            stamp = datetime.fromtimestamp(demo["t0_unix"] + r["t"]).strftime("%Y%m%d_%H%M%S_%f")[:-3]
            writer.writerow([stamp, *r["joint_positions"], *r["tcp_pose"], w["gripper"], 0, ""])
    C.store(count, {kind: sum(w["anchor"] == "start" for w in waypoints)})
    C.store(out / "manifest.json", {"kind": kind, "files": {p.name: C.sha256(p) for p in (path, count)}, **about, "demonstration": demo["episode"]})


def main(argv: list[str] | None = None, open_model: Callable[..., Any] = C.F.open_astra) -> None:
    p = C.parser(__doc__)
    p.add_argument("kind")
    p.add_argument("demo_dir", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--previous", type=Path, metavar="LAST_OUT_DIR")
    p.add_argument("--tests", type=Path, metavar="SUMMARY.json")
    C.add_config(p)
    C.add_model(p, 5400.0)
    a = p.parse_args(argv)
    if (a.previous is None) != (a.tests is None):
        p.error("--previous and --tests go together")
    C.refuse_answered(a.out_dir)
    demo = C.load(a.demo_dir / "demo.json")
    text, images = request(a.kind, a.demo_dir, demo, C.config(a.config, a.kind), C.GP.active_region(a.kind)["bounds_mm"])
    if a.previous:
        summary = C.load(a.tests)
        if summary["csv_sha256"] != C.sha256(a.previous / f"{a.kind}.csv"):
            raise SystemExit(f"{a.tests} is about another skill than the one in {a.previous}")
        judged = [t for t in summary["attempts"] if t["operator"] and t["operator"]["key"]]
        if not judged:
            raise SystemExit(f"{a.tests} holds no test that the operator judged; nothing is asked")
        starts = sorted({t["start"]["name"] for t in judged})
        print(f"{a.kind}: {sum(t['operator']['key'] == '1' for t in judged)} of {len(judged)} tests succeeded, from {len(starts)} starts: {', '.join(starts)}")
        if all(t["operator"]["key"] == "1" for t in judged):
            print("every tested start succeeded; nothing is asked")
            return
        more, views = tests_block(C.accepted(a.previous)["reply"], judged, len(images))
        text, images = text + more, images + views
    a.out_dir.mkdir(parents=True, exist_ok=True)
    words = C.texts("demo_skill.txt")
    t = C.start_model(a, a.out_dir, open_model)
    try:
        th = t.new_thread(f"demo_skill_{a.kind}", words["instructions"].strip())["thread_id"]
        reply = C.ask(t, th, text, images, SCHEMA, lambda r: check_reply(r, len(demo["rows"])),
                      lambda problems, attempt: words["rejected"].strip().format(problems="; ".join(problems)), a.out_dir)
    finally:
        t.close()
    if reply is None:
        sys.exit(f"{a.kind}: no usable answer in {C.ATTEMPTS} attempts; no skill is written")
    build(a.out_dir, a.kind, demo, reply["waypoints"], {"model": a.model, "effort": a.effort, "attempt": C.load(a.out_dir / "turns.json")[-1]["attempt"]})
    moving = sum(w["anchor"] == "start" for w in reply["waypoints"])
    print(f"{a.kind}: {len(reply['waypoints'])} waypoints, {moving} of them move with the part -> {a.out_dir / (a.kind + '.csv')}")


if __name__ == "__main__":
    main()
