"""A scripted model and synthetic trial records for the tests of frontier_disassembly.rsi. No model, no robot and no recorded trial: the
goals, starts and misses are invented numbers, and a record is built with the program's own functions, so that it has the shape of a
record of the robot."""
import json
from pathlib import Path

from PIL import Image

import frontier_disassembly.frontier_approach as F
from frontier_disassembly import frontier_knowledge as K
from frontier_disassembly import golden_pose as GP

CONFIG = {"kinds": {"latch": {"section": "LATCH:", "skills": ["latch_"], "refused_descent_counts": False, "part": "a latch"},
                    "ram": {"section": "RAM:", "skills": ["ram_"], "refused_descent_counts": True, "part": "a RAM module"}},
          "shared_skills": ["straight_route"]}
REGION = {"shape": "box", "bounds_mm": {"x": [-2.0, 2.0], "y": [-4.0, 4.0], "z": [-7.0, 3.0]}}
DOWN = [3.141592653589793, 0.0, 0.0]  # the tool points straight down
HOME = [0.10, -0.50, 0.32, *DOWN]


def move(dx, dy, dz):
    return {"translation_m": [dx / 1000, dy / 1000, dz / 1000], "rotation_rotvec_rad": [0.0, 0.0, 0.0]}


def skill(name, params, body, description="moves by the distances read"):
    code = f"def {name}(tcp, {', '.join(params)}):\n    def mm(x, y, z):\n        return {{'translation_m': [x / 1000, y / 1000, z / 1000], 'rotation_rotvec_rad': [0, 0, 0]}}\n    return {body}\n"
    return {"name": name, "description": description, "params": [{"name": p, "description": f"{p}, read from the views"} for p in params], "code": code,
            "example_args": [{"name": p, "value": 1.0} for p in params]}


def make_library(kdir, source=None):
    """Two shared paragraphs, a section per kind of CONFIG, one shared routine and one of the ram."""
    notes = "\n\n".join(["The jaws open and close along the tool's x axis.", "Read one point of the part in both views before a move.",
                         "LATCH: sight the upper edge of the latch.", "The pads close on the shorter side of the latch.",
                         "RAM: sight the notch of the module.", "The scale of the notch between two views gives the remaining distance."])
    skills = [skill("straight_route", ["dx", "dy", "dz"], "[mm(dx, dy, dz)]"), skill("ram_finish", ["dx", "dy", "down"], "[mm(dx, dy, 0), mm(0, 0, -down)]")]
    return K.write_library(kdir, notes, skills, source or {"kind": "result"}, 0.0)


def skill_reply(name, args, reason="the views agree"):
    return {"decision": "SKILL", "translation_m": None, "rotation_rotvec_rad": None, "skill_name": name, "skill_args": [{"name": k, "value": v} for k, v in args.items()],
            "skill_max_moves": None, "reason": reason, "then_done": None}


def finish(rec, miss):
    """The last decision for a record, by its kind's routine, that aims ``miss`` mm beside the goal."""
    at, goal = rec["steps"][-1]["measured"]["tcp_pose"], rec["G_evaluator_only"]["tcp_pose"]
    dx, dy, dz = (1000 * (g - a) + m for g, a, m in zip(goal[:3], at[:3], miss))
    return skill_reply("ram_finish", {"dx": dx, "dy": dy, "down": -dz}) if rec["component"] == "ram" else skill_reply("straight_route", {"dx": dx, "dy": dy, "dz": dz})


def on_goal(text, images):
    """A scripted reply that aims on the goal of the trial whose images were sent."""
    return finish(json.loads((Path(images[0]).parent / F.RECORD_NAME).read_text()), (0, 0, 0))


def make_trial(folder, kind, goal, kdir, miss, clearance, *, when, goal_at, frozen=True, outcome="decision_limit", start=HOME, floor_mm=5.0):
    """The record of a trial of three decisions under the library of ``kdir``: above the part, down to 40 mm above the goal, and the finish,
    which aims ``miss`` mm (x, y, z) beside the goal; a finish below the safety floor is refused and the arm stays. ``goal``: x, y, z in m."""
    folder = Path(folder)
    folder.mkdir(parents=True)
    lib, goal = K.current_library(kdir), [*goal, *DOWN]
    bounds = {"floor_z": goal[2] - floor_mm / 1000, "floor_rule": F.REFUSALS["floor"], "ceiling_z": HOME[2] + 0.08, "home_xy": HOME[:2], "home_tcp": HOME}
    preamble = [F.GOAL_LINE.format(component=kind, goal=f"bring the open gripper to the {kind}."), F.CLEARANCE_HEIGHT_LINE.format(z=clearance),
                F.DECISION_LIMIT_LINE.format(n=3, skill=F.DECISION_LIMIT_SKILL, nth="third"), f"YOUR ITEM is number 1 of the list, the {kind}: the one near the edge",
                "BOARD MEMORY 2, what has been done so far: nothing.", F.LIBRARY_GIVEN.format(version=lib["version"], library=F.library_text(lib["library"])), F.NO_LESSONS]
    at, steps, used = list(start), [], 0
    for k, offset in enumerate([(12.0, -6.0, 1000 * (clearance - goal[2])), (1.5, -1.0, 40.0), miss]):
        dx, dy, dz = (1000 * (g - a) + o for g, a, o in zip(goal[:3], at[:3], offset))
        name, args = ("ram_finish", {"dx": dx, "dy": dy, "down": -dz}) if k == 2 and kind == "ram" else ("straight_route", {"dx": dx, "dy": dy, "dz": dz})
        images = []
        for view in ("side", "wrist_marked", "wrist_crop"):
            images.append(folder / f"step_{k:02d}_{view}.png")
            Image.new("RGB", (32, 18), (40 * k, 90, 160)).save(images[-1])
        measured = {"tcp_pose": list(at), "gripper_raw": 120}
        text = F.turn_text(step=k, moves_used=used, budget=25, measured=measured, previous=F.feedback(steps[-1] if steps else None), preamble=preamble, image_paths=images)
        reply, before = skill_reply(name, args), at
        computed = K.run_skill(next(s for s in lib["library"]["skills"] if s["name"] == name), at, args)
        block = {"name": name, "args": reply["skill_args"], "max_moves": None, "computed_moves": computed, "moves": [], "executed": 0}
        for i, mv in enumerate(computed):
            target, why = F.check_move(mv, at, **bounds)
            block["moves"].append({"measured": {"tcp_pose": list(at)}, "move": mv, **({"refused": why} if why else {})})
            used += 1
            if why:
                block["refused"] = F.SKILL_MOVE_REFUSED.format(index=i + 1, why=why)
                break
            at, block["executed"] = [float(v) for v in target], i + 1
        block["measured_total_displacement"] = F.displacement(before, at)
        steps.append({"step": k, "observation_id": F.obs_id(k), "measured": measured, "text_sent": text, "images_sent": [str(p) for p in images],
                      "decisions_offered": ["MOVE", "SKILL", "DONE", "DEFER"], "reply": reply, "skill": block})
    err, limits = GP.error_vs_golden(goal, at), {"yaw": 5.0, "tilt": 5.0}
    rec = {"schema": "frontier_approach_trial.v3", "kind": "trial", "component": kind, "outcome": outcome, "budget": 25, "instructions": "You are Astra.",
           "information": {"library_version": lib["version"], "library_sha256": lib["sha256"], "decision_limit": 3, "frozen": frozen,
                           "board": {"id": "b001", "direction_deg": 0.0, "item": 1, "removed": []}},
           "preamble": preamble, "limits": {"floor_below_G_m": floor_mm / 1000}, "steps": steps, "bounds_base_m": {**bounds, "clearance_z": clearance, "volume": None},
           "clearance_told": {"taught_z": 0.14, "told_z": clearance}, "G_evaluator_only": {"id": f"g001_{kind}", "tcp_pose": goal, "measured_at": goal_at},
           "start_measured": {"tcp_pose": list(start), "measured_at": when}, "success_region": REGION, "rotation_limits_deg": limits}
    if outcome not in ("motion_fault", "model_fault"):
        rec.update(final_measured={"tcp_pose": at}, final_vs_G=err, final_in_region=not GP._position_out(REGION, err, GP.REGION_TOL_MM), final_rotation_ok=True)  # noqa: SLF001
    (folder / F.RECORD_NAME).write_text(json.dumps(rec, indent=1))
    return rec


class ScriptedModel:
    """The transport's functions with scripted replies: a list, taken in order, or a function of (text, images)."""

    isolation = {"argv": ["scripted"]}

    def __init__(self, replies):
        self.replies, self.turns, self.instructions, self.opened, self.closed = replies, [], [], None, False

    def open(self, folder, model, effort, service_tier=None):  # in the place of F.open_astra
        self.opened = {"model": model, "effort": effort, "service_tier": service_tier}
        return self

    def new_thread(self, name, instructions):
        self.instructions.append(instructions)
        return {"thread_id": f"thread-{len(self.instructions)}", "served": {"model": "scripted"}}

    def alive(self):
        return True

    def turn(self, thread, text, images, schema):
        self.turns.append({"thread": thread, "text": text, "images": [str(p) for p in images], "schema": schema})
        reply = self.replies(text, images) if callable(self.replies) else self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return {"raw": json.dumps(reply), "elapsed_s": 0.01, "turn_id": f"turn-{len(self.turns)}", "context_compactions": 0}

    def close(self):
        self.closed = True
