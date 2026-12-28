"""Experiment A + operator-triggered native component skill on Space (new entry; experiment A itself is unchanged).

    python -m frontier_disassembly.experiment_a_skill \\
        --live --confirm-hardware --use-current-t3 --policy-host 127.0.0.1 --policy-port 8000 --joint-execution-mode coordinated

The REAL ``experiment_a.main`` runs once. Only for that call five experiment_a module globals are rebound and then
restored: ``ExperimentASession`` -> ``SkillSession`` (a subclass), ``HARD_STOP_PHASES`` + ``"skill"`` (Ctrl+C while a
skill/descent moves uses A's fresh-client hard stop), ``DEFAULT_OUTPUT_ROOT`` -> ``data/experiment_a_skill``,
``prompt_component`` -> A's own menu plus the once-per-launch cpu_fan / ram descent question, and, for
``--sim`` only, ``SimRobot`` -> ``SimSkillRobot`` (inert robot that also answers the executor). This entry always runs
A's ``--use-current-t3`` mode: whatever OpenPI policy T3 serves, no model name/checkpoint/norm pin. Component menu, gate,
VLA rollout through the donor runner, ``s``/``q``/Ctrl+C, stop, settle, 1/2/3 label, save, HOME and the
repeat/joystick/change-component menu are all experiment A's.

Added, and only this:

* Space during the VLA rollout = experiment A's own operator stop (dispatch suppressed, coordinated reference
  invalidated, donor stop + measured settle; recorded stop_source ``manual_stop``) followed by the CURRENT component's
  native SEA CSV skill exactly once. ``s`` stays a stop without a skill; ``q``/Ctrl+C stay abort.
* A native model STOP never runs a skill by itself. After a settled model STOP a prompt waits for ONE fresh key:
  Space = run the skill, Enter or ``s`` = no skill, ``q`` = abort (no reset).
* After Space, cbreak stays on and nothing is flushed until the skill decision, so ``s``/``q`` typed while the arm
  stops/settles or right before dispatch cancel it (a queued ``s``/``q`` beats Space; repeated Space is ignored).
* Executor: SEA's real ``CSVSkillExecutor`` built by the collection script's own
  ``LiveCollector._build_skill_executor`` (configs/skills/<component>.csv, relative_counts.json,
  execution_config.json, move_speed 0.15) with cwd = donor root. Skill name = selected component. The trigger is
  the freshly measured TCP after the stop. Preparation = A's stop + the donor's servoStop release (as the
  collection's handoff). No vertical snap, lowering, XY offset or gripper preset.
  Sole exception, robot-base Z only (X/Y and orientation kept): cpu_fan and ram each descend the
  operator's own per-launch choice (asked once per component when it is first selected: 0..8 mm, Enter/0 = none =
  default; 0 bypasses the descent entirely). The descent is the executor's own interruptible moveL, then cancel/settle
  are rechecked and the post-descent TCP is re-read as the trigger.
* This T4 only: native GRASP/DROP verification is DISABLED for all five skills (``disable_native_verification``, this
  executor instance only). The full native CSV runs with its native segments, waypoints, gripper commands/pacing and
  graphic_card wrist reset; a physical miss neither stops it nor is assessed, and nothing is ever recorded as verified.
* During the skill/descent ``s``/``q``/closed input reach the executor through its own ``interrupt_event`` polled on
  the executor's thread (no keyboard thread, no concurrent RPC). Any stop/fault/incomplete return/unsettled arm:
  no HOME, no next trial. A completed skill returns through A's label/save/HOME.
* ``experiment_a_skill.json`` per saved trial records the trigger, the CSV identity and the executor's SOFTWARE outcome,
  separate from A's approach label. The donor's final_tcp / ended_at_ts / wall_seconds stay the VLA's pre-skill values
  (they are captured before this prompt seam). Nothing here claims physical success.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import select
import sys
import threading
import types
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import experiment_a as A

SKILL_SCHEMA = "experiment_a_skill_trial.v1"
RECORD_NAME = "experiment_a_skill.json"
SKILL_OUTPUT_ROOT = A.REPO_ROOT / "data" / "experiment_a_skill"
# Pre-skill descent, robot-base Z: no fixed value remains. cpu_fan and ram each use the operator's own
# per-launch choice (SELECTABLE_DESCENT_COMPONENTS, 0..MAX_DESCENT_MM, default 0 = no move). No other component is displaced.
PRE_SKILL_DESCENT_M: dict[str, float] = {}
SELECTABLE_DESCENT_COMPONENTS = ("cpu_fan", "ram")
MAX_DESCENT_MM = 8.0  # the previously used fixed fan/ram value is the upper bound
# Native skill assets authenticated for this entry. A change is refused, never adopted.
SKILL_ASSET_SHA256 = {
    "src/skills/csv_skill_executor.py": "4c3d40d058083daed0d1dfd5e260ca13f62669c55668ba52a432de65e3f3e826",
    "scripts/run_stage_b_pre_collection.py": "7662a65d26ae7e348f234387e49cca03b06b9cffe002f163ea22f88064cf2c03",
    "configs/skills/relative_counts.json": "36e9ffaa3f9fbd8d5b2c8c5c72f64e903edce0278633ea2b5c3bbec28ef74b31",
    "configs/skills/execution_config.json": "6c7f2315c5959088f561b3b976c8893d73f9423cf8f3b16a26bde144cb980ddb",
    "configs/skills/cpu_fan.csv": "ef54e96dec4f9fa2b83ba73b329699f4adf674b42d46dda0cb3f62e373b196b5",
    "configs/skills/ram.csv": "cb1b4443caa1bcad5812fb325f4ef6d24a99fe4e016d389ed06f0a260a5a0197",
    "configs/skills/connector.csv": "1ce7a14c667bbb633027ae4513da95aafbdc4f230b3bc638b67f8ede3a5d90ed",
    "configs/skills/graphic_card.csv": "526aaa0021237955fc289ae94fb2f31bb367a6d4b80128b2d54137bce9184129",
    "configs/skills/cpu.csv": "40515190d9ef6da19bf1a08acfc4f33a282e0260ee3d15c6433b15f0f2923710",
    "configs/home_position.json": A.EXPECTED_HOME_SHA,  # graphic_card's executor wrist reset reads joint 5 from it
}
PREPARATION = [
    "experiment A stop: donor LiveCollector._stop_after_model_rollout (manual_stop / model_stop_token: 0.2 s passive settle + servoStop) and A's measured settle",
    "donor LiveCollector._release_servo_mode_for_handoff() right before the handoff (OpenPI servoStop, idempotent; the collection's planner_skill handoff makes the same call)",
    "trigger TCP = robot.get_tcp_pose_raw() measured after the settle (as the collection), via experiment A's _measure",
    "cpu_fan / ram only, each the operator's own per-launch choice (0..8 mm; 0 = no move, no descent call): -dz robot-base Z from that fresh TCP with X/Y/orientation kept, executor _move_and_wait (its async moveL, speed/accel, interrupt polling, arrival tolerance); then cancel/settle recheck and a post-descent TCP re-read used as the trigger",
    "executor-internal (unchanged): set_gripper_speed(30), first-segment gripper command, per-segment gripper commands and grasp-settle waits, graphic_card first-absolute moveJ wrist reset (j5 from donor configs/home_position.json; cwd = donor root)",
    "native grasp verification and drop monitoring DISABLED for all five skills in this T4: a private copy of the pinned CSVSkillExecutor.execute (same code, defaults, closure), bound to this executor instance only, clears has_verification on the segments the native _segment_by_gripper just produced (boundaries, waypoints and gripper repeats unchanged); _check_grasp never runs, the drop monitor stays inactive, misses are not assessed and never stop the CSV",
    "NOT added: _snap_to_vertical, -5 mm Y or other demo lowering/offsets, gripper-140 presets, experiment B's graphic-card direct-grasp override",
]
EVIDENCE = ("software only: the executor's return value, the descent arrival check and measured joint settling. Native grasp/drop verification is "
            "DISABLED in this T4: grasp and drop are NOT assessed, and a completed return never means a part was grasped, held or placed. "
            "Physical waypoint arrival, grasp quality and placement are NOT validated by this record (the executor also reports a moveL timeout as arrived).")
NATIVE_VERIFICATION = "disabled_not_assessed"  # this T4: native grasp/drop verification off for all five skills


# ---------------------------------------------------------------------------
# native skill assets: authenticated, built by the donor's own builder
# ---------------------------------------------------------------------------


def authenticate_skill_assets(donor_root: Path) -> dict[str, str]:
    problems, out = [], {}
    for rel, want in SKILL_ASSET_SHA256.items():
        p = donor_root / rel
        try:
            out[rel] = A.sha256_file(p)
        except OSError as exc:
            problems.append(f"{rel}: unreadable ({exc})")
            continue
        if out[rel] != want:
            problems.append(f"{rel}: sha256 {out[rel]} != authenticated {want}")
    if problems:
        raise A.Refused("native skill assets not authenticated (no fallback): " + "; ".join(problems))
    return out


@contextlib.contextmanager
def donor_cwd(root: Path):
    """The collection script runs from the donor root: its builder and the executor's lazy load_home_pose() (graphic_card wrist reset) resolve configs/ against the cwd."""
    prev = os.getcwd()
    os.chdir(root)
    try:
        yield
    finally:
        os.chdir(prev)


def build_native_executor(donor: types.SimpleNamespace, robot: Any, obs_client: Any) -> Any:
    """The collection's own builder, unchanged, bound to a namespace carrying this session's robot/obs clients."""
    with donor_cwd(donor.root):
        return donor.collection.LiveCollector._build_skill_executor(types.SimpleNamespace(robot=robot, obs_client=obs_client))  # noqa: SLF001


def disable_native_verification(executor: Any) -> None:
    """This T4 only, this executor instance only: bind a private copy of the pinned ``CSVSkillExecutor.execute`` (the same
    code object, defaults and closure) whose private globals resolve ``_segment_by_gripper`` to the native segmenter followed
    by ``has_verification = False`` on the segments it just produced. Segment boundaries (incl. the split after a
    verification waypoint), waypoints, gripper repeats/pacing, grasp-settle waits and graphic_card's wrist reset stay native;
    only _check_grasp (and the drop monitor it would enable) never runs. A normal full execute starts with the drop monitor
    inactive. The class, the module, other executors and the waypoint flags are not modified; no resume path is used."""
    fn = type(executor).execute
    native_segment = fn.__globals__["_segment_by_gripper"]

    def segment_without_verification(waypoints: Any) -> Any:
        segments = native_segment(waypoints)
        for seg in segments:
            seg.has_verification = False
        return segments

    private = types.FunctionType(fn.__code__, {**fn.__globals__, "_segment_by_gripper": segment_without_verification}, fn.__name__, fn.__defaults__, fn.__closure__)
    private.__kwdefaults__ = fn.__kwdefaults__
    executor.execute = types.MethodType(private, executor)


def authenticate_mappings(executor: Any, donor: types.SimpleNamespace, descents: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Every component of the donor menu maps to the same-named skill whose waypoints equal the donor loader's read of configs/skills/<component>.csv."""
    root = donor.root
    mod = sys.modules[type(executor).__module__]
    problems: list[str] = []
    if Path(mod.__file__).resolve() != root / "src" / "skills" / "csv_skill_executor.py":
        problems.append(f"executor module {mod.__file__} is not the donor's src/skills/csv_skill_executor.py")
    names = list(donor.config.COMPONENT_SEQUENCE)
    if sorted(executor.available_skills) != sorted(names):
        problems.append(f"executor skills {sorted(executor.available_skills)} != components {sorted(names)}")
    rel_counts = json.loads((root / "configs" / "skills" / "relative_counts.json").read_text())
    out: dict[str, dict[str, Any]] = {}
    for c in names:
        p = root / "configs" / "skills" / f"{c}.csv"
        fresh, wps = mod.load_skill_csv(str(p)), executor._skills.get(c, [])  # noqa: SLF001 read-only
        same = len(fresh) == len(wps) and all(np.array_equal(a.joints, b.joints) and np.array_equal(a.tcp_pose, b.tcp_pose) and a.gripper_pos == b.gripper_pos for a, b in zip(fresh, wps))
        rc = executor._relative_counts.get(c)  # noqa: SLF001
        if not same:
            problems.append(f"{c}: loaded waypoints differ from {p}")
        if rc != rel_counts.get(c):
            problems.append(f"{c}: relative count {rc} != relative_counts.json {rel_counts.get(c)}")
        cfg = executor._exec_configs.get(c, executor._default_exec_config)  # noqa: SLF001
        out[c] = {"skill_name": c, "csv_path": str(p), "csv_sha256": A.sha256_file(p), "waypoints": len(wps), "relative_count": rc,
                  "verification_wp_idx": [i for i, w in enumerate(wps) if w.is_verification], "grasp_threshold": executor._grasp_thresholds.get(c),  # noqa: SLF001
                  "execution_config": dict(cfg), "move_speed_mps": executor._move_speed, "move_accel_mps2": executor._move_accel,  # noqa: SLF001
                  "pre_skill_descent_m": (PRE_SKILL_DESCENT_M if descents is None else descents).get(c, 0.0)}
    if problems:
        raise A.Refused("native skill mapping not authenticated: " + "; ".join(problems))
    return out


# ---------------------------------------------------------------------------
# keys: experiment A's fd-level reader plus Space
# ---------------------------------------------------------------------------


class SkillTerminal(A.TerminalIO):
    """Experiment A's TerminalIO (cbreak, fd-level bytes, no prefetch) plus the two reads the Space handoff needs."""

    def drain_keys(self) -> list[str]:
        """Every pending byte while in key mode, as one-character tokens; closed input -> ``"eof"``. Nothing outside keys()."""
        if not self._in_keys:
            return []
        out: list[str] = []
        while select.select([self.fd], [], [], 0)[0]:
            b = os.read(self.fd, 1)
            if not b:
                self.eof = True
                out.append("eof")
                break
            out.append(b.decode("utf-8", errors="ignore"))
        return out

    def read_key(self, poll_s: float = 0.05) -> str | None:
        """Block for ONE key in key mode (None = closed input / no TTY)."""
        if not self._in_keys:
            return None
        while not select.select([self.fd], [], [], poll_s)[0]:
            pass
        b = os.read(self.fd, 1)
        if not b:
            self.eof = True
            return None
        return b.decode("utf-8", errors="ignore")


class SkillLatch(A.StopLatch):
    """A's stop latch plus Space. Before any stop key: q -> unsafe_abort, s/closed input -> manual_stop (a Space in the
    same read loses), Space alone -> manual_stop + skill request. After the request every later read is a cancellation
    check: q beats s; further Space presses are only counted."""

    def __init__(self, term: Any):
        super().__init__(term)
        self.reset()

    def reset(self) -> None:
        super().reset()
        self.space, self.cancel, self.ignored_spaces, self.space_overridden = False, None, 0, False

    def request_space(self) -> None:
        self.space, self.cancel = True, None

    def poll(self) -> str | None:
        if self.value is not None and not self.space:
            return self.value  # A: the first s/q is final; later keys are left for A's exit flush
        keys = self.term.drain_keys()
        if self.space:
            if "q" in keys:
                self.cancel = "q"
            elif self.cancel is None and ("s" in keys or "eof" in keys):
                self.cancel = "s" if "s" in keys else "eof"
            self.ignored_spaces += keys.count(" ")
        elif "q" in keys or "s" in keys or "eof" in keys:
            self.value = "unsafe_abort" if "q" in keys else "manual_stop"
            self.space_overridden = " " in keys
        elif " " in keys:
            self.value, self.space = "manual_stop", True
            self.ignored_spaces += keys.count(" ") - 1
        return self.value


class KeyInterrupt(threading.Event):
    """The executor's own ``interrupt_event``. Only the executor polls it, on the main thread: ``is_set()`` drains the
    operator keys through the latch (s / q / closed input set it, Space is ignored). No keyboard thread, no RPC here."""

    def __init__(self, latch: SkillLatch):
        super().__init__()
        self.latch, self.key = latch, None

    def is_set(self) -> bool:
        if self.key is None:
            self.latch.poll()
            self.key = self.latch.cancel
        return self.key is not None or super().is_set()


# ---------------------------------------------------------------------------
# inert robot for --sim / tests
# ---------------------------------------------------------------------------


class SimSkillRobot(A.SimRobot):
    """A's SimRobot plus the executor's calls. A closing (>100) gripper is stopped by a part at ``grasp_stall``."""

    grasp_stall: int | None = 150  # None = nothing in the jaws (grasp verification fails)
    stall_lost_after_reads: int | None = None  # the part slips out after this many gripper reads (drop)
    land_offset: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)  # where a commanded moveL actually lands, relative to the command

    def __init__(self, *a: Any, **kw: Any):
        super().__init__(*a, **kw)
        self.gripper_reads = 0

    def move_linear(self, pose, speed=0.1, accel=0.5, asynchronous=False) -> None:
        super().move_linear(pose, speed, accel, asynchronous)
        self.tcp = self.tcp + np.asarray(self.land_offset, dtype=float)

    def move_linear_path(self, path, asynchronous=False) -> None:
        self._log("move_linear_path", path=[[float(x) for x in wp] for wp in path])
        self.tcp = np.asarray(path[-1][:6], dtype=float) + np.asarray(self.land_offset, dtype=float)

    def get_actual_gripper_pos(self) -> int:
        self._log("get_actual_gripper_pos")
        self.gripper_reads += 1
        lost = self.stall_lost_after_reads is not None and self.gripper_reads > self.stall_lost_after_reads
        return min(self.g, int(self.grasp_stall)) if self.g > 100 and self.grasp_stall is not None and not lost else self.g


# ---------------------------------------------------------------------------
# the session
# ---------------------------------------------------------------------------


def ask_descent_mm(term: Any, component: str) -> float | None:
    """Once per launch per component (cpu_fan, ram), when it is first selected (before any motion). Enter/0 = no descent;
    0..8 mm incl. decimals; anything else re-asks; q / closed input = None (cancels like the component menu's quit)."""
    while True:
        a = term.ask(f"{component} pre-skill descent along base Z in mm (Enter or 0 = none, up to {MAX_DESCENT_MM:g}; q = quit): ")
        if a is None:
            return None
        a = a.strip()
        if a.lower() in ("q", "quit"):
            return None
        try:
            v = 0.0 if a == "" else float(a) + 0.0
        except ValueError:
            v = None
        if v is not None and math.isfinite(v) and 0.0 <= v <= MAX_DESCENT_MM:
            term.show(f"[SKILL] {component}: " + (f"descend {v:g} mm along base Z before each Space skill this launch." if v > 0 else "NO pre-skill descent this launch."))
            return v
        term.show(f"invalid descent {a!r}: enter 0 to {MAX_DESCENT_MM:g} (mm), Enter = 0, or q")


def descent_prompt_component(original: Any, chosen: dict[str, float | None]) -> Any:
    """experiment A's component menu, plus the once-per-launch descent question the first time cpu_fan / ram (each on its own) is picked."""
    def prompt_component(term: Any, names: Sequence[str], *, current: str | None = None) -> str | None:
        pick = original(term, names, current=current)
        if pick in chosen and chosen[pick] is None:
            mm = ask_descent_mm(term, pick)
            if mm is None:
                return None
            chosen[pick] = mm
        return pick
    return prompt_component


class SkillSession(A.ExperimentASession):
    assets: dict[str, str] = {}  # set per call by main()
    descent_mm: dict[str, float | None] = {c: None for c in SELECTABLE_DESCENT_COMPONENTS}  # per-launch choices, set per call by main()

    def __init__(self, **kw: Any):
        self._hdr = ""
        self._held: contextlib.ExitStack | None = None  # A's key mode kept open from Space until the skill decision
        self.skill: dict[str, Any] | None = None
        self._descent_logged: set[str] = set()
        super().__init__(**kw)
        self.executor = build_native_executor(self.donor, self.robot, self.obs_client)
        self.mappings = authenticate_mappings(self.executor, self.donor, self._descents())
        disable_native_verification(self.executor)
        for mapping in self.mappings.values():  # verification_wp_idx / grasp_threshold stay as the native config; not applied in this T4
            mapping["native_grasp_drop_verification"] = NATIVE_VERIFICATION
        self.journal.write("skill_executor", builder="donor scripts/run_stage_b_pre_collection.py LiveCollector._build_skill_executor (cwd = donor root)",
                           assets_sha256=self.assets, mappings=self.mappings, pre_skill_descent_m=self._descents(),
                           native_grasp_drop_verification=NATIVE_VERIFICATION, verification_override="private execute copy on this executor: has_verification cleared after native segmentation")
        self._log_descent_choices()

    def _descent_m(self, component: str) -> float:
        if component in self.descent_mm:
            return (self.descent_mm[component] or 0.0) / 1000.0
        return PRE_SKILL_DESCENT_M.get(component, 0.0)

    def _descents(self) -> dict[str, Any]:
        """Actual per-component descent (m); cpu_fan / ram are None until the operator has chosen them this launch."""
        return {**PRE_SKILL_DESCENT_M, **{c: None if mm is None else self._descent_m(c) for c, mm in self.descent_mm.items()}}

    def _log_descent_choices(self) -> None:
        for c, mm in self.descent_mm.items():
            if mm is not None and c not in self._descent_logged:
                self._descent_logged.add(c)
                self.mappings[c]["pre_skill_descent_m"] = self._descent_m(c)
                self.journal.write(f"{'fan' if c == 'cpu_fan' else c}_pre_skill_descent_chosen", component=c, mm=mm, m=self._descent_m(c),
                                   descent_call=mm > 0, source=f"operator, once per launch at {c} selection")

    def select_component(self, *, allow_cancel: bool) -> str | None:
        pick = super().select_component(allow_cancel=allow_cancel)
        self._log_descent_choices()
        return pick

    @property
    def trial_header(self) -> str:
        if not self._hdr:
            return ""
        return self._hdr + f"\n    Space = stop, then run the native {self.component} CSV skill ONCE (s = stop without skill)"

    @trial_header.setter
    def trial_header(self, value: str) -> None:
        self._hdr = value

    def _build_runner(self) -> Any:
        self.latch = SkillLatch(self.term)
        runner = super()._build_runner()
        a_raw, session = runner.raw_terminal, self

        @contextlib.contextmanager
        def raw_terminal():
            stack = contextlib.ExitStack()
            stack.enter_context(a_raw())  # A's own entry: latch reset, entry flush + cbreak, stop-ready header
            try:
                yield
            except BaseException:
                stack.close()
                raise
            if session.latch.space:
                session._held = stack  # Space: key mode stays on and nothing is flushed until the skill decision
            else:
                stack.close()  # A's exit (restore + flush)

        runner.raw_terminal = raw_terminal
        return runner

    def _release_keys(self) -> None:
        held, self._held = self._held, None
        if held is not None:
            held.close()

    def run_trial(self) -> str:
        self.skill = None
        try:
            return super().run_trial()
        finally:
            self._release_keys()

    def close(self) -> None:
        self._release_keys()
        super().close()

    # -- the prompt seam: after the donor captured ended_at/final_tcp, before the label -----------------
    def _prompt_label(self, *, stop_source: str, operator: str, **kw: Any) -> Any:
        if stop_source != "unsafe_abort":
            self._skill_handoff(stop_source)
        self._release_keys()
        return super()._prompt_label(stop_source=stop_source, operator=operator, **kw)

    def _skill_handoff(self, stop_source: str) -> None:
        st = self.state
        if st is None or st.component != self.component:
            raise A.Halt("skill handoff refused: no matching active trial; no skill or reset")
        settled = bool(st.settle and st.settle["ok"])
        rec = self.skill = {"trigger": None, "requested": False, "dispatched": False, "outcome": "not_requested", "reset_withheld": False,
                            "space_overridden_by_stop_key": self.latch.space_overridden}
        if self._held is not None:
            rec["trigger"] = "space_during_vla"
        elif stop_source == "model_stop_token" and settled:
            if not self._model_stop_prompt(rec):
                return
            rec["trigger"] = "space_at_model_stop"
        else:
            return
        rec["requested"] = True
        if not self._may_proceed(rec, settled):  # keys typed while the arm stopped/settled (nothing was flushed)
            return
        self._shim()._release_servo_mode_for_handoff()  # noqa: SLF001
        m = self._measure()
        dz = self._descent_m(st.component)
        if dz > 0:  # cpu_fan / ram at 0 mm (or any undisplaced component): no _descend call at all, no moveL
            m = self._descend(rec, m, dz)  # re-checks keys after its banner, right before the native moveL
            if m is None:
                return
        self._execute(rec, m)  # re-checks keys after its banner, right before the native execute

    def _model_stop_prompt(self, rec: dict[str, Any]) -> bool:
        self._held = contextlib.ExitStack()
        self._held.enter_context(self.term.keys())  # entry flush: only a key pressed AFTER this prompt counts
        self.term.show(f"[MODEL STOP] the model stopped by itself; the arm is stopped and settled. No skill runs unless you ask:\n"
                       f"    Space = run the native {self.component} CSV skill ONCE from this pose   Enter or s = no skill (go to the result)   q = abort (no reset)")
        while True:
            k = self.term.read_key()
            if k == " ":
                self.latch.request_space()
                return True
            if k is None:
                rec["outcome"] = "not_run_operator_input_closed"
                return False
            if k in ("\n", "\r", "s"):
                rec["outcome"] = "declined_at_model_stop"
                return False
            if k == "q":
                rec["outcome"] = "aborted_at_model_stop_prompt"
                self.journal.write("skill_cancelled", trial=self.state.trial.eval_trial_id, by="q", at="model_stop_prompt")
                raise A.Halt("operator q at the model-STOP skill prompt: no skill; the arm was stopped and settled (no stop stack needed); no reset")

    def _may_proceed(self, rec: dict[str, Any], settled: bool, *, moved: bool = False) -> bool:
        self.latch.poll()
        c, tid = self.latch.cancel, self.state.trial.eval_trial_id
        if c == "q":
            rec["outcome"] = "cancelled_before_dispatch_q"
            self.journal.write("skill_cancelled", trial=tid, by="q", settled=settled, after_descent=moved)
            if settled:
                raise A.Halt("operator q after the skill request: no skill dispatched; the arm was stopped and settled (no stop stack needed); no reset")
            self._shim()._full_stop()  # noqa: SLF001 donor q stack: the arm may still move
            raise A.HardAbort("operator q after the skill request with the arm not settled: no skill; donor full stop stack on the existing client (delivery not confirmed; verify the arm); no reset")
        if c is not None:
            rec["outcome"] = f"cancelled_before_dispatch_{'s' if c == 's' else 'input_closed'}"
            rec["reset_withheld"] = moved  # after the pre-skill descent the arm is not where the VLA stopped: no automatic HOME
            self.journal.write("skill_cancelled", trial=tid, by=c, after_descent=moved)
            self.term.show(f"[SKILL] cancelled by {c!r} before dispatch: no skill." + (" The arm descended; the result will be saved, then the session halts WITHOUT HOME." if moved else ""))
            return False
        if not settled:
            rec["outcome"] = "not_dispatched_arm_not_settled"
            self.journal.write("skill_cancelled", trial=tid, by="unsettled_stop")
            return False
        return True

    def _motion(self, rec: dict[str, Any], what: str, fn: Any) -> Any:
        """Run one executor motion on this thread: Ctrl+C keeps phase 'skill' for A's fresh-client hard stop; a fault hard-stops and halts."""
        self.phase = "skill"
        try:
            with donor_cwd(self.donor.root):
                return fn()
        except KeyboardInterrupt:
            rec["outcome"] = f"operator_ctrl_c_during_{what}"
            self.journal.write("skill_end", trial=self.state.trial.eval_trial_id, outcome=rec["outcome"])
            raise
        except Exception as exc:  # noqa: BLE001
            rec["outcome"] = f"fault_during_{what}"
            delivered = self._hard_stop(f"fault during the {self.component} {what}")
            self.journal.write("skill_end", trial=self.state.trial.eval_trial_id, outcome=rec["outcome"], error=repr(exc), stop_delivered=delivered)
            raise A.Halt(f"fault during the {self.component} {what}: {exc!r}; {A._stop_words(delivered)}, no reset") from exc  # noqa: SLF001

    def _operator_q(self, rec: dict[str, Any], what: str) -> None:
        rec["outcome"] = f"operator_q_during_{what}"
        self._shim()._full_stop()  # noqa: SLF001 after the executor's own stopL: the donor q stack, same client, same thread
        self.journal.write("skill_end", trial=self.state.trial.eval_trial_id, outcome=rec["outcome"])
        raise A.HardAbort(f"operator q during the {what}: executor stop (stopL) then the donor full stop stack on the existing client (delivery not confirmed; verify the arm); no reset")

    def _descend(self, rec: dict[str, Any], m: dict[str, Any], dz: float) -> dict[str, Any] | None:
        """Positive dz only (cpu_fan / ram: the operator's per-launch choice): -dz along robot-base Z from the fresh TCP (X/Y/rotation kept), executor moveL; returns the post-descent measurement."""
        ex = self.executor
        mod = sys.modules[type(ex).__module__]
        start = np.asarray(m["tcp_pose"], dtype=float)
        target = start.copy()
        target[2] -= dz
        d = {"component": self.component, "dz_m": -dz, "dz_mm": -dz * 1000.0, "source": "operator choice this launch" if self.component in self.descent_mm else "fixed", "frame": "robot base Z (X/Y and rotation vector unchanged)",
             "from_tcp_measured": [float(x) for x in start], "target_tcp": [float(x) for x in target],
             "primitive": "SEA CSVSkillExecutor._move_and_wait (async moveL at the executor's speed/accel, interrupt polling, its arrival tolerance)"}
        self.journal.write("pre_skill_descent_planned", trial=self.state.trial.eval_trial_id, **d)
        self.term.show(f"[SKILL] {self.component}: descending {dz * 1000:g} mm along base Z before the skill.  s = stop   q / Ctrl+C = emergency abort")
        if not self._may_proceed(rec, True):  # last check AFTER the banner: _move_and_wait sends its moveL before its first poll
            return None
        rec["pre_skill_descent"] = d
        ev = KeyInterrupt(self.latch)
        arrived = self._motion(rec, "descent", lambda: ex._move_and_wait(target, ev))  # noqa: SLF001
        d["move_returned_arrived"], d["stop_key"] = bool(arrived), ev.key
        if ev.key == "q":
            self._operator_q(rec, "descent")
        rec["reset_withheld"] = True  # until the skill completes: the arm is no longer where the VLA stopped
        if not arrived:
            rec["outcome"] = f"descent_interrupted_{ev.key or 'executor'}"
            return self._descent_end(rec, d, None)
        settle = d["settle"] = A.wait_settled(self.obs_client, self.settle_cfg, clock=self.clock, sleep=self.sleep)
        if not settle["ok"]:
            rec["outcome"] = "descent_not_settled"
            return self._descent_end(rec, d, None)
        self.phase = "stopped"
        post = self._measure()
        p = np.asarray(post["tcp_pose"], dtype=float)
        pos_err, rot_err = float(np.linalg.norm(p[:3] - target[:3])), float(mod._rotation_distance(p[3:], target[3:]))  # noqa: SLF001
        d["post_descent_tcp_measured"] = post["tcp_pose"]
        d["arrival_check"] = {"pos_err_m": pos_err, "rot_err_rad": rot_err, "pos_tol_m": mod._POS_ARRIVED_M, "rot_tol_rad": mod._ROT_ARRIVED_RAD, "ok": pos_err < mod._POS_ARRIVED_M and rot_err < mod._ROT_ARRIVED_RAD}  # noqa: SLF001
        if not d["arrival_check"]["ok"]:
            rec["outcome"] = "descent_not_reached"
            return self._descent_end(rec, d, None)
        return self._descent_end(rec, d, post)

    def _descent_end(self, rec: dict[str, Any], d: dict[str, Any], post: dict[str, Any] | None) -> dict[str, Any] | None:
        self.journal.write("pre_skill_descent_end", trial=self.state.trial.eval_trial_id, ok=post is not None, outcome=rec["outcome"], descent=d)
        if post is None:
            self.term.show(f"[SKILL] {self.component} descent did not complete ({rec['outcome']}): NO skill. The result will be saved, then the session halts WITHOUT HOME.")
        return post

    def _execute(self, rec: dict[str, Any], m: dict[str, Any]) -> None:
        comp, st, ex = self.component, self.state, self.executor
        csv = self.mappings[comp]
        trigger = [float(x) for x in m["tcp_pose"]]
        self.journal.write("skill_planned", trial=st.trial.eval_trial_id, component=comp, trigger=rec["trigger"], trigger_tcp=trigger, csv_sha256=csv["csv_sha256"])
        self.term.show(f"[SKILL] native {comp} CSV skill ONCE ({csv['waypoints']} waypoints, {csv['relative_count']} relative to the measured TCP).  s = stop the skill   q / Ctrl+C = emergency abort")
        if not self._may_proceed(rec, True, moved="pre_skill_descent" in rec):  # last check AFTER the banner/journal, right before the native call
            return
        ev = KeyInterrupt(self.latch)
        rec.update(dispatched=True, skill_name=comp, trigger_tcp_measured=trigger, trigger_state_measured=m, dispatched_at=self.clock())
        completed, info = self._motion(rec, "skill", lambda: ex.execute(comp, trigger_tcp_raw=np.asarray(trigger, dtype=float), interrupt_event=ev))
        info = dict(info or {})
        rec["executor_return"] = {"completed": bool(completed), "grasp_info": info, "native_grasp_drop_verification": NATIVE_VERIFICATION, "stop_key": ev.key}
        if ev.key == "q":
            self._operator_q(rec, "skill")
        rec["outcome"] = ("executor_returned_completed" if completed else f"executor_stopped_by_operator_{'s' if ev.key == 's' else 'input_closed'}" if ev.key
                          else "executor_returned_incomplete")
        settle = rec["post_skill_settle"] = A.wait_settled(self.obs_client, self.settle_cfg, clock=self.clock, sleep=self.sleep)
        if settle["ok"]:
            self.phase = "stopped"
        self.journal.write("skill_end", trial=st.trial.eval_trial_id, outcome=rec["outcome"], executor_return=rec["executor_return"], post_skill_settle=settle)
        self.term.show(f"[SKILL] executor result (software only, not a physical-success claim): {rec['outcome']}; native grasp/drop verification DISABLED "
                       f"(not assessed: check the part yourself); arm {'settled' if settle['ok'] else 'NOT settled (' + settle['reason'] + ')'}.")
        self.term.show("Next question = experiment A's APPROACH label (the VLA approach only); the skill outcome is recorded separately.")
        self.latch.poll()  # keys typed after the executor returned (settle, announcements): kept, never lost to the key-mode exit flush
        late = self.latch.cancel if self.latch.cancel != ev.key else None
        if late is not None:
            rec["post_skill_stop_key"] = late
            self.journal.write("post_skill_stop_key", trial=st.trial.eval_trial_id, key=late, settled=settle["ok"])
        if late == "q":
            if settle["ok"]:
                raise A.Halt("operator q after the skill returned: the arm was settled (no stop stack needed); no HOME, no next trial")
            self._operator_q(rec, "post_skill_settle")
        rec["reset_withheld"] = not (completed and settle["ok"]) or late is not None
        if rec["reset_withheld"]:
            self.term.show("[SKILL] the result will be saved, then the session halts WITHOUT HOME or a next trial (inspect the arm and part).")

    # -- records and reset ----------------------------------------------------------------------------
    def _write_sidecar(self, st: A.TrialState) -> None:
        first = not st.sidecar_written
        super()._write_sidecar(st)
        if not first:
            return
        rec = self.skill or {"trigger": None, "requested": False, "dispatched": False, "outcome": "not_requested", "reset_withheld": False}
        row = {"schema": SKILL_SCHEMA, "eval_trial_id": st.trial.eval_trial_id, "run_id": st.trial.run_id, "config_id": st.trial.config_id, "component": st.component,
               "vla_stop_source": st.stop_source, **rec, "skill_mapping": {**self.mappings[st.component], "pre_skill_descent_m": self._descent_m(st.component)}, "ignored_extra_space_presses": self.latch.ignored_spaces,
               "native_grasp_drop_verification": NATIVE_VERIFICATION,
               "preparation": PREPARATION if rec.get("dispatched") or rec.get("pre_skill_descent") else None,
               "identity_basis": self.identity_basis, "policy_server_identity": st.policy_identity,
               "operator_label_scope": "experiment A's 1/2/3 answer labels the VLA approach only; it is not a skill label",
               "approach_measurements": "episode_meta.json final_tcp / ended_at_ts / wall_seconds and rollout_eval_summary.json final_tcp_* are the VLA's pre-skill (pre-descent) values, captured by the donor before this seam",
               "evidence": EVIDENCE}
        A.write_json(self.writer.trial_dir(st.trial) / RECORD_NAME, row, exclusive=True)

    def _reset_after_saved_trial(self) -> None:
        sk = self.skill
        if sk is not None and sk.get("reset_withheld"):
            self._write_sidecar(self.state)
            raise A.Halt(f"reset withheld: {self.component} skill handoff ended {sk['outcome']}; the arm stays where it stopped (inspect); no HOME, no next trial")
        super()._reset_after_saved_trial()


# ---------------------------------------------------------------------------
# entry
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _seam(session_cls: type):
    saved = {n: getattr(A, n) for n in ("ExperimentASession", "HARD_STOP_PHASES", "DEFAULT_OUTPUT_ROOT", "SimRobot", "prompt_component")}
    A.ExperimentASession, A.HARD_STOP_PHASES = session_cls, (*saved["HARD_STOP_PHASES"], "skill")
    A.DEFAULT_OUTPUT_ROOT, A.SimRobot = SKILL_OUTPUT_ROOT, SimSkillRobot
    A.prompt_component = descent_prompt_component(saved["prompt_component"], session_cls.descent_mm)  # startup menu AND A's menu option 3
    try:
        yield
    finally:
        for n, v in saved.items():
            setattr(A, n, v)


def main(argv: Sequence[str] | None = None, **injected: Any) -> int:
    """Experiment A's main with the Space skill handoff. ``injected`` = experiment A's test seams."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--use-current-t3" not in argv:
        argv.append("--use-current-t3")  # this entry is the current-T3 (unpinned) experiment A
    # cpu_fan / ram descent: a new launch = not chosen (0 unless asked), each independently
    cls = type("ExperimentASkillSession", (SkillSession,), {"descent_mm": {c: None for c in SELECTABLE_DESCENT_COMPONENTS}})
    with _seam(cls):
        donor_root = Path(A.build_parser().parse_known_args(argv)[0].donor_root).resolve()
        try:
            cls.assets = authenticate_skill_assets(donor_root)
        except A.Refused as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return A.EXIT_REFUSED
        return A.main(argv, terminal=injected.pop("terminal", None) or SkillTerminal(), **injected)


if __name__ == "__main__":
    sys.exit(main())
