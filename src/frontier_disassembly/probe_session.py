"""UNPROMOTED PROTOTYPE -- NOT the selected experiment-A entry.

The selected experiment-A entry is the donor-first adapter around the proven
camera-ready evaluator::

    python -m frontier_disassembly.experiment_a --help

This standalone controller is kept as history only. It is no longer registered in
the ``probe`` CLI unless ``FRONTIER_PROBE_ENABLE_PROTOTYPE_SESSION=1`` is set, and
it must not be grown or promoted.

Continuous terminal-heavy session prototype (v2 operator flow, experiment A).

Prototype CLI (only with the env var above; ``probe run`` v1 is unchanged)::

    python -m frontier_disassembly.probe session --config C --cell CELL --run-root R --sim
    python -m frontier_disassembly.probe session --config C --cell CELL --run-root R --live --confirm-hardware

Flow (one program, one served-identity gate, one keyboard reader):

1. choose the component BEFORE any client or policy connection;
2. one typed ``GO`` moves to HOME; the measured settled HOME becomes anchor A000;
3. menu: Enter = start a trial from the current anchor (Enter is the trial
   confirmation), ``2`` = reposition the anchor with the joystick, ``3`` = change
   component keeping the anchor, ``quit``;
4. during the trial single-byte ``s`` = normal stop, ``q`` / Ctrl+C = hard abort;
5. normal closure (stopped, released, settled, terminal record written) ->
   y / n / ? and optional notes -> immutable review fsynced -> reset to the
   CURRENT anchor -> measured return check -> menu.

Anything else (fault, hard abort, Ctrl+C, unsettled, save failure, reset or
return-check failure) halts with the arm stopped, no reset, exit 3. Global
HOME files are never written; anchors exist only under the session directory.
A custom anchor's return route must be bound BEFORE a trial from it is allowed;
an unbound route refuses the trial while the arm is still at the anchor, and
there is no silent HOME substitution.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import __version__ as PACKAGE_VERSION
from . import probe as P
from .capture import (
    Reference,
    canonical_hash,
    execute_linear_legs,
    load_reference,
    make_runtime,
    new_run_id,
    run_joystick_owner,
    save_observation_images,
)
from .cell import (
    CellConfig,
    CellFault,
    FakeJoystickOwner,
    HardwareConfirmationRequired,
    Journal,
    MotionOwnership,
    OperatorInput,
    StopResult,
    TerminalOperator,
    UnboundConfigError,
    build_live_clients,
    file_sha256,
    go_home,
    hard_abort,
    is_unbound,
    load_cell_config,
    wait_settled,
    write_json,
)
from .geometry import COMPONENTS, anchor_return_waypoints, resolve_direction
from .probe_review import SESSION_OUTCOME_KEYS, record_review

SESSION_SCHEMA = "terminal_heavy_probe_session.v2"
ANCHOR_SCHEMA = "probe_session_anchor.v1"
EXIT_OK, EXIT_REFUSED, EXIT_HALT = 0, 2, 3


class SessionHalt(Exception):
    """Stop the session with the arm stopped; no reset, no further motion."""


@dataclass
class Anchor:
    anchor_id: str
    kind: str  # "home" | "joystick"
    created_for_component: str | None
    parent_anchor_id: str | None
    joints: list[float]
    gripper_raw: int
    tcp_pose_recorded: list[float]
    tcp_pose_fk: list[float] | None
    near_intent: str | None
    path: str
    route_commissioned: bool = False

    def summary(self) -> str:
        made = "HOME" if self.kind == "home" else f"joystick, set for {self.created_for_component}"
        return f"{self.anchor_id} ({made})"


@dataclass
class SessionState:
    session_id: str
    session_dir: Path
    component: str
    anchor: Anchor
    references: dict[str, Reference | None] = field(default_factory=dict)
    trials: list[dict[str, Any]] = field(default_factory=list)
    anchors: list[str] = field(default_factory=list)
    halted: str | None = None
    last_outcome: str | None = None


def start_class(anchor: Anchor, component: str) -> str:
    if anchor.kind == "home":
        return "ordinary_home"
    return "joystick_near" if anchor.created_for_component == component else "retained_anchor_cross_component"


# ---------------------------------------------------------------------------
# Per-component readiness (no clients)
# ---------------------------------------------------------------------------


def load_component_reference(cell: CellConfig, component: str) -> tuple[Reference | None, list[str]]:
    """The component's OWN evaluator G (never another component's). Unbound = None."""
    path = cell.component(component).reference_path
    if path is None:
        return None, []
    try:
        ref = load_reference(path, expected_component=component)
    except UnboundConfigError as exc:
        return None, exc.problems
    problems = []
    if ref.board_id != cell.board_id:
        problems.append(f"reference board {ref.board_id!r} != cell board {cell.board_id!r}")
    if ref.target_instance_id != cell.component(component).target_instance_id:
        problems.append(f"reference target instance {ref.target_instance_id!r} != cell {cell.component(component).target_instance_id!r}")
    try:
        if ref.transform_id != cell.tcp_transform().transform_id:
            problems.append(f"reference transform {ref.transform_id!r} != cell transform")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"cell transform: {exc}")
    ref_cfg = ref.raw.get("source_config_id")
    if cell.source_config_id and ref_cfg and ref_cfg != cell.source_config_id:
        problems.append(f"reference source_config_id {ref_cfg!r} != cell {cell.source_config_id!r}")
    return (None if problems else ref), problems


def component_problems(cell: CellConfig, probe: P.ProbeConfig, registry: dict[str, str], component: str) -> list[str]:
    """Purpose-specific readiness for the qualitative A probe.

    Always required: the component entry, its native prompt and native STOP rule
    (shared TCP/workspace/freshness/motion/reset safeguards are validated at the
    cell level). Evaluation-only bindings (target instance, axis map, region,
    crop, static-capture gripper preset) are NOT required for a G-free probe:
    geometry and instance attribution are then recorded as unknown. If an
    evaluator G is bound, its identity and every scoring binding are required.
    """
    p: list[str] = []
    if component not in (cell.raw.get("components") or {}):
        return [f"components.{component} missing from cell config"]
    if component not in registry:
        p.append(f"no native task prompt for {component!r} in the registry")
    try:
        probe.stop_rule(component)
    except UnboundConfigError as exc:
        p.extend(exc.problems)
    prof = cell.component(component)
    if prof.reference_path is not None:
        scoring = [x for x in prof.problems(f"components.{component}", require_reference=True) if not (".crop." in x or ".gripper." in x)]
        p.extend(f"{x} (required because an evaluator G is bound)" for x in scoring)
        if not scoring:
            _ref, rp = load_component_reference(cell, component)
            p.extend(rp)
    return p


def g_free_attribution(cell: CellConfig, component: str) -> dict[str, Any]:
    prof = cell.component(component)
    tid = prof.raw.get("target_instance_id")
    return {"evaluator_reference_bound": prof.reference_path is not None, "geometry": "scored_against_bound_G" if prof.reference_path is not None else "unknown_no_evaluator_G", "target_instance_id": None if is_unbound(tid) else str(tid), "target_instance_attribution": "declared_in_cell" if not is_unbound(tid) else "unknown_not_attributed"}


def _escape_for(cell: CellConfig, component: str, references: dict[str, Reference | None]) -> tuple[np.ndarray | None, str | None]:
    spec = cell.component(component).path_constraints.get("escape_direction")
    ref = references.get(component)
    vec, why = resolve_direction(spec, None if ref is None else ref.command_pose6)
    return vec, why


def custom_route_status(cell: CellConfig, anchor: Anchor, trial_component: str, references: dict[str, Reference | None]) -> dict[str, Any]:
    """Whether the bounded return route to ``anchor`` after a ``trial_component`` trial is bound."""
    route = cell.anchor_reset_route()
    missing: list[str] = []
    clearance = route.get("escape_clearance_m")
    safe_z = route.get("safe_transit_z_m")
    if is_unbound(clearance) or not isinstance(clearance, (int, float)) or isinstance(clearance, bool) or clearance <= 0:
        missing.append("anchor_reset_route.escape_clearance_m")
    if is_unbound(safe_z) or not isinstance(safe_z, (int, float)) or isinstance(safe_z, bool):
        missing.append("anchor_reset_route.safe_transit_z_m")
    e_trial, why_t = _escape_for(cell, trial_component, references)
    if e_trial is None:
        missing.append(f"components.{trial_component}.path_constraints.escape_direction ({why_t})")
    e_anchor, why_a = _escape_for(cell, anchor.created_for_component, references) if anchor.created_for_component else (None, "anchor has no component")
    if e_anchor is None:
        missing.append(f"components.{anchor.created_for_component}.path_constraints.escape_direction ({why_a})")
    return {"ready": not missing, "missing": missing, "clearance_m": clearance, "safe_transit_z_m": safe_z, "escape_trial_base": None if e_trial is None else e_trial.tolist(), "escape_anchor_base": None if e_anchor is None else e_anchor.tolist()}


def trial_block_reasons(cell: CellConfig, state: SessionState) -> list[str]:
    if state.anchor.kind == "home":
        return []
    st = custom_route_status(cell, state.anchor, state.component, state.references)
    return [] if st["ready"] else [f"custom-anchor return route unbound: {m}" for m in st["missing"]]


# ---------------------------------------------------------------------------
# Anchors and return checks
# ---------------------------------------------------------------------------


def verify_at(rt: Any, joints: list[float], tol: float, tag: str) -> tuple[dict[str, Any], Any]:
    """Measured arrival check: settled, fresh, every joint within the engineering tolerance."""
    settle = wait_settled(rt.clients.obs, rt.cell.motion().settle, clock=rt.clock, sleep=rt.sleep)
    obs = rt.observe()
    dev = float(np.max(np.abs(np.asarray(obs.joint_positions)[:6] - np.asarray(joints)[:6])))
    ok = bool(settle.settled and obs.fresh and dev <= tol)
    out = {"tag": tag, "ok": ok, "settled": settle.settled, "fresh": obs.fresh, "freshness_reasons": obs.freshness["reasons"], "max_abs_joint_deviation_rad": dev, "engineering_return_tolerance_rad": tol, "measured_joints": obs.joint_positions, "target_joints": [float(v) for v in joints], "settle": settle.to_dict()}
    rt.journal.write("return_check", **out)
    return out, obs


def make_anchor(rt: Any, state_dir: Path, anchor_id: str, kind: str, component: str | None, parent: str | None, obs: Any, crop: dict[str, Any] | None, *, near_intent: str | None, joystick_receipt: dict[str, Any] | None, settle: dict[str, Any], extra: dict[str, Any] | None = None) -> Anchor:
    adir = state_dir / "anchors"
    images = save_observation_images(obs, adir, anchor_id, crop)
    path = adir / f"{anchor_id}.json"
    doc = {
        "schema_version": ANCHOR_SCHEMA,
        "anchor_id": anchor_id,
        "kind": kind,
        "created_for_component": component,
        "parent_anchor_id": parent,
        "created_at": obs.captured_at,
        "measured": {"joint_positions": obs.joint_positions, "gripper_raw": obs.gripper_raw, "gripper_norm": obs.gripper_norm, "tcp_pose_recorded": obs.tcp_pose_recorded, "tcp_pose_fk": obs.tcp_pose_fk, "tcp_pose_raw_live": obs.tcp_pose_raw_live, "state_timestamp": obs.state_timestamp, "state_timestamp_source": obs.state_timestamp_source, "wrist_timestamp": obs.wrist_timestamp, "base_timestamp": obs.base_timestamp, "freshness": obs.freshness},
        "settle": settle,
        "images": images,
        "near_intent": near_intent,
        "joystick_receipt": joystick_receipt,
        "stored_only_in_session_dir": True,
        "global_home_files_written": False,
        "not_a_qualified_near_start_for_other_components": kind != "home",
        **(extra or {}),
    }
    write_json(path, doc)
    rt.journal.write("anchor_saved", anchor_id=anchor_id, kind=kind, created_for_component=component, parent_anchor_id=parent, path=str(path))
    return Anchor(anchor_id=anchor_id, kind=kind, created_for_component=component, parent_anchor_id=parent, joints=list(obs.joint_positions), gripper_raw=int(obs.gripper_raw), tcp_pose_recorded=list(obs.tcp_pose_recorded), tcp_pose_fk=None if obs.tcp_pose_fk is None else list(obs.tcp_pose_fk), near_intent=near_intent, path=str(path))


# ---------------------------------------------------------------------------
# Reset to the CURRENT anchor
# ---------------------------------------------------------------------------


def reset_to_anchor(rt: Any, op: OperatorInput, state: SessionState, trial_component: str, outcome: P.TrialOutcome, tol: float) -> dict[str, Any]:
    anchor = state.anchor
    ownership = MotionOwnership(rt.journal)
    rec: dict[str, Any] = {"anchor_id": anchor.anchor_id, "anchor_kind": anchor.kind, "trial_component": trial_component, "parts": [], "ok": False}
    rt.journal.write("reset_begin", anchor_id=anchor.anchor_id, kind=anchor.kind)
    terminal_pose = [float(v) for v in np.asarray(rt.clients.robot.get_tcp_pose_raw(), dtype=float).reshape(-1)[:6]]
    rec["terminal_pose_recorded"] = terminal_pose
    if anchor.kind == "home":
        st = custom_route_status(rt.cell, Anchor("HOME", "joystick", trial_component, None, [], 0, [], None, None, ""), trial_component, state.references)
        stop_for_home = StopResult(**outcome.stop) if outcome.stop else None
        if st["ready"]:
            legs = anchor_return_waypoints(terminal_pose, terminal_pose, st["escape_trial_base"], st["escape_trial_base"], float(st["clearance_m"]), float(st["safe_transit_z_m"]))
            pre = [leg for leg in legs if leg[0] in ("escape", "rise_to_transit")]
            with op.keys():
                part = execute_linear_legs(rt, ownership, pre, tag="pre_home_escape")
            rec["parts"].append(part)
            if not part["ok"]:
                rec["reason"] = "pre_home_escape_failed"
                return rec
            stop_for_home = StopResult(**part["stop"])
            rec["pre_home_escape"] = "bound_and_executed"
        else:
            rec["pre_home_escape"] = {"status": "unbound_direct_home_v1_primitive", "missing": st["missing"]}
        pre_settle = wait_settled(rt.clients.obs, rt.cell.motion().settle, clock=rt.clock, sleep=rt.sleep)
        with op.keys():
            home = go_home(rt.clients.robot, rt.clients.obs, rt.cell, ownership, stop_result=stop_for_home, pre_settle=pre_settle, authorized=True, clock=rt.clock, sleep=rt.sleep)
            key = op.poll()
        rec["go_home"] = home.to_dict()
        if key in ("s", "q"):
            if key == "q":
                rec["hard_abort"] = hard_abort(rt.clients.robot).to_dict()
            rec["reason"] = f"operator_{key}_during_reset"
            return rec
        if not home.ok:
            rec["reason"] = f"home_failed:{home.reason}"
            return rec
    else:
        st = custom_route_status(rt.cell, anchor, trial_component, state.references)
        rec["route_status"] = st
        if not st["ready"]:  # checked before the trial; re-checked here, never substituted
            rec["reason"] = "custom_route_unbound"
            return rec
        legs = anchor_return_waypoints(terminal_pose, anchor.tcp_pose_recorded, st["escape_trial_base"], st["escape_anchor_base"], float(st["clearance_m"]), float(st["safe_transit_z_m"]))
        up = [leg for leg in legs if leg[0] in ("escape", "rise_to_transit")]
        down = [leg for leg in legs if leg[0] not in ("escape", "rise_to_transit")]
        commissioning = bool(rt.live and not anchor.route_commissioned)
        rec["first_use_commissioning"] = commissioning
        for name, leg_set in (("raise", up), ("enter", down)):
            if commissioning:
                for leg in leg_set:
                    if not rt.operator.confirm(f"[LIVE first-use route to {anchor.anchor_id}] leg {leg[0]} -> xyz {[round(v, 4) for v in leg[1][:3]]}", "GO"):
                        rec["reason"] = f"operator_declined_route_leg:{leg[0]}"
                        return rec
                    with op.keys():
                        part = execute_linear_legs(rt, ownership, [leg], tag=f"anchor_route_{leg[0]}")
                    rec["parts"].append(part)
                    if not part["ok"]:
                        rec["reason"] = f"route_leg_failed:{leg[0]}"
                        return rec
            else:
                with op.keys():
                    part = execute_linear_legs(rt, ownership, leg_set, tag=f"anchor_route_{name}")
                rec["parts"].append(part)
                if not part["ok"]:
                    rec["reason"] = f"route_part_failed:{name}"
                    return rec
            if name == "raise":
                ownership.acquire("script")
                try:
                    rt.clients.robot.set_gripper(int(anchor.gripper_raw))
                finally:
                    ownership.release("script")
                rec["gripper_restored_raw"] = int(anchor.gripper_raw)
        anchor.route_commissioned = True
    check, _obs = verify_at(rt, anchor.joints, tol, f"reset_to_{anchor.anchor_id}")
    rec["return_check"] = check
    rec["ok"] = bool(check["ok"])
    if not rec["ok"]:
        rec["reason"] = "return_check_failed"
    return rec


# ---------------------------------------------------------------------------
# Session loop
# ---------------------------------------------------------------------------

MENU = (
    "\n[{sid}] component={comp}  anchor={anchor}  start_class={cls}  trials={n}  last={last}\n"
    "{blocked}"
    "  Enter = START trial now from this anchor   (s = stop, q = hard abort, single key)\n"
    "  2     = reposition start with joystick (R34 finishes)\n"
    "  3     = change component (keeps this anchor)\n"
    "  quit  = end session\n> "
)


def choose_component(op: OperatorInput, available: dict[str, list[str]], current: str | None = None) -> str | None:
    lines = ["Select component:"]
    for i, c in enumerate(COMPONENTS, 1):
        tag = "" if not available[c] else f"   [unavailable: {'; '.join(available[c][:3])}{' ...' if len(available[c]) > 3 else ''}]"
        lines.append(f"  {i} = {c}{' (current)' if c == current else ''}{tag}")
    while True:
        ans = op.ask("\n".join(lines) + "\n(number/name, or quit)> ")
        if ans is None or ans.strip() == "quit":
            return None
        a = ans.strip()
        c = COMPONENTS[int(a) - 1] if a.isdigit() and 1 <= int(a) <= len(COMPONENTS) else a
        if c not in COMPONENTS:
            op.show(f"unknown component {a!r}")
            continue
        if available[c]:
            op.show(f"{c} unavailable: {available[c]}")
            continue
        return c


def ask_outcome(op: OperatorInput, summary: str, anchor: Anchor) -> tuple[str, str] | None:
    op.show(summary)
    while True:
        ans = op.ask(f"Approach succeeded? y / n / ? (uncertain)  [after saving, the arm returns to {anchor.anchor_id}]: ")
        if ans is None:
            return None
        a = ans.strip()
        if a in SESSION_OUTCOME_KEYS:
            break
        op.show("answer y, n or ?")
    notes = op.ask("Notes (Enter to skip): ")
    if notes is None:
        return None
    return SESSION_OUTCOME_KEYS[a], notes.strip()


def _closure(trial_dir: Path, outcome: P.TrialOutcome) -> tuple[bool, str]:
    if outcome.hard_abort:
        return False, "hard_abort"
    if outcome.fault:
        return False, f"fault:{outcome.fault}"
    if not (outcome.stop and outcome.stop.get("ok")):
        return False, "stop_not_confirmed"
    term = trial_dir / "terminal_record.json"
    if not term.exists() or not (trial_dir / "trial.json").exists():
        return False, "terminal_record_not_saved"
    if json.loads(term.read_text()).get("settled") is not True:
        return False, "terminal_not_settled"
    return True, "normal"


def run_trial_from_anchor(rt: Any, op: OperatorInput, state: SessionState, *, probe: P.ProbeConfig, registry: dict[str, str], policy: P.PolicyTransport, tol: float, save_all_native: bool) -> None:
    comp = state.component
    idx = len(state.trials)
    trial_id = f"{state.session_id}__t{idx:03d}"
    trial_dir = state.session_dir / "trials" / trial_id
    check, _obs = verify_at(rt, state.anchor.joints, tol, f"start_{trial_id}")
    if not check["ok"]:
        raise SessionHalt(f"start check failed at {state.anchor.anchor_id}: arm not verified at the anchor ({check['max_abs_joint_deviation_rad']:.4g} rad, settled={check['settled']}, fresh={check['fresh']})")
    cls = start_class(state.anchor, comp)
    ref = state.references.get(comp)
    extra = {
        "session_schema": SESSION_SCHEMA,
        "session_id": state.session_id,
        "trial_index": idx,
        "start_class": cls,
        "start_anchor_id": state.anchor.anchor_id,
        "anchor_kind": state.anchor.kind,
        "anchor_created_for_component": state.anchor.created_for_component,
        "anchor_path": state.anchor.path,
        "start_check": check,
        "reference_id": None if ref is None else ref.reference_id,
        "reference_role": "evaluator_only_never_policy_input",
        "attribution": g_free_attribution(rt.cell, comp),
        "retained_anchor_not_qualified_near_start": cls == "retained_anchor_cross_component",
    }
    rt.journal.write("trial_start_confirmed_by_menu_enter", trial_id=trial_id, start_class=cls, anchor_id=state.anchor.anchor_id)
    if cls == "retained_anchor_cross_component":
        op.show(f"note: anchor {state.anchor.anchor_id} was set for {state.anchor.created_for_component}; this {comp} trial is labelled retained_anchor_cross_component")
    with op.keys():
        outcome = P.run_trial(rt, probe=probe, component=comp, mode=cls, trial_id=trial_id, trial_dir=trial_dir, prompt=registry[comp], policy=policy, reference=ref, joystick_owner=None, home_after=False, save_all_native=save_all_native, start_mode="anchor", interrupt_is_hard_abort=True, trial_extra=extra)
    row = {"trial_id": trial_id, "component": comp, "start_class": cls, "anchor_id": state.anchor.anchor_id, "stop_source": outcome.stop_source, "native_stop_fired": outcome.native_stop_fired, "hard_abort": outcome.hard_abort, "fault": outcome.fault}
    state.trials.append(row)
    normal, why = _closure(trial_dir, outcome)
    row["closure"] = why
    if not normal:
        raise SessionHalt(f"trial {trial_id} closed abnormally ({why}); no reset, session halted")
    authority = {"manual_stop": "operator s (manual stop)", "model_stop_token": "native model STOP", "timeout": "max steps", "budget_exhausted": "trial time budget"}.get(outcome.stop_source, outcome.stop_source)
    summary = f"Trial {trial_id} closed: stop={outcome.stop_source} [{authority}] | release={outcome.stop.get('motion_state')} ok | settled"
    ans = ask_outcome(op, summary, state.anchor)
    if ans is None:
        raise SessionHalt(f"no outcome recorded for {trial_id} (input closed); not resetting")
    label, notes = ans
    review = record_review(trial_dir / "trial.json", outcome=label, near_intent=state.anchor.near_intent or "unspecified", block_id=f"{state.session_id}:{state.anchor.anchor_id}", notes=notes, session={"session_id": state.session_id, "trial_index": idx, "anchor_id": state.anchor.anchor_id, "start_class": cls, "anchor_created_for_component": state.anchor.created_for_component})
    rt.journal.write("review_saved", trial_id=trial_id, approach_outcome=review["approach_outcome"], path=str(trial_dir / "operator_review.json"))
    row["approach_outcome"] = label
    state.last_outcome = label
    reset = reset_to_anchor(rt, op, state, comp, outcome, tol)
    write_json(trial_dir / "reset.json", reset)
    rt.journal.write("reset_end", trial_id=trial_id, ok=reset["ok"], reason=reset.get("reason"))
    if not reset["ok"]:
        raise SessionHalt(f"reset to {state.anchor.anchor_id} failed ({reset.get('reason')}); arm stopped where it is, session halted")


def reposition(rt: Any, op: OperatorInput, state: SessionState, joystick_owner_factory: Callable[[], Any], tol: float) -> None:
    ownership = MotionOwnership(rt.journal)
    owner = joystick_owner_factory()
    rt.journal.write("reposition_begin", from_anchor=state.anchor.anchor_id, component=state.component)
    try:
        with op.keys():
            receipt = run_joystick_owner(rt, ownership, owner)
    except CellFault as exc:
        raise SessionHalt(f"joystick repositioning ended without a clean finish ({exc}); arm displaced, session halted") from exc
    settle = wait_settled(rt.clients.obs, rt.cell.motion().settle, clock=rt.clock, sleep=rt.sleep)
    if not settle.settled:
        raise SessionHalt("arm did not settle after joystick repositioning; session halted")
    obs = rt.observe()
    if not obs.fresh:
        raise SessionHalt(f"no fresh measured state after repositioning ({obs.freshness['reasons']}); session halted")
    intent = op.ask("Near-start intent for this anchor (Enter = unspecified): ")
    if intent is None:
        raise SessionHalt("input closed during anchor creation; session halted")
    n = len(state.anchors)
    anchor = make_anchor(rt, state.session_dir, f"A{n:03d}", "joystick", state.component, state.anchor.anchor_id, obs, rt.cell.component(state.component).crop, near_intent=intent.strip() or "unspecified", joystick_receipt=receipt, settle=settle.to_dict(), extra={"route_status_at_creation": custom_route_status(rt.cell, Anchor("tmp", "joystick", state.component, None, [], 0, [], None, None, ""), state.component, state.references)})
    state.anchor = anchor
    state.anchors.append(anchor.anchor_id)
    blocked = trial_block_reasons(rt.cell, state)
    op.show(f"anchor {anchor.anchor_id} saved (measured, settled)." + ("" if not blocked else " Trials from it are REFUSED until bound: " + "; ".join(blocked)))


def session_loop(rt: Any, op: OperatorInput, state: SessionState, *, cell: CellConfig, probe: P.ProbeConfig, registry: dict[str, str], policy: P.PolicyTransport, tol: float, joystick_owner_factory: Callable[[], Any], save_all_native: bool) -> None:
    while True:
        blocked = trial_block_reasons(cell, state)
        text = MENU.format(sid=state.session_id, comp=state.component, anchor=state.anchor.summary(), cls=start_class(state.anchor, state.component), n=len(state.trials), last=state.last_outcome or "-", blocked="" if not blocked else "  ** Enter is REFUSED: " + "; ".join(blocked) + "\n")
        ans = op.ask(text)
        if ans is None or ans.strip() == "quit":
            rt.journal.write("session_quit", reason="operator_quit" if ans is not None else "input_closed")
            return
        a = ans.strip()
        if a == "":
            if blocked:
                rt.journal.write("trial_refused_at_anchor", anchor_id=state.anchor.anchor_id, reasons=blocked)
                op.show("trial refused (arm stays at the anchor): " + "; ".join(blocked))
                continue
            run_trial_from_anchor(rt, op, state, probe=probe, registry=registry, policy=policy, tol=tol, save_all_native=save_all_native)
        elif a == "2":
            reposition(rt, op, state, joystick_owner_factory, tol)
        elif a == "3":
            avail = {c: component_problems(cell, probe, registry, c) for c in COMPONENTS}
            new = choose_component(op, avail, current=state.component)
            if new is None:
                continue
            ref, _rp = load_component_reference(cell, new)
            state.references[new] = ref
            rt.journal.write("component_changed", old=state.component, new=new, anchor_id=state.anchor.anchor_id, reference_id=None if ref is None else ref.reference_id, prompt_sha256=canonical_hash(registry[new]))
            state.component = new
        else:
            op.show(f"unknown choice {a!r}")


def _sim_policy(probe: P.ProbeConfig, name: str) -> P.PolicyTransport:
    expected = probe.expected_server_metadata()
    return {
        "hold": lambda: P.FakePolicy(expected, mode="hold"),
        "drift": lambda: P.FakePolicy(expected, mode="drift"),
        "stop_after_2": lambda: P.FakePolicy(expected, mode="hold", stop_after_queries=2),
        "stop_each_2": lambda: _StopEvery(expected, 2),
        "fail": lambda: P.FakePolicy(expected, fail_at_query=1),
        "wrong_identity": lambda: P.FakePolicy({**expected, "model_id": "vanilla_sft_other_model"}, mode="hold"),
    }[name]()


class _StopEvery(P.FakePolicy):
    """Sim: every trial's 3rd query emits a native STOP (holds position before)."""

    def __init__(self, metadata: dict[str, Any], k: int):
        super().__init__(metadata, mode="hold")
        self.k = int(k)
        self._since = 0

    def infer(self, request: dict[str, Any]) -> np.ndarray:
        self._since += 1
        if self._since > self.k:
            self._since = 0
            self.requests.append({"_keys": sorted(request.keys())})
            self.queries += 1
            q = np.asarray(request["observation/state"], dtype=float)[:6]
            chunk = np.zeros((10, 7))
            chunk[:, :6] = q
            chunk[:, 6] = 0.99
            return chunk
        return super().infer(request)


def add_parser(sub: Any) -> None:
    s = sub.add_parser("session", help="[UNPROMOTED PROTOTYPE, not the selected A entry; use `python -m frontier_disassembly.experiment_a`] continuous session")
    s.add_argument("--config", required=True)
    s.add_argument("--cell", required=True)
    s.add_argument("--run-root", required=True)
    s.add_argument("--session-id", default=None)
    s.add_argument("--save-all-native", action="store_true")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true")
    g.add_argument("--live", action="store_true")
    s.add_argument("--confirm-hardware", action="store_true")
    s.add_argument("--sim-policy", default="stop_each_2", choices=("hold", "drift", "stop_after_2", "stop_each_2", "fail", "wrong_identity"))


def cmd_session(args: argparse.Namespace, *, operator: OperatorInput | None = None, clock=time.time, sleep=time.sleep, live_builder=build_live_clients, policy: P.PolicyTransport | None = None, joystick_owner_factory: Callable[[], Any] | None = None, sim_overrides: dict[str, Any] | None = None) -> int:
    probe = P.load_probe_config(args.config)
    probe.validate()
    cell = load_cell_config(args.cell)
    registry = P.load_task_registry(probe.raw["task_registry_path"])
    tol = cell.anchor_return_tolerance_rad()  # automatic-reset gate; refuses before any connection
    shared = cell.problems([])  # TCP transform, workspace, HOME, motion, endpoints: always required
    if shared:
        raise UnboundConfigError(shared)
    if args.live and not args.confirm_hardware:
        raise HardwareConfirmationRequired("live session requires --confirm-hardware")
    op = operator or TerminalOperator()
    if args.live and isinstance(op, TerminalOperator) and not op.is_tty():
        raise UnboundConfigError(["live session requires an interactive TTY on stdin (single-key s/q); refusing before any connection"])
    available = {c: component_problems(cell, probe, registry, c) for c in COMPONENTS}
    component = choose_component(op, available)
    if component is None:
        return EXIT_OK
    session_id = args.session_id or new_run_id("session")
    session_dir = Path(args.run_root) / session_id
    if session_dir.exists():
        raise UnboundConfigError([f"session dir exists, refusing overwrite: {session_dir}"])
    session_dir.mkdir(parents=True)
    journal = Journal(session_dir / "journal.jsonl", clock=clock)
    protected = {"cell_config": (args.cell, file_sha256(args.cell))}
    motion_started = False
    # Component bindings were validated purpose-specifically above; the runtime
    # validates the shared cell contract (no evaluation-only component fields).
    rt = make_runtime(cell, [], sim=args.sim, live=args.live, confirm_hardware=args.confirm_hardware, journal=journal, operator=op, clock=clock, sleep=sleep, sim_overrides=sim_overrides, live_builder=live_builder)
    state: SessionState | None = None
    exit_code = EXIT_OK
    manifest: dict[str, Any] = {}
    try:
        if policy is None:
            if args.live:
                srv = probe.raw["policy_server"]
                to = probe.runtime.get("policy_timeouts_s") or {}
                policy = P.LiveOpenPIPolicy(str(srv["host"]), int(srv["port"]), connect_timeout_s=float(to.get("connect", 10.0)), metadata_timeout_s=float(to.get("metadata", 10.0)), warmup_timeout_s=float(to.get("cold_start_inference", 120.0)), infer_timeout_s=float(to.get("inference", 2.0)))
            else:
                policy = _sim_policy(probe, args.sim_policy)
        if joystick_owner_factory is None:
            if args.live:
                from .cell import LiveJoystickOwner

                jp = cell.joystick_paths()
                joystick_owner_factory = lambda: LiveJoystickOwner(rt.clients.robot, jp["donor_root"], default_button_map=jp["default_button_map"], correction_button_map=jp["correction_button_map"], clock=clock, sleep=sleep)  # noqa: E731
            else:
                joystick_owner_factory = lambda: FakeJoystickOwner(rt.clients.robot, moves=[([0.0, 0.0, -0.02, 0.0, 0.0, 0.0], 0.5)])  # noqa: E731
        served = policy.metadata()
        mismatches = P.verify_served_identity(served, probe)
        identity = {"served_metadata": served, "expected": probe.expected_server_metadata(), "mismatches": mismatches, "verified": not mismatches, "verified_once_per_session": True}
        write_json(session_dir / "served_identity.json", identity)
        journal.write("served_identity", **identity)
        if mismatches:
            raise UnboundConfigError([f"served policy identity does not match: {m}" for m in mismatches])
        manifest = {
            "schema_version": SESSION_SCHEMA,
            "session_id": session_id,
            "cell_id": cell.cell_id,
            "board_id": cell.board_id,
            "source_config_id": cell.source_config_id,
            "model": probe.raw["model"],
            "served_identity": identity,
            "runtime_profile": probe.runtime,
            "gripper_cap_profile": probe.gripper_cap().to_dict(),
            "cell_config_hash": canonical_hash(cell.raw),
            "probe_config_hash": canonical_hash(probe.raw),
            "cell_config_file_sha256_at_start": protected["cell_config"][1],
            "home_joints_from_cell": cell.home_joints_rad,
            "home_source_note": cell.raw.get("home", {}).get("source"),
            "engineering_return_tolerance_rad": tol,
            "clients_mode": rt.clients.mode,
            "package_version": PACKAGE_VERSION,
            "keyboard": "fd-level single-byte s/q in cbreak during motion; tcflush before every line prompt",
            "no_skill_executed": True,
        }
        write_json(session_dir / "run_manifest.json", manifest)
        # ---- initial HOME anchor (one typed GO) ----
        ownership = MotionOwnership(journal)
        pre = wait_settled(rt.clients.obs, cell.motion().settle, clock=clock, sleep=sleep)
        if not pre.settled:
            raise SessionHalt("arm not settled before the session HOME move; nothing commanded")
        if not rt.confirm_motion("session start: move to HOME (becomes anchor A000)"):
            journal.write("session_quit", reason="operator_declined_home")
            return EXIT_REFUSED
        motion_started = True
        with op.keys():
            home = go_home(rt.clients.robot, rt.clients.obs, cell, ownership, stop_result=StopResult(True, "none", [], [], False, "primitive_returned"), pre_settle=pre, authorized=True, clock=clock, sleep=sleep)
        journal.write("session_home", **home.to_dict())
        if not home.ok:
            raise SessionHalt(f"session HOME move failed: {home.reason}")
        check, obs = verify_at(rt, cell.home_joints_rad, tol, "session_home_vs_cell_home")
        if not check["ok"]:
            raise SessionHalt("arm not verified at HOME after the session HOME move")
        anchor = make_anchor(rt, session_dir, "A000", "home", None, None, obs, cell.component(component).crop, near_intent=None, joystick_receipt=None, settle=check["settle"], extra={"home_check_vs_cell_home": check})
        ref, _ = load_component_reference(cell, component)
        state = SessionState(session_id=session_id, session_dir=session_dir, component=component, anchor=anchor, references={component: ref}, anchors=["A000"])
        session_loop(rt, op, state, cell=cell, probe=probe, registry=registry, policy=policy, tol=tol, joystick_owner_factory=joystick_owner_factory, save_all_native=args.save_all_native)
    except SessionHalt as exc:
        exit_code = EXIT_HALT
        journal.write("session_halt", reason=str(exc), reset_attempted_after_halt=False)
        op.show(f"SESSION HALTED: {exc}")
        if state is not None:
            state.halted = str(exc)
    except KeyboardInterrupt:
        exit_code = EXIT_HALT
        stop = hard_abort(rt.clients.robot)
        journal.write("session_halt", reason="ctrl_c", hard_abort=stop.to_dict(), reset_attempted_after_halt=False)
        op.show("SESSION HALTED: Ctrl+C (full stop stack issued, no reset)")
        if state is not None:
            state.halted = "ctrl_c"
    except Exception as exc:  # noqa: BLE001 - after motion, every unexpected error halts stopped
        if not motion_started:
            raise
        exit_code = EXIT_HALT
        stop = hard_abort(rt.clients.robot)
        reason = f"unexpected_error_after_motion:{type(exc).__name__}:{exc}"
        journal.write("session_halt", reason=reason, hard_abort=stop.to_dict(), reset_attempted_after_halt=False)
        op.show(f"SESSION HALTED: {reason} (full stop stack issued, no reset)")
        if state is not None:
            state.halted = reason
    finally:
        rt.clients.close()
        if policy is not None:
            policy.close()
        if manifest:
            cell_after = file_sha256(args.cell)
            manifest.update({
                "ended_at": clock(),
                "exit_code": exit_code,
                "halted": None if state is None else state.halted,
                "trials": [] if state is None else state.trials,
                "anchors": [] if state is None else state.anchors,
                "cell_config_file_sha256_at_end": cell_after,
                "cell_config_unchanged": cell_after == protected["cell_config"][1],
            })
            write_json(session_dir / "run_manifest.json", manifest)
    print(json.dumps({"session_dir": str(session_dir), "exit_code": exit_code, "trials": [] if state is None else state.trials, "halted": None if state is None else state.halted}, indent=2, default=str))
    return exit_code
