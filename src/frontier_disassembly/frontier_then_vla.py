"""Astra, then the VLA, in ONE program (new entry; frontier_approach, experiment_a_near and experiment A are unchanged).

T3 serves the VLA, whichever model that is; this program asks it for its actions and carries them out where Astra's decisions ended.

    python -m frontier_disassembly.frontier_then_vla --live --confirm-hardware \\
        --vla one-step --level 3 --decisions 1 --freeze-knowledge --knowledge-dir <the library's folder>

``frontier_approach.main`` runs once, with two of its module globals rebound for that call (``FrontierSession`` -> ``ThenVLASession``,
``NO_POLICY`` -> the real T3 address) and experiment A's runner profile set to experiment_a_near's 30 Hz one. Every option of
frontier_approach works as there. A trial is frontier_approach's trial, unchanged up to its result line and its record
(``frontier_trial.json``: where Astra's decisions left the gripper, measured against G). Then, where the arm stands:

* the VLA that T3 serves is asked and its answer is carried out by experiment_a_near's own code, through the donor's rollout runner
  as in that entry. ``--vla frames``: the 30 Hz three-view model, 10-action chunks, until its own STOP, ``s`` or the step limit.
  ``--vla one-step``: one policy call and one straight moveL to the goal of its first action (not further than
  ``experiment_a_near.ONE_STEP_LIMITS``, not below G - 5 mm). T3 publishes no model name, so the launch has to say which of the two it
  serves: a frame-wise model run as one-step would stop after 1/30 s of motion, a one-step model run frame-wise would be stepped
  toward its goal by the joint clip. The request (three views, the approach prompt of ``--prompt-config``), the gripper rule
  (never beyond the component's taught opening) and the T3 check with one warm-up query at the launch are experiment_a_near's;
* after the settled stop the pose is measured against G with the same verdict (``golden_pose.verdict``), the three views are saved,
  and ``then_vla.json`` is written beside the trial record; the donor's own rollout record of the VLA part goes to
  ``<run>/vla_frames`` or ``<run>/vla_one_step`` under the same placement, component and trial number;
* the verdict that follows (the operator's, or the program's with ``--auto-verdict``) is about the pose AFTER the VLA;
* keys during the VLA part: ``s`` ends it (the pose is measured and judged; an automatic loop ends after that trial, in both modes),
  ``q`` halts (the donor's full stop when the arm may be moving), Ctrl+C sends the hard stop through a fresh client and halts. A key
  typed between Astra's last move and the VLA part's header is flushed: only Ctrl+C keeps the VLA part from starting;
* no turn is asked of Astra after the trial (no REFLECT, no RESULT): the entry tests a fixed library.

The VLA runs only after a trial that ended by ``DONE`` or at the decision limit with a settled, measured pose. ``--no-g`` is refused:
the floor and the result need G.

The trial floor, G - 5 mm (``frontier_approach.LIMITS["floor_below_G_m"]``), holds for the VLA part as for Astra's moves. One-step:
experiment_a_near's own rule (a goal below it is refused, nothing moves). Frame-wise: every joint target that is about to be SENT to the
robot (after the donor adapter's own step limit, in either joint execution mode) is turned into a TCP height
(``geometry.pose_after_joint_change`` from the pose measured at the start of the VLA part); the first one below the floor is not sent
and the VLA part ends there like after ``s`` (``floor_stop`` in the record). Why it is there: asked offline from Astra's
recorded stops, the one-step checkpoint's goal lay a median 4.5 mm below G on the placement its training data does not
contain (15 of 40 below G - 5 mm, down to 13 mm), and a frame-wise model heading there has nothing else that stops it before the board.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import experiment_a as A
from . import experiment_a_near as N
from . import experiment_b as B
from . import frontier_approach as FA
from . import golden_pose as GP
from .geometry import pose_after_joint_change

RECORD_NAME = "then_vla.json"  # beside frontier_trial.json
SCHEMA = "frontier_then_vla.v1"
MODES = {"frames": "vla_frames", "one-step": "vla_one_step"}  # --vla -> the model id of the VLA part's own trial folder
DEFAULT_PROMPT_CONFIG = A.REPO_ROOT / "configs" / "experiment_b_config_003_export.json"  # the sentences the v3 checkpoints were trained with
T3_DEFAULTS = (("--policy-host", "--server-host", "127.0.0.1"), ("--policy-port", "--server-port", "8000"), ("--joint-execution-mode", None, "coordinated"))
ASTRA_ENDS = ("done", "decision_limit")  # the VLA starts only from a pose Astra's decisions ended at
NO_TURN = "nothing: frontier_then_vla asks no turn after the trial (the library is fixed; the arm has gone on with the VLA)"
LABEL_NOTE = "frontier_then_vla: no label is asked for the VLA part; the verdict is in the Astra trial's folder (system-generated note)"
# How long a reply of Astra is waited for under this entry. frontier_approach waits 300 s, enough for one of three decisions (the fast
# tier: at most 123 s). The one reply of a one-decision trial measures the goal from the start pictures and takes minutes
# (offline, the standard tier: median 552 s); after 300 s the trial would end as a model fault with no motion and no VLA part.
# 900 s is the limit of the offline one-decision replays.
REPLY_TIMEOUT_S = 900.0
A_SESSION = FA.FrontierSession.__mro__[1]  # experiment A's own session class: while frontier_approach.main runs, the module attribute A.ExperimentASession is this entry's session


class AboveFloor:
    """The robot client handed to the donor adapter during a frame-wise VLA part. The adapter sends its (step-limited) joint target
    through ``command_joint_state``: a target whose TCP would lie below the trial floor is not sent, and the session's stop latch is set
    as by ``s`` (unless a key is latched already), so A's dispatch guard suppresses every later row and the runner ends the rollout at
    its next stop read. Everything else is the robot's own."""

    def __init__(self, robot: Any, session: Any):
        self._robot, self._session = robot, session

    def command_joint_state(self, target: Any) -> Any:
        s = self._session
        ref = s.near["floor"]
        z = float(pose_after_joint_change(ref["tcp_pose"], ref["joints"], np.asarray(target, dtype=float).reshape(-1)[:6])[2])
        if z >= ref["floor_z"]:
            return self._robot.command_joint_state(target)
        if "floor_stop" not in s.near:
            s.near["floor_stop"] = {"target_z": z, "floor_z": ref["floor_z"], "below_mm": (ref["floor_z"] - z) * 1000.0, "set_the_latch": s.latch.poll() is None}
            if s.near["floor_stop"]["set_the_latch"]:  # else the operator's own key stands
                s.latch.value = "manual_stop"
            s.term.show(f"[VLA] the next target is {s.near['floor_stop']['below_mm']:.1f} mm below the floor (G - {FA.LIMITS['floor_below_G_m'] * 1000:g} mm): "
                        "not sent; the VLA part ends here.")
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._robot, name)


class ThenVLASession(FA.FrontierSession):
    vla_mode: str = "frames"  # per launch, set by main(): --vla
    components: dict[str, dict[str, Any]] = {}  # per launch, set by main(): Experiment B's components with the approach prompts sent
    prompt_config: str | None = None  # per launch, set by main(): --prompt-config

    # experiment_a_near's request, gripper rule, one-step move and T3 check, as they are (none of them calls super())
    _three_view_request = N.NearSession._three_view_request
    _infer_three_view = N.NearSession._infer_three_view
    _apply_gripper_at_most_taught = N.NearSession._apply_gripper_at_most_taught
    _one_step = N.NearSession._one_step
    _one_step_move = N.NearSession._one_step_move
    _refuse_unless_three_view_server = N.NearSession._refuse_unless_three_view_server

    def __init__(self, **kw: Any):
        self.near: dict[str, Any] = {}  # the current VLA part's request record (experiment_a_near's name for it)
        self._vla_runner: Any = None  # the donor rollout runner, built at the first VLA part (after the robot guard is in place)
        self._vla_adapter: Any = None  # the policy client of the running VLA part (the donor opens one per rollout and leaves it open)
        super().__init__(**kw)

    def establish_identity(self) -> None:
        """frontier_approach's (the knowledge directory, the Astra transport), then, still before any motion, T3 as experiment_a_near
        establishes it: A's probe (port rule, TCP pre-check, published metadata), the T3 check and one warm-up query."""
        super().establish_identity()
        A_SESSION.establish_identity(self)
        c = self.config
        try:
            obs = self.donor.run_inference.get_obs(self.obs_client, self.cameras, obs_mode=c.inference_obs_mode, max_wait_s=c.inference_obs_max_wait_ms / 1000.0)
        except Exception as exc:  # noqa: BLE001 - nothing has moved: refuse instead of starting
            raise A.Refused(f"no observation for the T3 check and warm-up: {exc!r}") from exc
        self._refuse_unless_three_view_server(obs)
        adapter = self.adapter_factory(self._adapter_args(probe=True))  # a new client (the check's connection was closed by the server)
        self.term.show("[WARM-UP] one three-view query with the current observation (a freshly started T3 compiles for about 10 s); "
                       "the result is discarded, nothing is executed ...")
        try:
            t0 = time.monotonic()
            shape = np.asarray(adapter.policy.infer(self._three_view_request(obs)[0])["actions"]).shape
            seconds = time.monotonic() - t0
        except Exception as exc:  # noqa: BLE001 - nothing has moved: refuse instead of starting
            raise A.Refused(f"warm-up query failed (is T3 serving a three-view checkpoint and the wrist camera streaming 1280x720?): {exc!r}") from exc
        finally:
            A._close_policy(adapter)  # noqa: SLF001
        self.journal.write("then_vla_session", mode=self.vla_mode, runner_profile=c.to_dict(), gripper_rule=N.GRIPPER_RULE, prompt_config=self.prompt_config,
                           prompts_sent={k: v["approach_prompt"] for k, v in self.components.items()}, policy={"host": self.spec.server_host, "port": self.spec.server_port},
                           identity_basis=self.identity_basis, warmup_s=seconds, actions_shape=list(shape), one_step_limits=N.ONE_STEP_LIMITS)
        self.term.show(f"[WARM-UP] done in {seconds:.1f} s (actions {list(shape)}). After Astra's decisions the VLA on T3 is run as: {self._how()}.")

    def _how(self) -> str:
        return ("ONE STEP: one policy call, then one straight move to its goal and stop" if self.vla_mode == "one-step"
                else f"{self.config.fps} Hz, {self.config.open_loop_horizon}-action chunks, until the model's STOP")

    def _guarded(self, adapter: Any) -> Any:
        """experiment_a_near's: A's dispatch guard, the three-view request (or the one-step call and move) and the gripper rule."""
        self._vla_adapter = adapter  # before A's guard, which may refuse: the part's finally closes it either way
        g = super()._guarded(adapter)
        dispatch = g.apply_action
        g.infer = lambda obs, prompt: (self._one_step_then_keys if self.vla_mode == "one-step" else self._infer_three_view)(adapter, obs)  # the donor's prompt is not sent
        g.apply_action = lambda action, obs, robot, safety: self._apply_above_floor(dispatch, action, obs, robot, safety)
        return g

    def _one_step_then_keys(self, adapter: Any, obs: dict[str, Any]) -> list[Any]:
        """experiment_a_near's one-step call, then one read of the stop keys: that code reads them only on the path that is about to move,
        so a key typed while the model was asked would be lost when nothing moves (a refused goal, the model's STOP)."""
        chunk = self._one_step(adapter, obs)
        self.latch.poll()
        return chunk

    def _apply_above_floor(self, dispatch: Any, action: Any, obs: Any, robot: Any, safety: Any) -> Any:
        """experiment_a_near's dispatch with the robot client wrapped by the trial floor. A row whose target the floor did not send is
        reported to the donor's trace as suppressed, as A's guard reports a row after a stop key."""
        had, clamped = "floor_stop" in self.near, self.near.get("gripper_rows_clamped", 0)
        out = self._apply_gripper_at_most_taught(dispatch, action, obs, AboveFloor(robot, self), safety)
        if "floor_stop" in self.near and not had:
            self.near["gripper_rows_clamped"] = clamped  # not sent, so not counted
            return {"post_safety_clamp_action": None, "extra": {"dispatch_suppressed": "below_the_trial_floor"}}
        return out

    def _ended_by(self, stop_source: str, key: str | None) -> str:
        """What ended the VLA part, in words. In one-step the donor runner reports a model stop whatever happened (it is handed a
        synthetic STOP chunk): the truth is experiment_a_near's ``one_step`` record and the stop latch."""
        one = self.near.get("one_step") or {}
        if "floor_stop" in self.near:
            return "the floor"
        if key:
            return "s" if key == "manual_stop" else "q"
        if self.vla_mode == "one-step" and one:
            return "nothing moved: refused" if one.get("refused") else "nothing moved: the model's STOP" if one.get("model_stop") else f"its one move ({one.get('ended')})"
        return {"model_stop_token": "the model's STOP", "timeout": "the step limit"}.get(stop_source, stop_source)

    def _vla_label(self, *, stop_source: str, operator: str, **_: Any) -> Any:
        """The donor saves a rollout with a label. None is asked here (the verdict prompt follows): the donor record gets the excluded label."""
        fb = self.donor.feedback
        if stop_source == "unsafe_abort":
            return fb.EvalFeedback(label=fb.UNSAFE_ABORT_AUTO_LABEL, note=LABEL_NOTE, operator=operator, auto_assigned=True)
        return fb.EvalFeedback(label=fb.UNCERTAIN_LABEL, note=LABEL_NOTE, operator=operator)

    def _post_trial(self, post: dict[str, Any], rec: dict[str, Any], ctx: dict[str, Any], tdir: Path) -> None:
        post["stored"] = NO_TURN

    def _operator_verdict(self, rec: dict[str, Any], tdir: Path) -> str | None:
        """frontier_approach asks for the verdict right after Astra's result line, with the trial record on disk. Here the VLA runs first,
        from where Astra's decisions left the arm, so the verdict is about the pose after the VLA."""
        vla = self._vla_part(rec, tdir)
        return super()._operator_verdict(rec if vla is None else {**rec, "auto_success": vla["auto_success"]}, tdir)

    def _vla_part(self, rec: dict[str, Any], tdir: Path) -> dict[str, Any] | None:
        """The VLA from where the arm stands, measured against G; None when it is not run (the trial did not end at a pose of Astra's)."""
        if rec["outcome"] not in ASTRA_ENDS or "final_vs_G" not in rec or not rec["final_settle"]["ok"]:
            self.term.show(f"[VLA] not run: the trial ended as {rec['outcome']}, not at a settled pose Astra's decisions ended at.")
            return None
        comp, G, astra_state = self.component, rec["G_evaluator_only"], self.state
        trial = dataclasses.replace(astra_state.trial, model_id=MODES[self.vla_mode])
        model = dataclasses.replace(self.spec, model_id=trial.model_id, notes=f"frontier_then_vla --vla {self.vla_mode}: whatever T3 serves, from where Astra stopped")
        if self._vla_runner is None:
            self._vla_runner = A_SESSION._build_runner(self)  # A's donor wiring with this session's handles
            self._vla_runner.move_home = lambda: None  # the arm stays where the VLA stopped: frontier_approach's own return follows the verdict
            self._vla_runner.prompt_binary_label = self._vla_label
        start = self._measure()
        self.near = {"floor": {"tcp_pose": start["tcp_pose"], "joints": list(start["joints"][:6]), "floor_z": G["tcp_pose"][2] - FA.LIMITS["floor_below_G_m"]}}
        out = {"schema": SCHEMA, "eval_trial_id": rec["eval_trial_id"], "vla_trial_id": trial.eval_trial_id, "vla_trial_dir": str(self.writer.trial_dir(trial)),
               "component": comp, "mode": self.vla_mode, "how": self._how(), "prompt_config": self.prompt_config, "prompt_sent": self.components[comp]["approach_prompt"],
               "policy": {"host": self.spec.server_host, "port": self.spec.server_port, "identity_basis": self.identity_basis, "metadata": self.policy_meta},
               "runner_profile": self.config.to_dict(), "gripper_rule": N.GRIPPER_RULE, "G_id": G["id"],
               "astra_stop": {"outcome": rec["outcome"], "decisions": rec["totals"]["decisions"], "tcp_pose": rec["final_measured"]["tcp_pose"], "vs_G": rec["final_vs_G"],
                              "in_region": rec["final_in_region"], "rotation_ok": rec["final_rotation_ok"]},
               "start_measured": start, "verdict_judges": "the pose after this VLA part (operator_verdict.json beside this file; its auto_success is this record's)"}
        self.trial_header = (f"\n=== VLA after Astra, {trial.eval_trial_id}\n    component={comp}  {self._how()}\n    prompt SENT: {out['prompt_sent']}\n"
                             "    s = stop (no Enter)   q / Ctrl+C = emergency abort")
        self.journal.write("then_vla_begin", trial=rec["eval_trial_id"], vla_trial=trial.eval_trial_id, component=comp, mode=self.vla_mode, start_tcp=start["tcp_pose"])
        st = self.state = A.TrialState(trial=trial, component=comp, start=self.start, start_class=astra_state.start_class)
        self.phase, t0 = "trial", self.clock()
        try:
            try:
                out["stop_source"] = self._vla_runner._run_one_trial(trial, model, move_home_before=False)  # noqa: SLF001 - the donor's own trial body, as A
            except KeyboardInterrupt:
                delivered = self._hard_stop("Ctrl+C") if self.phase in A.HARD_STOP_PHASES else None
                out["error"] = "Ctrl+C"
                raise A.HardAbort(f"Ctrl+C during the VLA after Astra: {A._stop_words(delivered)}, no reset") from None  # noqa: SLF001
            except A.Halt as exc:
                out["error"] = str(exc)
                raise
            except Exception as exc:  # noqa: BLE001
                with contextlib.suppress(Exception):
                    self._shim()._stop_after_model_rollout("manual_stop")  # noqa: SLF001 gentle donor stop; the cause may be a dead link
                out["error"] = repr(exc)
                raise A.Halt(f"fault during the VLA after Astra: {exc!r}; stopped, no reset") from exc
            key = None if (self.near.get("floor_stop") or {}).get("set_the_latch") else self.latch.value  # the operator's first stop key of this part, whoever acted on it
            out.update(settle=st.settle, native_stop_params=st.native_stop_params, stop_key=key, ended_by=self._ended_by(out["stop_source"], key))
            if out["stop_source"] == "unsafe_abort":
                raise A.HardAbort("operator q during the VLA after Astra: donor full stop stack called on the existing client (delivery not confirmed; verify the arm), no reset")
            if key == "unsafe_abort":  # one-step: q typed while the model was asked; nothing was sent (frontier_approach's q with the arm at rest)
                raise A.Halt("operator q during the VLA after Astra: the arm is stationary (no stop stack needed); no reset")
            if not (st.settle and st.settle["ok"]):
                raise A.Halt("the arm did not settle after the VLA stopped; no further motion, no reset")
            self._settled_at = self.clock()
            m = out["final_measured"] = self._measure()
            e = out["final_vs_G"] = FA.vs_golden(G["tcp_pose"], m["tcp_pose"])
            v = GP.verdict(comp, e)
            moved = FA.pose_error(start["tcp_pose"], m["tcp_pose"])
            out.update(final_in_region=v["in_region"], final_rotation_ok=v["rotation_ok"], auto_success=bool(v["in_region"] and v["rotation_ok"]),
                       moved_mm=moved[0] * 1000.0, moved_deg=math.degrees(moved[1]))
            out["final_images"] = self._capture(tdir, "vla_final_", self._settled_at)
            self.term.show(f"[VLA RESULT] {comp} after the VLA (ended by {out['ended_by']}; {self.near.get('queries', 0)} policy call(s), moved {out['moved_mm']:.1f} mm): "
                           f"{FA.error_words(e)}\n    {v['words']} -> {'SUCCESS' if out['auto_success'] else 'FAIL'}"
                           f"\n    where Astra had stopped: {FA.error_words(rec['final_vs_G'])} -> {'SUCCESS' if rec['auto_success'] else 'FAIL'}")
            if self.auto and key == "manual_stop":  # also in one-step, where the runner's stop source is a model stop whatever happened
                self.auto["end"] = "s during the VLA"
            return out
        finally:
            self.phase, self.state = "idle", astra_state  # as A after a trial; frontier_approach's return reads the Astra trial's state
            A._close_policy(self._vla_adapter)  # noqa: SLF001
            self._vla_adapter = None
            out.update(wall_time_s=self.clock() - t0, policy_queries=self.near.get("queries", 0), request=self.near.get("request"),
                       rows_clamped=self.near.get("gripper_rows_clamped", 0), floor_z=self.near["floor"]["floor_z"], floor_stop=self.near.get("floor_stop"),
                       **({"one_step": self.near.get("one_step")} if self.vla_mode == "one-step" else {}))
            A.write_json(tdir / RECORD_NAME, out, exclusive=True)
            if "stop_source" in out:  # the donor saved the VLA part's own record
                self.saved_trials.append(trial.eval_trial_id)
            self.journal.write("then_vla_end", trial=rec["eval_trial_id"], vla_trial=trial.eval_trial_id, stop_source=out.get("stop_source"), error=out.get("error"),
                               final_vs_G=out.get("final_vs_G"), final_in_region=out.get("final_in_region"), final_rotation_ok=out.get("final_rotation_ok"),
                               auto_success=out.get("auto_success"), astra_vs_G=rec["final_vs_G"], policy_queries=out["policy_queries"],
                               ended_by=out.get("ended_by"), stop_key=out.get("stop_key"), floor_stop=out["floor_stop"])


@contextlib.contextmanager
def _seam(session_cls: type):
    """frontier_approach's session class, its policy arguments and its reply limit, and experiment_a_near's runner profile, (absent)
    profile receipt and three-view-server sim policy, for one ``frontier_approach.main`` call; all restored on exit."""
    saved_fa = {n: getattr(FA, n) for n in ("FrontierSession", "NO_POLICY", "TURN_TIMEOUT_S")}
    saved_a = {n: getattr(A, n) for n in ("PINNED_PROFILE", "DEFAULT_PROFILE_RECEIPT", "SimPolicy")}
    FA.FrontierSession, FA.NO_POLICY, FA.TURN_TIMEOUT_S = session_cls, ["--use-current-t3"], REPLY_TIMEOUT_S
    A.PINNED_PROFILE, A.DEFAULT_PROFILE_RECEIPT, A.SimPolicy = N.NEAR_PROFILE, N.NEAR_PROFILE_RECEIPT, N.SimThreeViewPolicy
    try:
        yield
    finally:
        for n, v in saved_fa.items():
            setattr(FA, n, v)
        for n, v in saved_a.items():
            setattr(A, n, v)


def main(argv: Sequence[str] | None = None, **injected: Any) -> int:
    """frontier_approach's main with the VLA after every trial. ``injected`` = frontier_approach's and experiment A's test seams."""
    own = argparse.ArgumentParser(add_help=False)  # this entry's options; everything else goes to frontier_approach's parser
    own.add_argument("--vla", choices=tuple(MODES), default=None, help="what T3 serves: frames = the 30 Hz frame-wise model, one-step = the one-step model")
    own.add_argument("--prompt-config", default=str(DEFAULT_PROMPT_CONFIG), help="Experiment B config whose approach_prompt per component is sent to the VLA")
    mine, rest = own.parse_known_args(list(sys.argv[1:] if argv is None else argv))
    if mine.vla is None:
        print("REFUSED: say what T3 serves: --vla frames (the 30 Hz frame-wise model) or --vla one-step (the one-step model)", file=sys.stderr)
        return A.EXIT_REFUSED
    if "--no-g" in rest:
        print("REFUSED: --no-g: the VLA part needs G (the floor of the one-step move, and the result)", file=sys.stderr)
        return A.EXIT_REFUSED
    try:
        comps, prompts = B.load_config(GP.B_CONFIG)["components"], B.load_config(mine.prompt_config)["components"]
        comps = {c: {**v, "approach_prompt": prompts[c]["approach_prompt"]} for c, v in comps.items()}
        bad = [c for c, v in comps.items() if not (isinstance(v["approach_prompt"], str) and v["approach_prompt"].strip())]
        if bad:
            raise KeyError(f"approach_prompt of {bad} is not a sentence")
    except (OSError, ValueError, B.UnboundConfigError, KeyError, TypeError) as exc:
        print(f"REFUSED: --prompt-config {mine.prompt_config}: {exc}", file=sys.stderr)
        return A.EXIT_REFUSED
    def given(flag: str | None) -> bool:
        return flag is not None and any(a == flag or a.startswith(flag + "=") for a in rest)

    for flag, alias, value in T3_DEFAULTS:  # T3 where it always is, and the joint execution experiment_a_near's command names
        if not given(flag) and not given(alias):
            rest += [flag, value]
    cls = type("FrontierThenVLASession", (ThenVLASession,), {"vla_mode": mine.vla, "components": comps, "prompt_config": mine.prompt_config})
    with _seam(cls):
        return FA.main(rest, **injected)


if __name__ == "__main__":
    sys.exit(main())
