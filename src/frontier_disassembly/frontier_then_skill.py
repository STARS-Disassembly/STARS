"""Astra, then the component's native skill, in ONE program (new entry; frontier_approach and experiment_a_skill are unchanged).

A trial of the approach is followed by the component's own skill once the trial's verdict is SUCCESS, and ``--end-to-end`` goes through a
whole board, from its first reading to its last part.

    python -m frontier_disassembly.frontier_then_skill --live --confirm-hardware \\
        --level 3 --decisions 3 --core --freeze-knowledge --knowledge-dir <the library's folder> [--no-g | --auto-verdict]

``frontier_approach.main`` runs once, with its session class rebound for that call (``FrontierSession`` -> ``ThenSkillSession``) and
``"skill"`` added to experiment A's hard-stop phases. Every option of frontier_approach works as there. A trial is frontier_approach's
trial, unchanged up to its verdict. Then:

* when the verdict is SUCCESS (yours: 1; with ``--auto-verdict`` the program's) and the trial ended at a settled pose Astra's decisions
  ended at (``DONE`` or the decision limit), the component's native SEA CSV skill runs ONCE from where the gripper stands. The executor,
  the authentication of its files and the disabled native grasp/drop verification are experiment_a_skill's own code; the trigger is the
  TCP measured right before the skill. Nothing is added: no descent before it, no offset, no gripper preset. A failure verdict runs no
  skill;
* keys during the skill: ``s`` stops it, ``q`` / Ctrl+C abort. A skill that was stopped, faulted, returned incomplete or left the arm
  unsettled halts the session where the arm stands (no return, no next trial): inspect the arm and the part;
* after a completed skill frontier_approach's own question follows (Enter = return to the trial's start). With a board's list
  (``--core``) the item is then marked as off the board and the session goes to the next item (HOME, the tool's turn for it), as menu
  ``n`` answered with Enter does. An auto loop (menu ``a``) ends after a trial whose skill ran: its part is gone;
* ``--end-to-end`` (with ``--core --no-g``: no G is taught, the taught volume's floor is the trials' floor and the verdict is yours):
  from the first reading of the board to its last part. After the board is read, the present item's trial starts by itself and runs
  without approvals, as a trial of the auto loop does; you answer the verdict (1 / 2); on success the skill runs, the arm returns
  without a question, the RESULT CHECK follows (below) and after your key 1 or 2 the pass goes on at once with the next item. After a failure you choose: again, the next item, or
  the menu. s / q at the verdict prompt end the pass after that trial, and no skill runs after them whatever the verdict. When the
  pass has ended the menu is frontier_approach's. The program does not know whether a part came out (native verification is off).
  After a completed skill and the return, the RESULT CHECK: the views are taken, the core instance is asked
  in its conversation of this board whether the part is off the board and in its place, and you answer with one key (1 =
  removed and in its place, 2 = removed but not in its place, 3 = still on the board). The core's answer is shown after yours. Both
  are stored in ``result_check.json`` beside the trial record, with the prompt you were shown; the record is also written when the
  session ends during the core's turn or at your prompt (``interrupted``). YOUR key decides what the pass does: 1 or 2 mark the item as off the board; after 3
  you choose as after a trial without a skill (again, the next item, or the menu). The two are not asked quite the same about the
  place: you know the cell's place for each kind, the core is not told it and judges whether the part lies put down beside the board;
* no turn is asked of the approach instance after the trial (no REFLECT, no RESULT): the entry runs a fixed library. The RESULT CHECK
  is the core instance's only turn after a trial;
* ``then_skill.json`` beside the trial record: the trigger, the CSV's identity and the executor's SOFTWARE outcome. Nothing in it claims
  that a part was grasped, held or placed.
"""
from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import experiment_a as A
from . import experiment_a_skill as S
from . import frontier_approach as FA

RECORD_NAME = "then_skill.json"  # beside frontier_trial.json
SCHEMA = "frontier_then_skill.v1"
RESULT_NAME, RESULT_SCHEMA = "result_check.json", "frontier_then_skill_result.v1"  # --end-to-end: beside then_skill.json
CORE_RESULT_REPLY = {"type": "object", "additionalProperties": False, "required": ["removed", "sorted", "reason"], "properties": {
    "removed": {"type": "string", "enum": ["yes", "no", "unsure"]}, "sorted": {"type": "string", "enum": ["yes", "no", "unsure"]}, "reason": {"type": "string"}}}
CORE_RESULT_TEXT = ("RESULT CHECK, item {n} of your list, the {kind}: {which} The cell has worked on this item: a fresh instance moved the gripper toward the "
                    "part, its approach ended, and the programmed skill of this kind, which lifts the part out and puts it down at the cell's place for its "
                    "kind beside the board, then ran to its end. Whether the part came out is not known to the cell. The arm is back at the start of that approach and at rest; the "
                    "views were taken now. Compare them with the earlier views of this conversation and reply: removed = whether this part is off the board "
                    "now; sorted = whether it now lies put down beside the board (you are not told the cell's places; answer no when the part is off its seat but "
                    "lies on the board or hangs in the gripper); reason = what in the views shows it, in "
                    "one or two sentences. Answer unsure where the views do not show it. Measured TCP pose {pose}; the tool's turn about the vertical is "
                    "{turn:+.1f} degrees from its turn at HOME. The images are, in this order: SIDE, WRIST, WRIST CROP.")
RESULT_PROMPT = FA.choices("[RESULT CHECK] item {n}, the {kind}: what do you see? After 1 or 2 the pass goes on at once, with no approval (the tool's turn for the next item, then its trial).",
                           [("1", "the part is off the board and in its place"), ("2", "the part is off the board but not in its place"),
                            ("3", "the part is still on the board")])
RESULT_KEYS = {"1": (True, True), "2": (True, False), "3": (False, False)}  # key -> (removed, sorted)
ASTRA_ENDS = ("done", "decision_limit")  # the skill starts only from a pose Astra's decisions ended at
COMPLETED = "executor_returned_completed"
NO_TURN = "nothing: frontier_then_skill asks no turn after the trial (the library is fixed; the arm may have gone on with the skill)"
PREPARATION = ["the trial ended at a measured, settled pose (frontier_approach); Astra's moves are moveL, so there is no servoJ session to release before the skill",
               S.PREPARATION[2], S.PREPARATION[4], S.PREPARATION[5],
               "NOT added: a descent before the skill, _snap_to_vertical, other lowering/offsets, gripper presets, experiment B's graphic-card direct-grasp override"]


class ThenSkillSession(FA.FrontierSession):
    assets: dict[str, str] = {}  # per launch, set by main(): the authenticated native skill files
    end_to_end: bool = False  # per launch, set by main(): --end-to-end, the pass through the board's list after the reading

    def __init__(self, **kw: Any):
        self.skill: dict[str, Any] | None = None  # the current trial's skill record (None: no skill was started)
        self._item_removed = False  # a skill completed on the present item of the board's list: go to the next after the return
        self._pass_started = False  # --end-to-end: the pass through the list runs once, before the first menu
        self._tdir: Path | None = None  # the present trial's folder (the result check writes beside its record)
        super().__init__(**kw)
        self.executor = S.build_native_executor(self.donor, self.robot, self.obs_client)  # through the robot guard (the cable height)
        self.mappings = S.authenticate_mappings(self.executor, self.donor)
        S.disable_native_verification(self.executor)
        for mapping in self.mappings.values():
            mapping["native_grasp_drop_verification"] = S.NATIVE_VERIFICATION
        self.journal.write("then_skill_session", builder="donor scripts/run_stage_b_pre_collection.py LiveCollector._build_skill_executor (cwd = donor root)",
                           assets_sha256=self.assets, mappings=self.mappings, native_grasp_drop_verification=S.NATIVE_VERIFICATION,
                           runs_after="a success verdict (the operator's, or the program's with --auto-verdict) on a trial that ended " + " / ".join(ASTRA_ENDS))
        whose = "the program's, --auto-verdict" if self.auto_verdict else "yours: 1 = success"
        self.term.show(f"[SKILL] this entry: after a SUCCESS verdict the component's native CSV skill runs once from where Astra stopped (the verdict is {whose}).")

    def _post_trial(self, post: dict[str, Any], rec: dict[str, Any], ctx: dict[str, Any], tdir: Path) -> None:
        post["stored"] = NO_TURN

    def _operator_verdict(self, rec: dict[str, Any], tdir: Path) -> str | None:
        """frontier_approach's verdict, unchanged; a success is followed by the skill from where the arm stands."""
        self._tdir = tdir
        verdict = super()._operator_verdict(rec, tdir)
        if verdict == "success" and self.auto and "end" in self.auto:  # s / q at the verdict prompt of a loop: "the arm stays where it is"
            self.term.show(f"[SKILL] not run: {self.auto['end']}; the arm stays where Astra stopped.")
        elif verdict == "success":
            self._skill_part(rec, tdir)
        return verdict

    def _skill_part(self, rec: dict[str, Any], tdir: Path) -> None:
        comp, tid, ex = self.component, rec["eval_trial_id"], self.executor
        if rec["outcome"] not in ASTRA_ENDS or not (rec.get("final_settle") or {}).get("ok"):
            self.term.show(f"[SKILL] not run: the trial ended as {rec['outcome']}, not at a settled pose Astra's decisions ended at.")
            return
        csv, item = self.mappings[comp], self._item_of(comp) if self.board else None
        out = self.skill = {"schema": SCHEMA, "eval_trial_id": tid, "component": comp, "verdict": "success",
                            "verdict_by": "program (--auto-verdict)" if self.auto_verdict else "operator",
                            "astra_stop": {"outcome": rec["outcome"], "decisions": rec["totals"]["decisions"], "tcp_pose": rec["final_measured"]["tcp_pose"],
                                           "vs_G": rec.get("final_vs_G")},
                            "board": {"id": self.board["id"], "item": item} if self.board else None, "skill_name": comp, "skill_mapping": csv,
                            "native_grasp_drop_verification": S.NATIVE_VERIFICATION, "preparation": PREPARATION, "evidence": S.EVIDENCE,
                            "dispatched": False, "outcome": "not_dispatched"}
        t0 = self.clock()
        try:
            m = out["trigger_state_measured"] = self._measure()
            trigger = [float(x) for x in m["tcp_pose"]]
            self.journal.write("then_skill_begin", trial=tid, component=comp, item=item, trigger_tcp=trigger, csv_sha256=csv["csv_sha256"])
            self.term.show(f"\n=== SKILL after Astra, {tid}\n    native {comp} CSV skill ONCE ({csv['waypoints']} waypoints, {csv['relative_count']} relative to the "
                           "measured TCP), from where the gripper stands.\n    s = stop the skill   q / Ctrl+C = emergency abort")
            self._enter_keys()  # A's key mode with an entry flush: only a key pressed after the header counts
            ev = self._ev
            if ev.is_set():  # the last check after the header, right before the native call (closed input reads as s)
                out["outcome"] = f"cancelled_before_dispatch_{ev.key}"
                raise A.Halt(f"{ev.key!r} before the {comp} skill was dispatched: no skill; the arm stays where Astra stopped; no reset")
            out.update(dispatched=True, trigger_tcp_measured=trigger, dispatched_at=self.clock())
            self.phase = "skill"
            try:
                with S.donor_cwd(self.donor.root):
                    completed, info = ex.execute(comp, trigger_tcp_raw=np.asarray(trigger, dtype=float), interrupt_event=ev)
            except KeyboardInterrupt:
                out["outcome"] = "operator_ctrl_c_during_skill"
                delivered = self._hard_stop("Ctrl+C")
                raise A.HardAbort(f"Ctrl+C during the skill after Astra: {A._stop_words(delivered)}, no reset") from None  # noqa: SLF001
            except A.Halt:  # the robot guard (a moveL above the cable height was not sent)
                out["outcome"] = "halt_during_skill"
                raise
            except Exception as exc:  # noqa: BLE001
                out["outcome"], out["error"] = "fault_during_skill", repr(exc)
                delivered = self._hard_stop(f"fault during the {comp} skill")
                raise A.Halt(f"fault during the {comp} skill: {exc!r}; {A._stop_words(delivered)}, no reset") from exc  # noqa: SLF001
            out["executor_return"] = {"completed": bool(completed), "grasp_info": dict(info or {}), "stop_key": ev.key}
            if ev.key == "q":
                out["outcome"] = "operator_q_during_skill"
                self._shim()._full_stop()  # noqa: SLF001 - after the executor's own stopL: the donor q stack, same client, same thread
                raise A.HardAbort("operator q during the skill: executor stop (stopL) then the donor full stop stack on the existing client "
                                  "(delivery not confirmed; verify the arm); no reset")
            out["outcome"] = (COMPLETED if completed else f"executor_stopped_by_operator_{'s' if ev.key == 's' else 'input_closed'}" if ev.key
                              else "executor_returned_incomplete")
            settle = out["post_skill_settle"] = A.wait_settled(self.obs_client, self.settle_cfg, clock=self.clock, sleep=self.sleep)
            if settle["ok"]:
                self.phase, self._settled_at = "stopped", self.clock()
            ev.latch.poll()  # keys typed after the executor's last read (the last waypoint, the settle): kept, as in experiment_a_skill
            late = ev.latch.cancel if ev.latch.cancel != ev.key else None
            if late is not None:
                out["post_skill_stop_key"] = late
                self.journal.write("then_skill_late_stop_key", trial=tid, key=late, settled=settle["ok"])
                if late == "q" and not settle["ok"]:
                    self._shim()._full_stop()  # noqa: SLF001
                    raise A.HardAbort("operator q after the skill returned with the arm not settled: donor full stop stack on the existing client "
                                      "(delivery not confirmed; verify the arm); no reset")
                raise A.Halt(f"operator {late!r} after the {comp} skill returned ({out['outcome']}): the arm stays where it stopped; no return, "
                             "no next trial, and the item is not marked as off the board")
            if not (completed and settle["ok"]):
                raise A.Halt(f"the {comp} skill ended as {out['outcome']}{'' if settle['ok'] else ' and the arm did not settle'}: the arm stays where it "
                             "stopped (inspect the arm and the part); no return, no next trial")
            out["final_measured"] = self._measure()
            self._item_removed = bool(self.auto_core and self.board and self.board_item)
            if self.auto and not self.auto.get("pass"):  # menu a: its part is gone; the pass through the list goes on by itself
                self.auto["end"] = "the skill ran (the part is off the board)"
            self.term.show(f"[SKILL] the executor returned COMPLETED (software only: native grasp/drop verification is disabled, check the part yourself); "
                           "the arm is settled.")
        except KeyboardInterrupt:  # outside the native call (the measurements, the settle): experiment A's main sends the stop by the phase
            out["ctrl_c"] = "outside the executor's call"
            raise
        finally:
            self._keys.close()
            out["wall_time_s"] = self.clock() - t0
            A.write_json(tdir / RECORD_NAME, out, exclusive=True)
            self.journal.write("then_skill_end", trial=tid, component=comp, item=item, dispatched=out["dispatched"], outcome=out["outcome"],
                               executor_return=out.get("executor_return"), post_skill_settle=out.get("post_skill_settle"), error=out.get("error"))

    # -- the board's list: a part whose skill completed is off the board ---------------------------------
    def run_trial(self, kind: str = "trial") -> dict[str, Any] | None:
        self.skill = None
        rec = super().run_trial(kind)
        if not self.auto:  # inside an auto loop: after the loop has ended (auto_loop below)
            self._next_after_removal()
        return rec

    def auto_loop(self) -> None:
        super().auto_loop()
        self._next_after_removal()

    def _next_after_removal(self, by: str = "its skill completed") -> None:
        """After the return from a trial whose skill completed, with a board's list: what menu n answered with Enter does. ``by``: what
        says that the item is off the board (in the --end-to-end pass the operator's key at the result check)."""
        if not self._item_removed:
            return
        self._item_removed = False
        n, items = self.board_item, self.board["items"]
        if n not in self.board_removed:
            self.board_removed.append(n)
        self.journal.write("then_skill_item_removed", board=self.board["id"], item=n, kind=items[n - 1]["kind"], removed=list(self.board_removed), by=by)
        if n == len(items):
            self.term.show(f"[BOARD] item {n}, the {items[n - 1]['kind']}, is off the board ({by}): it was the last item of the list of "
                           f"{self.board['id']}.")
            return
        self.term.show(f"[BOARD] item {n}, the {items[n - 1]['kind']}, is off the board ({by}): on to item {n + 1}, the {items[n]['kind']}.")
        self._to_item(n + 1)
        if items[n]["kind"] == items[n - 1]["kind"]:  # G is kept per kind: the one on record is another part's
            self.golden.pop(items[n]["kind"], None)
            self.term.show(FA.NEXT_SAME_KIND.format(kind=items[n]["kind"], n=n, next=n + 1))
        self._core_auto()

    def _result_check(self, rec: dict[str, Any]) -> None:
        """--end-to-end, after a completed skill and the return to the trial's start: the views, the core's judgment (one turn of the
        board's conversation; a bad reply is recorded and the pass goes on), then the operator's key, which decides whether the item is
        off the board. Nothing moves."""
        n, tdir = self.board_item, self._tdir
        it = self.board["items"][n - 1]
        settle = A.wait_settled(self.obs_client, self.settle_cfg, clock=self.clock, sleep=self.sleep)
        if not settle["ok"]:
            raise A.Halt(f"the arm is not settled ({settle['reason']}) for the result check of item {n}; no motion")
        self._settled_at = self.clock()
        views, pose, turns = self._capture(tdir, "result_", self._settled_at), self._measure()["tcp_pose"], []
        prompt, a, done = RESULT_PROMPT.format(n=n, kind=it["kind"]), None, False
        self.term.show(f"\n=== RESULT CHECK, item {n}, the {it['kind']}: the core is asked (model {self.model}); then your key.")
        try:
            self._core_ask(self.board["thread_id"], CORE_RESULT_TEXT.format(n=n, kind=it["kind"], which=it["which"].rstrip() + ("" if it["which"].rstrip()[-1:] in ".!?" else "."), turn=FA.yaw_turn_deg(pose, self.home_tcp),
                                                                           pose=FA.json.dumps([round(float(x), 4) for x in pose])),
                           [tdir / views[v] for v in FA.SENT_VIEWS], CORE_RESULT_REPLY, turns, "result_check")
            while True:
                a = self.term.ask(prompt)
                if a is None or a.strip() in RESULT_KEYS:
                    break
                self.term.show("an answer is needed: press 1, 2 or 3")
            done = True
        finally:  # as the board's reading: the record is written also when a Halt or Ctrl+C ends the session during the turn or at the prompt
            core = turns[0] if turns else {}  # _core_ask records the turn before it is sent
            key = a.strip() if done and a is not None else None
            removed, placed = RESULT_KEYS.get(key, (None, None))
            reply = None if "error" in core else core.get("reply")  # _core_ask keeps a reply that failed the schema beside its error
            A.write_json(tdir / RESULT_NAME, {"schema": RESULT_SCHEMA, "eval_trial_id": rec["eval_trial_id"], "board": {"id": self.board["id"], "item": n, "kind": it["kind"]},
                                              "views": views, "tcp_pose": pose, "core": {"thread_id": self.board["thread_id"], "turns": turns, "reply": reply},
                                              "operator": {"key": key, "removed": removed, "sorted": placed, "input_closed": done and a is None}, "operator_prompt": prompt,
                                              "interrupted": not done, "the_pass_follows": "the operator's key", "time": self.clock()}, exclusive=True)
            self.journal.write("then_skill_result_check", trial=rec["eval_trial_id"], board=self.board["id"], item=n, kind=it["kind"], core=reply, core_error=core.get("error"),
                               operator_key=key, operator_removed=removed, operator_sorted=placed, interrupted=not done)
        self.term.show(f"[RESULT CHECK] the core: removed {reply['removed']}, sorted {reply['sorted']} ({reply['reason']})" if reply else
                       f"[RESULT CHECK] the core's reply was not usable ({core.get('error')}); your key stands alone.")
        if a is None:
            raise A.Halt(f"input closed at the result check of item {n}: the arm stays at the start; the item is not marked as off the board")
        if not removed:
            self._item_removed = False

    # -- --end-to-end: from the reading of the board to its last part ---------------------------------------
    def menu(self) -> str:
        """--end-to-end: the pass runs once, where frontier_approach's run would show its first menu (after its own reading of the board
        and turn, which are not repeated here); with no list (the board was not read) it does not run."""
        if self.end_to_end and not self._pass_started:
            self._pass_started = True
            if self.board and self.board_item:
                self._through_the_list()
            else:
                self.term.show("[LIST] --end-to-end: there is no list to follow (the board was not read): the pass does not run. The menu follows.")
        return super().menu()

    def _through_the_list(self) -> None:
        """Per item one trial with no approvals and no question before the return (``self.auto`` set as in the auto loop, for one
        trial), the operator's verdict, on success the skill, the result check and, after the operator's key 1 or 2, the next item. Ends at the last item, at a refused trial, at s / q
        or any other end the trial names, or when the operator chooses the menu after a failure."""
        items = self.board["items"]
        self.term.show(f"\n[LIST] --end-to-end: from item {self.board_item} to item {len(items)} of {self.board['id']}. Per item: one trial without "
                       "approvals, your verdict (1 = success, 2 = failure), on success the skill, the return, the result check (the core is asked, then "
                       "your key 1 / 2 / 3), the next item.")
        while True:
            n = self.board_item
            st = self.auto = {"of": 1, "index": 1, "streak": 0, "successes": 0, "shifts": 0, "first_start": self.start.start_id, "pass": True}
            self._auto_first = self.start
            self.journal.write("then_skill_list_trial", board=self.board["id"], item=n, kind=items[n - 1]["kind"], start_id=self.start.start_id)
            self.term.show(f"\n[LIST] item {n} of {len(items)}, the {items[n - 1]['kind']}: its trial starts from {self.start.start_id}.")
            try:
                rec = self.run_trial("trial")
            finally:
                self.auto = None
            skill_ran = self._item_removed
            if skill_ran:  # the skill completed and the arm is back at the trial's start
                self._result_check(rec)
            removed, end = self._item_removed, None if rec is None else st.get("end")
            self._next_after_removal("your key at the result check")  # the item is off the board and the next one is the present item
            if rec is None:
                end = "the trial was refused before anything moved"
            elif end is None and removed and n == len(items):
                end = "every item of the list has been worked through"
            elif end is None and not removed:  # no skill ran (a failure verdict, or a trial Astra did not end), or key 3 at the result check
                a = self.term.ask(FA.choices(f"[LIST] item {n}, the {items[n - 1]['kind']}: {'the skill ran, but by your answer the part' if skill_ran else 'no skill ran; it'} is still on the board.", [
                    ("Enter", "try this item again"), ("n", "leave it on the board and go on to the next item"), ("0", "end the pass (the menu follows)")]))
                if a is None or a.strip() not in ("", "n"):
                    end = "the operator ended it after a skill that left the part on the board" if skill_ran else "the operator ended it after a trial without a skill"
                elif a.strip() == "n" and n == len(items):
                    end = f"item {n} is the last of the list and stays on the board"
                elif a.strip() == "n":
                    self._to_item(n + 1)
                    self._core_auto()
            if end:
                self.journal.write("then_skill_list_end", board=self.board["id"], item=n, end=end, removed=list(self.board_removed))
                self.term.show(f"[LIST] the pass has ended: {end}. Off the board: {', '.join(map(str, self.board_removed)) or 'nothing'}. The menu follows.")
                return


@contextlib.contextmanager
def _seam(session_cls: type):
    """frontier_approach's session class, experiment A's hard-stop phases plus "skill", and for --sim an inert robot that also answers
    the executor (whatever sim robot is current, with experiment_a_skill's additions), for one ``frontier_approach.main`` call."""
    saved_fa, saved_a = FA.FrontierSession, {n: getattr(A, n) for n in ("HARD_STOP_PHASES", "SimRobot")}
    FA.FrontierSession = session_cls
    A.HARD_STOP_PHASES = (*saved_a["HARD_STOP_PHASES"], "skill")
    sim = saved_a["SimRobot"]
    A.SimRobot = sim if issubclass(sim, S.SimSkillRobot) else type("SimThenSkillRobot", (S.SimSkillRobot, sim), {})
    try:
        yield
    finally:
        FA.FrontierSession = saved_fa
        for n, v in saved_a.items():
            setattr(A, n, v)


def main(argv: Sequence[str] | None = None, **injected: Any) -> int:
    """frontier_approach's main with the native skill after every success. ``injected`` = frontier_approach's and experiment A's test seams."""
    own = argparse.ArgumentParser(add_help=False, allow_abbrev=False)  # this entry's option; everything else goes to frontier_approach's parser
    own.add_argument("--end-to-end", action="store_true", help="with --core --no-g: after the board is read, the trials of its items follow one "
                     "another by themselves: your verdict per item, on success the skill, the return, the result check (the core, then your key) and the next item")
    mine, argv = own.parse_known_args(list(sys.argv[1:] if argv is None else argv))
    if mine.end_to_end and not ("--core" in argv and "--no-g" in argv):
        print("REFUSED: --end-to-end follows the board's list and takes your verdict as the trial's result: add --core and --no-g", file=sys.stderr)
        return A.EXIT_REFUSED
    rest = FA.build_parser().parse_known_args(argv)[1]  # experiment A's own options (the donor root among them)
    donor_root = Path(A.build_parser().parse_known_args(rest)[0].donor_root).resolve()
    try:
        assets = S.authenticate_skill_assets(donor_root)
    except A.Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return A.EXIT_REFUSED
    cls = type("FrontierThenSkillSession", (ThenSkillSession,), {"assets": assets, "end_to_end": mine.end_to_end})
    with _seam(cls):
        return FA.main(argv, **injected)


if __name__ == "__main__":
    sys.exit(main())
