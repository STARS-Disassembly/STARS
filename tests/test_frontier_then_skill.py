"""Astra, then the component's native skill, in one program: the REAL new entry over the unchanged frontier_approach and
experiment_a_skill, the real donor executor and CSV files, an inert robot and a scripted Astra. No network, GPU, socket or device."""
from __future__ import annotations

import json

import numpy as np

from frontier_disassembly import experiment_a as A
from frontier_disassembly import experiment_a_skill as S
from frontier_disassembly import frontier_approach as F
from frontier_disassembly import frontier_then_skill as K
import test_frontier_approach as T
from test_frontier_approach import donor_root_default, isolate_donor_imports, no_taught_regions, vertical_sim_home  # noqa: F401 - autouse fixtures

pytestmark = T.pytestmark
G, START = T.G, T.START
SCRIPT = ["cpu_fan", "g", "", "", "", "0"]  # component; teach G, then the start; Enter = the trial; Enter = approve the move; Enter = return; exit
SKILL_CALLS = ("move_linear", "move_linear_path", "move_joints", "set_gripper")


def to_goal(offset=(0.0, 0.0, 0.0)):
    """Astra's one decision: from START to G + offset (base frame)."""
    return T.mv(np.subtract(np.add(G[:3], offset), START[:3]).tolist())


def run(tmp_path, answers, replies, *extra, verdicts=(), on_call=None, poses=(G, START), term=None, displace=False, decisions=("--decisions", "1"), sink=None):
    sink, astra = {} if sink is None else sink, T.FakeAstra(replies)
    term = term or T.Term(answers, verdicts=verdicts)
    argv = ["--output-root", str(tmp_path / "out"), "--run-id", "r1", "--profile-receipt", str(tmp_path / "no_receipt.json"), "--settle-timeout-s", "0.4",
            "--knowledge-dir", str(tmp_path / "knowledge"), "--sim", *decisions, *extra]
    code = K.main(argv, terminal=term, sim_sink=sink, sim_overrides={"fast": True, "on_call": on_call}, sleep=lambda s: None,
                  astra_factory=lambda folder, model, effort: astra, joystick_factory=lambda: sink.setdefault("joystick", T.PlacingJoystick(sink, poses, displace)))
    return code, sink, astra, term, tmp_path / "out" / "run_r1"


def skill_record(run_dir, idx=0, comp="cpu_fan"):
    return json.loads((run_dir / "astra" / "adhoc" / comp / f"trial_{idx:03d}" / K.RECORD_NAME).read_text())


def calls_between(sink, first, last):
    """The robot calls of the skill's kinds from the journal-independent markers: after the ``first`` and before the ``last`` index."""
    return [(n, kw) for n, kw in sink["robot"].calls[first:last] if n in SKILL_CALLS]


def test_a_success_verdict_runs_the_native_skill_once_from_where_astra_stopped_and_the_return_follows(tmp_path):
    before = (F.FrontierSession, A.HARD_STOP_PHASES, A.SimRobot)
    code, sink, astra, term, run_dir = run(tmp_path, SCRIPT, [to_goal()], verdicts=["1"])
    assert code == 0, term.shown[-6:]
    assert (F.FrontierSession, A.HARD_STOP_PHASES, A.SimRobot) == before  # what the entry rebinds for the call is restored
    rec, tdir = T.record(run_dir)
    assert rec["outcome"] == "decision_limit" and len(astra.turns) == 1  # Astra's part is frontier_approach's; no turn after the trial
    assert json.loads((tdir / F.VERDICT_NAME).read_text())["verdict"] == "success"
    out = skill_record(run_dir)
    assert out["schema"] == K.SCHEMA and out["outcome"] == K.COMPLETED and out["dispatched"] is True and out["verdict_by"] == "operator"
    assert out["executor_return"]["completed"] is True and out["executor_return"]["stop_key"] is None and out["post_skill_settle"]["ok"]
    assert out["native_grasp_drop_verification"] == S.NATIVE_VERIFICATION and out["skill_mapping"]["skill_name"] == "cpu_fan" and out["board"] is None
    # the trigger is the pose Astra's decision ended at (G here), measured again right before the skill
    assert np.allclose(out["trigger_tcp_measured"], rec["final_measured"]["tcp_pose"], atol=1e-9) and np.allclose(out["trigger_tcp_measured"][:3], G[:3], atol=1e-6)
    j = T.journal(run_dir)
    names = [e["event"] for e in j]
    assert names.index("frontier_operator_verdict") < names.index("then_skill_begin") < names.index("then_skill_end") < names.index("reset_begin")
    end = next(e for e in j if e["event"] == "then_skill_end")
    assert end["outcome"] == K.COMPLETED and end["dispatched"] is True and next(e for e in j if e["event"] == "then_skill_session")["assets_sha256"] == dict(S.SKILL_ASSET_SHA256)
    # the executor's own motion: the CSV's gripper commands and its moves, all after Astra's one move and before the return's joint move
    calls = sink["robot"].calls
    astra_move = max(i for i, (n, kw) in enumerate(calls) if n == "move_linear" and np.allclose(np.asarray(kw.get("pose", kw.get("target", [0] * 6)))[:3], G[:3], atol=1e-6))
    back = max(i for i, (n, _) in enumerate(calls) if n == "move_joints")
    during = calls_between(sink, astra_move + 1, back)
    grips = [kw.get("pos", kw.get("position")) for n, kw in during if n == "set_gripper"]
    assert 230 in grips and 3 in grips and sum(n in ("move_linear", "move_linear_path") for n, _ in during) >= 3  # closes on the screw, carries, opens
    post = json.loads((tdir / F.POST_RECORD_NAME).read_text()) if (tdir / F.POST_RECORD_NAME).exists() else None
    assert post is None or post["turns"] == []
    assert any(x.startswith("\n=== SKILL after Astra, ") and "native cpu_fan CSV skill ONCE (8 waypoints, 4 relative" in x for x in term.shown)
    assert any(x.startswith("[SKILL] this entry: after a SUCCESS verdict") and "yours: 1 = success" in x for x in term.shown)


def test_a_failure_verdict_or_no_verdict_runs_no_skill(tmp_path):
    for name, verdict in (("failure", "2"), ("none", "")):
        code, sink, astra, term, run_dir = run(tmp_path / name, SCRIPT, [to_goal()], verdicts=[verdict])
        assert code == 0 and not (T.record(run_dir)[1] / K.RECORD_NAME).exists()
        assert not any(e["event"].startswith("then_skill_begin") for e in T.journal(run_dir)) and not any("=== SKILL after Astra" in x for x in term.shown)
        assert 230 not in [kw.get("pos", kw.get("position")) for n, kw in sink["robot"].calls if n == "set_gripper"]


def test_with_auto_verdict_the_programs_success_runs_the_skill_and_its_failure_does_not(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path / "inside", ["cpu_fan", "g", "", "", "", "0"], [to_goal()], "--auto-verdict", verdicts=["2"])
    assert code == 0 and skill_record(run_dir)["outcome"] == K.COMPLETED and skill_record(run_dir)["verdict_by"] == "program (--auto-verdict)"
    assert term.verdicts == ["2"]  # nobody was asked
    code, sink, astra, term, run_dir = run(tmp_path / "outside", SCRIPT, [to_goal((0.0, 0.0, 0.010))], "--auto-verdict")  # 10 mm above G: outside the region
    assert code == 0 and not (T.record(run_dir)[1] / K.RECORD_NAME).exists()


class KeysDuringTheSkill(T.Term):
    """T.Term that answers ``key`` at the ``at``-th read of the keys after the skill's header was shown (read 1 = the entry's own check
    right before the native call; the later reads are the executor's polling of its interrupt event)."""

    def __init__(self, answers, key, at, **kw):
        super().__init__(answers, **kw)
        self.key, self.at, self.reads = key, at, None

    def show(self, text):
        if "=== SKILL after Astra" in text:
            self.reads = 0
        return super().show(text)

    def drain_keys(self):
        out = super().drain_keys()
        if self.reads is not None and self._phase is not None:
            self.reads += 1
            if self.reads == self.at:
                return [*out, self.key]
        return out


def test_s_during_the_skill_stops_it_and_the_session_halts_where_the_arm_stands(tmp_path):
    term = KeysDuringTheSkill(SCRIPT, "s", 3, verdicts=["1"])  # the third read of the keys: the executor's own polling, after the dispatch
    code, sink, astra, term, run_dir = run(tmp_path, None, [to_goal()], term=term)
    out = skill_record(run_dir)
    assert code != 0 and out["dispatched"] is True and out["outcome"] == "executor_stopped_by_operator_s" and out["executor_return"]["completed"] is False
    j = T.journal(run_dir)
    assert not any(e["event"] == "reset_begin" for e in j)  # no return
    assert next(e for e in j if e["event"] == "then_skill_end")["outcome"] == "executor_stopped_by_operator_s"


def test_s_before_the_dispatch_runs_no_skill_and_halts(tmp_path):
    term = KeysDuringTheSkill(SCRIPT, "s", 1, verdicts=["1"])  # the check after the header, right before the native call
    code, sink, astra, term, run_dir = run(tmp_path, None, [to_goal()], term=term)
    out = skill_record(run_dir)
    assert code != 0 and out["dispatched"] is False and out["outcome"] == "cancelled_before_dispatch_s" and "executor_return" not in out
    assert 230 not in [kw.get("pos", kw.get("position")) for n, kw in sink["robot"].calls if n == "set_gripper"]


def test_a_trial_that_astra_did_not_end_gets_no_skill_even_after_a_success_verdict(tmp_path):
    code, sink, astra, term, run_dir = run(tmp_path, ["cpu_fan", "g", "", "", "0"], [T.end("DEFER")], verdicts=["1"], decisions=())
    assert code == 0 and not (T.record(run_dir)[1] / K.RECORD_NAME).exists()
    assert T.record(run_dir)[0]["outcome"] == "defer" and not any("=== SKILL after Astra" in x for x in term.shown)


def test_with_a_boards_list_a_completed_skill_takes_the_item_off_the_board_and_the_next_item_follows(tmp_path, monkeypatch):
    # --core: two RAM sticks and the CPU. The skill of item 1 completes: after the return the list goes to item 2 by itself (no question),
    # item 2's G has to be taught (the same kind), and its trial is told that item 1 has been removed.
    monkeypatch.setattr(A, "SimRobot", T.HomingSimRobot)
    reply = T.board_reply(turn=30.0, kinds=("ram", "ram", "cpu"))
    reply["items"][0]["which"], reply["items"][1]["which"] = "the stick nearer the socket", "the stick nearer the edge"
    # item 1: g with L34, the trial (one approved move down to the part, then DONE), its return; item 2: g with L34, a trial, its return
    answers = ["cpu_fan", "g", "", "", "", "g", "", "", "0"]
    down = T.mv(np.subtract(G[:3], T.HOME_POSE[:3]).tolist())  # from the turned start at HOME to the taught pose
    code, sink, astra, term, run_dir = run(tmp_path, answers, [reply, T.align(True), down, T.end(), T.end()], "--core", verdicts=["1", "2"],
                                           poses=(G, "home_and_save", G, "home_and_save"), displace=True, decisions=())
    assert code == 0 and not astra.replies, term.shown[-8:]
    first, second = T.record(run_dir, 0, "ram")[0], T.record(run_dir, 1, "ram")[0]
    assert skill_record(run_dir, 0, "ram")["outcome"] == K.COMPLETED and skill_record(run_dir, 0, "ram")["board"] == {"id": "b001", "item": 1}
    assert not (T.record(run_dir, 1, "ram")[1] / K.RECORD_NAME).exists()  # item 2's verdict was failure: no skill, and the list stays at item 2
    assert first["information"]["board"]["item"] == 1 and second["information"]["board"]["item"] == 2 and second["information"]["board"]["removed"] == [1]
    assert "BOARD MEMORY 2, what has been done so far: these items of the list have been removed from the board: 1 (ram)." in second["preamble"]
    assert "YOUR ITEM is number 2 of the list, the ram: the stick nearer the edge" in second["preamble"] and second["G_evaluator_only"]["id"] == "g002_ram"
    said = [x for x in term.shown if x.startswith("[BOARD] item ")]
    assert said == ["[BOARD] item 1, the ram, is off the board (its skill completed): on to item 2, the ram.",
                    "[BOARD] item 2 is another ram: the G taught on item 1 is dropped. Teach G on item 2 (g) before its trials."]
    j = T.journal(run_dir)
    assert [(e["item"], e["kind"], e["removed"]) for e in j if e["event"] == "frontier_board_item"] == [(1, "ram", []), (2, "ram", [1])]
    assert [(e["item"], e["removed"]) for e in j if e["event"] == "then_skill_item_removed"] == [(1, [1])]
    assert not any(a.startswith("[BOARD] n:") for a in term.asked)  # nobody was asked whether the part is off the board


def test_the_robot_guard_holds_for_the_skill_a_lift_above_the_cable_height_is_not_sent_and_the_session_halts(tmp_path, monkeypatch):
    # Astra says DONE at the start, at HOME's height (0.30 m), and the verdict is success: the RAM skill's lift from there would pass the
    # cable height (0.404 m). The executor moves through the session's guarded robot, so that moveL is not sent.
    monkeypatch.setattr(A, "SimRobot", T.HomingSimRobot)
    answers = ["cpu_fan", "g", "", "", "0"]
    code, sink, astra, term, run_dir = run(tmp_path, answers, [T.board_reply(turn=30.0, kinds=("ram", "cpu")), T.align(True), T.end()], "--core", verdicts=["1"],
                                           poses=(G, "home_and_save"), displace=True, decisions=())
    out = skill_record(run_dir, 0, "ram")
    assert code != 0 and out["dispatched"] is True and out["outcome"] == "halt_during_skill"
    j = T.journal(run_dir)
    assert any(e["event"] == "frontier_robot_guard" for e in j) and not any(e["event"] in ("reset_begin", "then_skill_item_removed") for e in j)


def test_the_entry_refuses_when_a_native_skill_file_is_not_the_authenticated_one(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(S.SKILL_ASSET_SHA256, "configs/skills/ram.csv", "0" * 64)
    code = run(tmp_path, SCRIPT, [])[0]
    assert code == A.EXIT_REFUSED and "native skill assets not authenticated" in capsys.readouterr().err and not (tmp_path / "out").exists()


# --end-to-end: from the first reading of the board to its last part


def returns_to_the_start(sink, run_dir):
    """Robot hook that gives the inert arm the two things of a real arm that the pass through a list needs (it has no kinematics): a
    linear move changes the joints, so a later return is a real joint move; and a joint move brings the TCP to the newest core start's
    pose, as the return to a trial's start does. Without it the TCP would stay where the skill ended and no second item could start.
    (A joint move to HOME's own joints is then set to HOME's pose by HomingSimRobot.)"""
    def hook(name, kw):
        if "robot" not in sink:
            return
        if name in ("move_linear", "move_linear_path"):
            sink["robot"].q[0] += 0.05
        elif name == "move_joints" and (run_dir / "experiment_a" / "starts").exists() and T.core_starts(run_dir):
            sink["robot"].tcp = np.asarray(T.core_starts(run_dir)[-1]["measured"]["tcp_pose"], dtype=float)
    return hook


def core_result(removed="yes", placed="yes"):
    return {"removed": removed, "sorted": placed, "reason": "the slot is empty and the part lies beside the board"}


def end_to_end(tmp_path, monkeypatch, verdicts, answers, kinds=("ram", "cpu"), trials=2, replies=None, core=None):
    """``answers`` carry the operator's key of every result check (1 / 2 / 3) where it is asked: after each trial whose skill completed.
    ``core``: the core's replies to those checks, in order (default: yes, yes)."""
    monkeypatch.setattr(A, "SimRobot", T.HomingSimRobot)
    sink = {}
    T.store(tmp_path, kind="explore")
    T.write_volume(keep_out=None)  # floor 0.12, ceiling 0.40; HOME (z 0.30), where every trial starts, lies inside
    down = T.smv([0.0, 0.0, -0.15]) | {"then_done": True}  # 0.30 -> 0.15, DONE with the move
    rated, core = [v for v in verdicts if v in ("1", "2")], list(core or [])
    skill = [v == "1" and not any(k in ("s", "q") for k in verdicts) for v in rated] + [False] * trials  # per trial: does its skill run (and a result check follow)?
    replies = replies or [T.board_reply(turn=30.0, kinds=kinds), T.align(True),
                          *[r for i in range(trials) for r in ([down, core.pop(0) if core else core_result()] if skill[i] else [down])]]
    return run(tmp_path, answers, replies, "--core", "--no-g", "--end-to-end", "--level", "3", verdicts=verdicts, decisions=("--decisions", "3"), sink=sink,
               on_call=returns_to_the_start(sink, tmp_path / "out" / "run_r1"))


def test_end_to_end_goes_from_the_reading_to_the_last_part_with_the_verdict_and_the_result_key_per_item(tmp_path, monkeypatch):
    code, sink, astra, term, run_dir = end_to_end(tmp_path, monkeypatch, ["1", "1"], ["cpu_fan", "1", "1", "0"])  # 1, 1 = the result checks: off the board and in its place
    assert code == 0 and not astra.replies and term.verdicts == [], term.shown[-8:]
    assert skill_record(run_dir, 0, "ram")["outcome"] == K.COMPLETED and skill_record(run_dir, 0, "cpu")["outcome"] == K.COMPLETED
    assert skill_record(run_dir, 0, "ram")["astra_stop"]["vs_G"] is None and skill_record(run_dir, 0, "cpu")["board"] == {"id": "b001", "item": 2}
    j = T.journal(run_dir)
    assert [(e["item"], e["kind"]) for e in j if e["event"] == "then_skill_list_trial"] == [(1, "ram"), (2, "cpu")]
    assert [(e["item"], e["removed"]) for e in j if e["event"] == "then_skill_item_removed"] == [(1, [1]), (2, [1, 2])]
    assert next(e for e in j if e["event"] == "then_skill_list_end")["end"] == "every item of the list has been worked through"
    assert [e["choice"] for e in j if e["event"] == "menu_choice"] == ["0"]  # the menu came only after the pass
    assert any(x == "[LIST] the pass has ended: every item of the list has been worked through. Off the board: 1, 2. The menu follows." for x in term.shown)
    # the only questions between the launch and the menu were the verdict and, after the skill and the return, the result check, once per item:
    # no approval, no return prompt
    asked = [a for a in term.asked if not a.startswith("\n[")]
    assert [a for a in asked if a != F.VERDICT_PROMPT][1:] == [K.RESULT_PROMPT.format(n=1, kind="ram"), K.RESULT_PROMPT.format(n=2, kind="cpu")], asked
    assert asked.count(F.VERDICT_PROMPT) == 2
    second = T.record(run_dir, 0, "cpu")[0]
    assert "BOARD MEMORY 2, what has been done so far: these items of the list have been removed from the board: 1 (ram)." in second["preamble"]
    assert len(astra.turns) == 6  # the reading, its check, and per item one decision and the core's result check: no turn of the approach instance after a trial


def test_end_to_end_after_a_failure_the_operator_chooses_and_the_menu_follows(tmp_path, monkeypatch):
    code, sink, astra, term, run_dir = end_to_end(tmp_path, monkeypatch, ["2"], ["cpu_fan", "0", "0"], trials=1)  # failure; 0 = end the pass; 0 = exit
    assert code == 0 and not (T.record(run_dir, 0, "ram")[1] / K.RECORD_NAME).exists()
    j = T.journal(run_dir)
    assert next(e for e in j if e["event"] == "then_skill_list_end")["end"] == "the operator ended it after a trial without a skill"
    assert not any(e["event"] == "then_skill_item_removed" for e in j) and [e["item"] for e in j if e["event"] == "frontier_board_item"] == [1]
    assert any(a.startswith("[LIST] item 1, the ram: no skill ran; it is still on the board.") for a in term.asked)


def test_end_to_end_after_a_failure_n_leaves_the_part_and_goes_on_and_enter_tries_again(tmp_path, monkeypatch):
    # item 1: failure, Enter = again: failure, n = go on; item 2: success and its skill
    code, sink, astra, term, run_dir = end_to_end(tmp_path, monkeypatch, ["2", "2", "1"], ["cpu_fan", "", "n", "1", "0"], trials=3)  # 1 = item 2's result check
    assert code == 0 and not astra.replies, term.shown[-8:]
    j = T.journal(run_dir)
    assert [(e["item"], e["kind"]) for e in j if e["event"] == "then_skill_list_trial"] == [(1, "ram"), (1, "ram"), (2, "cpu")]
    assert [(e["item"], e["removed"]) for e in j if e["event"] == "then_skill_item_removed"] == [(2, [2])]  # item 1 stays on the board
    assert skill_record(run_dir, 0, "cpu")["outcome"] == K.COMPLETED and "removed from the board" not in " ".join(T.record(run_dir, 0, "cpu")[0]["preamble"])


# the result check (the core's judgment from the result views AND the operator's key are both recorded; the operator's key decides)


def result_record(run_dir, comp, idx=0):
    return json.loads((run_dir / "astra" / "adhoc" / comp / f"trial_{idx:03d}" / K.RESULT_NAME).read_text())


def test_end_to_end_result_check_records_the_cores_judgment_and_the_operators_key_and_the_key_decides(tmp_path, monkeypatch):
    # item 1: the core says removed, not in its place; the operator: 1. item 2: the core says not removed; the operator: 2. Both items are off the board.
    code, sink, astra, term, run_dir = end_to_end(tmp_path, monkeypatch, ["1", "1"], ["cpu_fan", "1", "2", "0"], core=[core_result("yes", "no"), core_result("no", "unsure")])
    assert code == 0 and not astra.replies, term.shown[-8:]
    ram, cpu = result_record(run_dir, "ram"), result_record(run_dir, "cpu")
    assert ram["schema"] == K.RESULT_SCHEMA and ram["board"] == {"id": "b001", "item": 1, "kind": "ram"} and ram["the_pass_follows"] == "the operator's key"
    assert (ram["core"]["reply"]["removed"], ram["core"]["reply"]["sorted"]) == ("yes", "no") and ram["operator"] == {"key": "1", "removed": True, "sorted": True, "input_closed": False}
    assert (cpu["core"]["reply"]["removed"], cpu["core"]["reply"]["sorted"]) == ("no", "unsure") and cpu["operator"] == {"key": "2", "removed": True, "sorted": False, "input_closed": False}
    tdir = T.record(run_dir, 0, "ram")[1]
    turn = ram["core"]["turns"][0]
    assert turn["kind"] == "result_check" and turn["text_sent"].startswith("RESULT CHECK, item 1 of your list, the ram: ") and "SIDE, WRIST, WRIST CROP" in turn["text_sent"]
    assert turn["images_sent"] == [str(tdir / f"result_{v}.png") for v in F.SENT_VIEWS] and all((tdir / f"result_{v}.png").is_file() for v in F.SENT_VIEWS)
    board = json.loads((run_dir / "astra" / "board" / "b001" / "board.json").read_text())
    assert ram["core"]["thread_id"] == board["thread_id"] and astra.turns[3]["text"] == turn["text_sent"]  # the board's own conversation, right after item 1's decision
    j = T.journal(run_dir)
    assert [(e["item"], e["operator_key"], e["core"]["removed"]) for e in j if e["event"] == "then_skill_result_check"] == [(1, "1", "yes"), (2, "2", "no")]
    assert [(e["item"], e["removed"]) for e in j if e["event"] == "then_skill_item_removed"] == [(1, [1]), (2, [1, 2])]  # the operator's key, not the core's "no"
    names = [e["event"] for e in j]
    assert names.index("then_skill_result_check") < names.index("then_skill_item_removed")
    assert "[RESULT CHECK] the core: removed yes, sorted no (the slot is empty and the part lies beside the board)" in term.shown
    assert ram["interrupted"] is False and ram["operator_prompt"].startswith("[RESULT CHECK] item 1, the ram: what do you see? After 1 or 2 the pass goes on at once, with no approval")
    assert "where no such part lay" not in turn["text_sent"] and "sorted = whether it now lies put down beside the board (" in turn["text_sent"]  # a second stick of a kind is put where the first lies
    assert [e["by"] for e in j if e["event"] == "then_skill_item_removed"] == ["your key at the result check"] * 2
    assert "[BOARD] item 1, the ram, is off the board (your key at the result check): on to item 2, the cpu." in term.shown


def test_end_to_end_result_check_key_3_leaves_the_item_on_the_board_and_the_operator_chooses(tmp_path, monkeypatch):
    # item 1: the skill completed, the core says removed, the operator says it is still on the board (3); then 0 = end the pass; 0 = exit
    code, sink, astra, term, run_dir = end_to_end(tmp_path, monkeypatch, ["1"], ["cpu_fan", "3", "0", "0"], trials=1)
    assert code == 0 and skill_record(run_dir, 0, "ram")["outcome"] == K.COMPLETED
    assert result_record(run_dir, "ram")["operator"] == {"key": "3", "removed": False, "sorted": False, "input_closed": False}
    j = T.journal(run_dir)
    assert not any(e["event"] == "then_skill_item_removed" for e in j) and [e["item"] for e in j if e["event"] == "frontier_board_item"] == [1]
    assert next(e for e in j if e["event"] == "then_skill_list_end")["end"] == "the operator ended it after a skill that left the part on the board"
    assert any(a.startswith("[LIST] item 1, the ram: the skill ran, but by your answer the part is still on the board.") for a in term.asked)


def test_end_to_end_result_check_goes_on_with_the_operators_key_when_the_cores_reply_is_not_usable(tmp_path, monkeypatch):
    code, sink, astra, term, run_dir = end_to_end(tmp_path, monkeypatch, ["1"], ["cpu_fan", "x", "1", "0"], kinds=("ram",), trials=1, core=[{"removed": "maybe"}])  # x: not a key, asked again
    assert code == 0, term.shown[-8:]
    rec = result_record(run_dir, "ram")
    assert rec["core"]["reply"] is None and "error" in rec["core"]["turns"][0] and rec["operator"]["key"] == "1"
    assert "an answer is needed: press 1, 2 or 3" in term.shown and any(x.startswith("[RESULT CHECK] the core's reply was not usable") for x in term.shown)
    assert [(e["item"], e["removed"]) for e in T.journal(run_dir) if e["event"] == "then_skill_item_removed"] == [(1, [1])]


def test_end_to_end_is_refused_without_the_list_and_the_operators_verdict(tmp_path, capsys):
    for extra in ((), ("--core",), ("--no-g",)):
        code = run(tmp_path, ["cpu_fan", "0"], [], "--end-to-end", *extra)[0]
        assert code == A.EXIT_REFUSED and "--end-to-end follows the board's list" in capsys.readouterr().err and not (tmp_path / "out").exists()


# stops and faults around the skill


def test_s_or_q_at_the_verdict_prompt_of_a_loop_ends_it_and_no_skill_runs_whatever_the_verdict(tmp_path, monkeypatch):
    # frontier_approach then says "the loop ends after this trial; the arm stays where it is" and still asks the verdict: a 1 must not start the skill
    code, sink, astra, term, run_dir = end_to_end(tmp_path, monkeypatch, ["q", "1"], ["cpu_fan", "", "0"], trials=1)  # Enter = the return; 0 = exit
    assert code == 0 and not (T.record(run_dir, 0, "ram")[1] / K.RECORD_NAME).exists(), term.shown[-8:]
    assert json.loads((T.record(run_dir, 0, "ram")[1] / F.VERDICT_NAME).read_text())["verdict"] == "success"
    j = T.journal(run_dir)
    assert not any(e["event"] in ("then_skill_begin", "then_skill_item_removed") for e in j)
    assert next(e for e in j if e["event"] == "then_skill_list_end")["end"] == "q at the verdict prompt"
    assert "[SKILL] not run: q at the verdict prompt; the arm stays where Astra stopped." in term.shown
    assert 231 not in [kw.get("pos", kw.get("position")) for n, kw in sink["robot"].calls if n == "set_gripper"]  # the RAM skill's closing command


def test_end_to_end_reads_the_board_once_and_does_not_run_without_a_list(tmp_path, monkeypatch):
    # the reading is not confirmed within the checks: nothing is stored. The pass does not run and the board is NOT read a second time by itself.
    replies = [T.board_reply(turn=20.0, kinds=("ram", "cpu")), T.align(False, 10.0), T.align(False, 5.0)]
    code, sink, astra, term, run_dir = end_to_end(tmp_path, monkeypatch, [], ["cpu_fan", "0"], replies=replies)
    j = T.journal(run_dir)
    assert code == 0 and len(astra.turns) == 3 and sum(e["event"] == "frontier_board_begin" for e in j) == 1
    assert "[LIST] --end-to-end: there is no list to follow (the board was not read): the pass does not run. The menu follows." in term.shown
    assert not any(e["event"] == "then_skill_list_trial" for e in j)


def test_end_to_end_makes_the_reading_and_every_turn_once(tmp_path, monkeypatch):
    code, sink, astra, term, run_dir = end_to_end(tmp_path, monkeypatch, ["1", "1"], ["cpu_fan", "1", "1", "0"])
    j = T.journal(run_dir)
    assert code == 0 and sum(e["event"] == "frontier_board_begin" for e in j) == 1 and len(T.core_starts(run_dir)) == 1  # ram and cpu share the turn


def test_a_stop_key_typed_after_the_executors_last_read_halts_and_the_item_is_not_marked(tmp_path):
    counting = KeysDuringTheSkill(SCRIPT, "s", 10 ** 6, verdicts=["1"])
    assert run(tmp_path / "count", None, [to_goal()], term=counting)[0] == 0
    last = counting.reads  # the entry's own read after the settle is the last one of the skill part
    term = KeysDuringTheSkill(SCRIPT, "s", last, verdicts=["1"])
    code, sink, astra, term, run_dir = run(tmp_path / "late", None, [to_goal()], term=term)
    out = skill_record(run_dir)
    assert code != 0 and out["outcome"] == K.COMPLETED and out["executor_return"]["stop_key"] is None and out["post_skill_stop_key"] == "s"
    j = T.journal(run_dir)
    assert [e["key"] for e in j if e["event"] == "then_skill_late_stop_key"] == ["s"] and not any(e["event"] == "reset_begin" for e in j)


def test_end_to_end_result_check_key_3_then_again_checks_the_same_item_a_second_time(tmp_path, monkeypatch):
    # item 1 (ram): success, skill, check: 3; Enter = again; success, skill, check: 1; item 2 (cpu): failure, 0 = end the pass; 0 = exit
    code, sink, astra, term, run_dir = end_to_end(tmp_path, monkeypatch, ["1", "1", "2"], ["cpu_fan", "3", "", "1", "0", "0"], trials=3)
    assert code == 0 and not astra.replies, term.shown[-8:]
    first, second = result_record(run_dir, "ram", 0), result_record(run_dir, "ram", 1)
    assert (first["operator"]["key"], second["operator"]["key"]) == ("3", "1") and first["core"]["thread_id"] == second["core"]["thread_id"]
    j = T.journal(run_dir)
    assert [(e["item"], e["removed"]) for e in j if e["event"] == "then_skill_item_removed"] == [(1, [1])]
    assert [(e["item"], e["kind"]) for e in j if e["event"] == "then_skill_list_trial"] == [(1, "ram"), (1, "ram"), (2, "cpu")]


def test_end_to_end_result_check_is_recorded_when_the_input_closes_at_its_prompt(tmp_path, monkeypatch):
    code, sink, astra, term, run_dir = end_to_end(tmp_path, monkeypatch, ["1"], ["cpu_fan"], trials=1)  # no answer is left at the result prompt
    assert code == A.EXIT_HALT
    rec = result_record(run_dir, "ram")
    assert rec["operator"] == {"key": None, "removed": None, "sorted": None, "input_closed": True} and rec["interrupted"] is False and rec["core"]["reply"]["removed"] == "yes"
    assert not any(e["event"] == "then_skill_item_removed" for e in T.journal(run_dir))


def test_end_to_end_result_check_is_recorded_when_the_session_halts_during_the_cores_turn(tmp_path, monkeypatch):
    # a dead app-server at the check must not leave the core's turn in no record
    turn = T.FakeAstra.turn

    def dying(self, thread, text, images, schema=F.SCHEMA):
        try:
            return turn(self, thread, text, images, schema)
        except ConnectionError:
            self.is_alive = False
            raise
    monkeypatch.setattr(T.FakeAstra, "turn", dying)
    code, sink, astra, term, run_dir = end_to_end(tmp_path, monkeypatch, ["1"], ["cpu_fan", "1", "0"], kinds=("ram",), trials=1, core=[ConnectionError("app server closed stdout")])
    assert code == A.EXIT_HALT
    rec = result_record(run_dir, "ram")
    assert rec["interrupted"] is True and rec["core"]["reply"] is None and "app server closed stdout" in rec["core"]["turns"][0]["error"]
    assert rec["operator"] == {"key": None, "removed": None, "sorted": None, "input_closed": False}
    j = T.journal(run_dir)
    assert [(e["interrupted"], e["operator_key"]) for e in j if e["event"] == "then_skill_result_check"] == [(True, None)]
    assert not any(e["event"] == "then_skill_item_removed" for e in j)


def test_end_to_end_result_check_goes_on_with_the_operators_key_when_the_cores_turn_times_out(tmp_path, monkeypatch):
    code, sink, astra, term, run_dir = end_to_end(tmp_path, monkeypatch, ["1"], ["cpu_fan", "1", "0"], kinds=("ram",), trials=1, core=[TimeoutError("app-server reply timed out")])
    assert code == 0, term.shown[-8:]
    rec = result_record(run_dir, "ram")
    assert rec["interrupted"] is False and rec["core"]["reply"] is None and "timed out" in rec["core"]["turns"][0]["error"] and rec["operator"]["key"] == "1"
    assert [(e["item"], e["removed"]) for e in T.journal(run_dir) if e["event"] == "then_skill_item_removed"] == [(1, [1])]
