"""Experiment A x joint-execution mode: default paper (camera-ready), explicit coordinated (tree rule).

Drives the real ``experiment_a.main`` (sim transports) with the donor's real OpenPIAdapter /
RolloutEvalRunner / TracedChunkRunner. Only the policy answer and a command spy are test-local.
"""
from __future__ import annotations

import json
import types

import numpy as np
import pytest

from frontier_disassembly import experiment_a as A
from test_experiment_a import (  # noqa: F401 - fixtures are imported so they apply here too
    DONOR,
    ScriptedTerminal,
    donor,
    donor_root_default,
    isolate_donor_imports,
    names_of,
    pytestmark as needs_donor,
    rows,
    run_cli,
    stand_in_checkpoint,
    trial_dir,
)


def _tree_targets(chunk, measured_q, step=0.1):
    """Transcription of realtree UR5eRobot.execute's arm rule (independent of the donor code)."""
    out, prev = [], None
    for a in np.asarray(chunk, float).reshape(-1, 7):
        t = a.copy()
        ref = prev if prev is not None else np.asarray(measured_q, float)[:6]
        d = t[:6] - ref
        m = float(np.max(np.abs(d)))
        if m > step:
            t[:6] = ref + d * (step / m)
        out.append(t[:6].copy())
        prev = t[:6]
    return np.asarray(out)


@pytest.fixture
def spies(monkeypatch):
    """Record every arm target the sim robot receives and every measured read; make the policy's first
    chunk exceed the 0.1-rad step so the tree branch is exercised, then answer a native stop."""
    rec = {"commands": [], "measured": [], "chunks": []}
    orig_cmd, orig_meas = A.SimRobot.command_joint_state, A.SimRobot.get_joint_state

    def cmd(self, target):
        rec["commands"].append(np.array(target, dtype=float, copy=True))
        return orig_cmd(self, target)

    def meas(self):
        v = orig_meas(self)
        rec["measured"].append(np.asarray(v, float)[:6].copy())
        return v

    def infer(self, request):
        idx = self.queries
        self.queries += 1
        q = np.asarray(request["observation/state"], dtype=float)[:6]
        if idx >= 1:
            chunk = np.tile(np.append(q, 1.0), (10, 1))  # native stop chunk
        else:
            chunk = np.zeros((10, 7))
            for k in range(10):
                chunk[k, :6] = q + (k + 1) * np.array([0.15, -0.06, 0.03, 0.0, 0.02, 0.0])
            chunk[:, 6] = 0.2
            rec["chunks"].append(chunk.copy())
        return {"actions": chunk}

    monkeypatch.setattr(A.SimRobot, "command_joint_state", cmd)
    monkeypatch.setattr(A.SimRobot, "get_joint_state", meas)
    monkeypatch.setattr(A.SimPolicy, "infer", infer)
    return rec


ONE_TRIAL = ["1", "", "1", ""]


def _legacy_paper(action, obs_q):
    target = np.array(action, dtype=np.float64)
    current_q = np.asarray(obs_q, float)[:6]
    delta = target[:6] - current_q
    t = np.clip(current_q + np.clip(delta, -0.05, 0.05), -2 * np.pi, 2 * np.pi)
    target[:6] = current_q + (t - current_q)
    target[6] = np.clip(target[6], 0.0, 1.0)
    return target


@needs_donor
def test_default_is_paper_and_reproduces_the_camera_ready_commands(tmp_path, spies):
    code, sink, run_dir = run_cli(tmp_path, ScriptedTerminal(list(ONE_TRIAL), stops=[{}]))
    assert code == A.EXIT_OK
    assert "get_joint_state" not in names_of(sink["robot"])  # no new dispatch-time read in paper
    prov = json.loads((run_dir / "experiment_a" / "provenance.json").read_text())
    meta = json.loads((run_dir / "experiment_a" / "session_meta.json").read_text())
    assert prov["joint_execution"]["mode"] == "paper" and meta["joint_execution"]["mode"] == "paper"
    assert meta["runner_profile"]["joint_execution_mode"] == "paper"
    tdir = trial_dir(run_dir, "cpu_fan", 0)
    trace = [json.loads(x) for x in (tdir / "action_trace.jsonl").read_text().splitlines()]
    import pickle

    executed = [r for r in trace if r["type"] == "executed_action"]
    assert len(executed) == 10 and len(spies["commands"]) == 10
    for r, sent in zip(executed, spies["commands"]):
        with open(tdir / f"frame_{r['frame_index']:04d}.pkl", "rb") as fh:
            obs_q = np.asarray(pickle.load(fh)["joint_positions"], float)
        expect = _legacy_paper(r["executed_action"], obs_q)
        assert sent.tobytes() == expect.tobytes() and np.asarray(r["post_safety_clamp_action"]).tobytes() == expect.tobytes()
        assert "joint_execution_mode" not in r["extra"]


@needs_donor
def test_coordinated_complete_chunk_matches_the_tree_rule_with_current_t3(tmp_path, spies):
    code, sink, run_dir = run_cli(tmp_path, ScriptedTerminal(list(ONE_TRIAL), stops=[{}]), "--joint-execution-mode", "coordinated", "--use-current-t3")
    assert code == A.EXIT_OK
    assert rows(run_dir)[0]["stop_source"] == "model_stop_token"
    assert len(spies["measured"]) == 1 and len(spies["commands"]) == 10  # one fresh read for the one executed chunk
    got = np.stack([c[:6] for c in spies["commands"]])
    assert got.tobytes() == _tree_targets(spies["chunks"][0], spies["measured"][0]).tobytes()
    prov = json.loads((run_dir / "experiment_a" / "provenance.json").read_text())
    assert prov["joint_execution"]["mode"] == "coordinated" and prov["joint_execution"]["tree_command_parity_claimed"] is True
    assert prov["model_identity_mode"] == "use_current_t3_unpinned"  # model choice is independent of the mode
    tdir = trial_dir(run_dir, "cpu_fan", 0, config="adhoc")
    if not tdir.exists():
        tdir = next(run_dir.rglob("trial_000"))
    trace = [json.loads(x) for x in (tdir / "action_trace.jsonl").read_text().splitlines()]
    ex = [r for r in trace if r["type"] == "executed_action"]
    assert [r["extra"]["row_in_chunk"] for r in ex] == list(range(10))
    assert ex[0]["extra"]["joint_reference_source"] == "measured_at_dispatch" and ex[-1]["extra"]["dispatch_status"] == "acknowledged"


@needs_donor
def test_coordinated_operator_stop_between_inference_and_dispatch_sends_nothing(tmp_path, spies):
    term = ScriptedTerminal(list(ONE_TRIAL), stops=[{1: "manual_stop"}])  # key lands between inference and dispatch
    code, sink, run_dir = run_cli(tmp_path, term, "--joint-execution-mode", "coordinated")
    assert code == A.EXIT_OK and rows(run_dir)[0]["stop_source"] == "manual_stop"
    assert "command_joint_state" not in names_of(sink["robot"]) and spies["commands"] == []


@needs_donor
def test_resume_refuses_cross_mode_and_treats_unlabelled_runs_as_paper(tmp_path, spies):
    code, sink, run_dir = run_cli(tmp_path, ScriptedTerminal(list(ONE_TRIAL), stops=[{}]))
    assert code == A.EXIT_OK
    start = json.loads((run_dir / "experiment_a" / "session_start.json").read_text())
    argv = ["--output-root", str(tmp_path / "out"), "--run-id", "r1", "--sim", "--resume", "--settle-timeout-s", "0.4",
            "--profile-receipt", str(tmp_path / "n.json")]
    ov = {"fast": True, "start_q": start["joints"], "start_gripper": start["gripper"]}
    sink2 = {}
    assert A.main([*argv, "--joint-execution-mode", "coordinated"], terminal=ScriptedTerminal(["1"]), sim_sink=sink2, sim_overrides=dict(ov)) == A.EXIT_REFUSED
    assert "robot" not in sink2 or sink2["robot"].count("move_joints") == 0
    # an older run without the label (legacy == paper): paper resumes, coordinated is refused
    prov_path = run_dir / "experiment_a" / "provenance.json"
    prov = json.loads(prov_path.read_text())
    prov.pop("joint_execution")
    prov_path.write_text(json.dumps(prov))
    assert A.main([*argv, "--joint-execution-mode", "coordinated"], terminal=ScriptedTerminal(["1"]), sim_sink={}, sim_overrides=dict(ov)) == A.EXIT_REFUSED
    assert A.main(argv, terminal=ScriptedTerminal(["0"]), sim_sink={}, sim_overrides=dict(ov)) == A.EXIT_OK
    assert "joint_execution" not in json.loads(prov_path.read_text())  # the older record is not rewritten


def test_a_donor_that_predates_modes_runs_paper_only(tmp_path):
    old = types.SimpleNamespace(root=DONOR, safety=types.SimpleNamespace(SafetyMonitor=object),
                                runner=types.SimpleNamespace(RolloutEvalConfig=type("C", (), {"__dataclass_fields__": {}})))
    assert A.joint_execution_label(old, "paper")["mode"] == "paper"
    assert A._config_mode_kwargs(old, "paper") == {}
    with pytest.raises(A.Refused):
        A.joint_execution_label(old, "coordinated")
    with pytest.raises(A.Refused):
        A._config_mode_kwargs(old, "coordinated")
