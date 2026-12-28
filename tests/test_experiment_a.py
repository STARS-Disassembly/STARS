"""Experiment A thin donor adapter: CPU/inert tests through the public adapter seam.

The REAL donor modules (SEA-VLA scripts/src) are imported read-only and driven with inert
transports: a real ``OpenPIAdapter`` answered by a fake policy, the donor's real
``RolloutEvalRunner._run_one_trial`` / ``TracedChunkRunner`` / ``VLAAgent`` / writer / feedback /
``_move_home_with_event`` / ``_stop_after_model_rollout``, and a fake robot/camera. No GPU, model,
socket, device or pygame.
"""
from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import os
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from unittest import mock

import pytest

from frontier_disassembly import experiment_a as A
from frontier_disassembly import terminal_heavy_server as T

REPO = Path(__file__).resolve().parents[1]
# Read-only donor tree. Staged verification points this at a candidate snapshot (never the live tree is edited).
DONOR = A.DEFAULT_DONOR_ROOT  # SEA_VLA_ROOT
TELE_PY = Path(sys.executable)
pytestmark = pytest.mark.skipif(not (DONOR / "scripts" / "run_stage_b_rollout_eval.py").is_file(), reason="donor tree not present")
REQUEST_KEYS = ["observation/image", "observation/state", "observation/wrist_image", "prompt"]
S8 = {8: "manual_stop"}  # scripted `s` on the 9th keyboard poll (>= 4 control steps: the arm leaves the start by > HOME tolerance)


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def isolate_donor_imports():
    """Per-test cleanup: no SEA-VLA `src`/`scripts` (or stubs) left in sys.modules / sys.path."""
    before_mods, before_path = set(sys.modules), list(sys.path)
    stubbed = []
    for name in ("zmq", "tyro"):  # inert stand-ins only where the interpreter lacks them (vla env)
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = mock.MagicMock(name=name)
            stubbed.append(name)
    try:
        yield
    finally:
        for m in list(sys.modules):
            if m not in before_mods and (m == "src" or m.startswith("src.") or m == "scripts" or m.startswith("scripts.") or m in stubbed):
                del sys.modules[m]
        sys.path[:] = before_path


@pytest.fixture(autouse=True)
def donor_root_default(monkeypatch):
    """main() without --donor-root uses the same donor as the tests."""
    monkeypatch.setattr(A, "DEFAULT_DONOR_ROOT", DONOR)


@pytest.fixture(autouse=True)
def stand_in_checkpoint(monkeypatch, tmp_path_factory):
    """The pinned policy checkpoint is not in the repository: norm files with a hash of their own stand in for it."""
    monkeypatch.setattr(T, "CHECKPOINT", tmp_path_factory.mktemp("checkpoint"))
    for p in A.default_identity().alias_paths():
        p.parent.mkdir(parents=True)
        p.write_text("{}")
    monkeypatch.setattr(T, "NORM_SHA", A.sha256_file(p))
    cfg = json.loads(A.PROBE_CONFIG.read_text())  # what the served identity is compared with
    cfg["model"].update(checkpoint_path=str(T.CHECKPOINT), norm_stats_path=str(p), norm_stats_sha256=T.NORM_SHA)
    (T.CHECKPOINT / "terminal_heavy.json").write_text(json.dumps(cfg))
    monkeypatch.setattr(A, "PROBE_CONFIG", T.CHECKPOINT / "terminal_heavy.json")


@pytest.fixture
def donor():
    return A.load_donor(DONOR)


class ScriptedTerminal:
    """Same duck type as TerminalIO. ``stops``: one {poll_index: key} dict per keys() phase."""

    def __init__(self, answers, stops=None, on_ask=None, tty=True):
        self.answers, self.stops, self.on_ask, self.tty = list(answers), list(stops or []), on_ask, tty
        self.asked, self.shown, self.phases, self.eof = [], [], 0, False
        self._phase, self._i = None, 0

    def is_tty(self):
        return self.tty

    @contextlib.contextmanager
    def keys(self):
        self.phases += 1
        self._phase, self._i = (self.stops.pop(0) if self.stops else {}), 0
        try:
            yield
        finally:
            self._phase = None

    def poll_stop(self):
        if self._phase is None:
            return None
        k = self._phase.get(self._i)
        self._i += 1
        if k == "ctrl_c":
            raise KeyboardInterrupt
        return k

    def ask(self, prompt):
        self.asked.append(prompt)
        if self.on_ask:
            self.on_ask(prompt)
        if not self.answers:
            self.eof = True
            return None
        return self.answers.pop(0)

    def show(self, text):
        self.shown.append(text)


def run_cli(tmp_path, term, *extra, run_id="r1", overrides=None, sink=None, **injected):
    sink = {} if sink is None else sink
    ov = {"fast": True, **(overrides or {})}
    argv = ["--output-root", str(tmp_path / "out"), "--run-id", run_id, "--profile-receipt", str(tmp_path / "no_receipt.json"), "--settle-timeout-s", "0.4", "--sim", *extra]
    code = A.main(argv, terminal=term, sim_sink=sink, sim_overrides=ov, **injected)
    return code, sink, tmp_path / "out" / f"run_{run_id}"


def live_run(tmp_path, donor, term, *extra, meta="published", conn=None, joystick_factory=None, resolver=None, **injected):
    """The LIVE code path with every transport faked: ZMQ clients -> SimRobot/SimCamera, policy -> SimPolicy, TCP pre-check patched."""
    ident = A.default_identity()
    home, _, _ = A.strict_home(DONOR)
    robot = A.SimRobot([h + 0.3 for h in home], injected.pop("start_gripper", 120))
    fresh, policy_log = [], []
    metadata = {} if meta == "launcher" else {**ident.expected_server_metadata(), **(meta if isinstance(meta, dict) else {})}
    nsa = injected.pop("native_stop_after", 0)

    def adapter_factory(a):
        pol = A.SimPolicy(metadata, native_stop_after=nsa, log=policy_log)
        ad = object.__new__(donor.vla.OpenPIAdapter)
        ad.policy, ad.open_loop_horizon = pol, int(a.open_loop_horizon)
        return ad

    def stop_factory():
        fresh.append(A.SimStopClient())
        return fresh[-1]

    sink = {"robot": robot, "fresh": fresh, "policy_log": policy_log}
    argv = ["--output-root", str(tmp_path / "out"), "--run-id", "r1", "--profile-receipt", str(tmp_path / "no_receipt.json"), "--settle-timeout-s", "0.4",
            "--live", "--confirm-hardware", "--policy-host", "127.0.0.1", "--policy-port", "8000", *extra]
    cms = [mock.patch.object(donor.robot_node, "ZMQClientRobot", lambda port, host: robot), mock.patch.object(donor.camera_node, "ZMQClientCamera", lambda port, host, camera_name: A.SimCamera()),
           mock.patch("socket.create_connection", conn or mock.MagicMock())]
    with contextlib.ExitStack() as stack:
        for cm in cms:
            stack.enter_context(cm)
        code = A.main(argv, terminal=term, donor=donor, adapter_factory=adapter_factory, stop_client_factory=injected.pop("stop_client_factory", stop_factory),
                      joystick_factory=joystick_factory, joystick_resolver=resolver or (lambda: None), runner_sleep=lambda s: None, **injected)
    return code, sink, tmp_path / "out" / "run_r1"


def trial_dir(run_dir, comp, idx, config="adhoc"):
    return run_dir / "terminal_stop_heavy__cont9999_u10000" / config / comp / f"trial_{idx:03d}"


def rows(run_dir):
    p = run_dir / "summary.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def sidecar(run_dir, comp, idx):
    return json.loads((trial_dir(run_dir, comp, idx) / "experiment_a_trial.json").read_text())


def events(run_dir):
    return [json.loads(x) for x in (run_dir / "experiment_a" / "journal.jsonl").read_text().splitlines()]


def manifest(run_dir):
    return json.loads((run_dir / "experiment_a" / "run_manifest.json").read_text())


def names_of(robot):
    return [n for n, _ in robot.calls]


def moves_after_last_command(robot):
    n = names_of(robot)
    last = len(n) - 1 - n[::-1].index("command_joint_state")  # the last policy dispatch
    return [x for x in n[last:] if x in ("move_joints", "move_linear")]


def tree_snapshot(root: Path, subdirs=("configs", "scripts", "src")):
    snap = {}
    for sd in subdirs:
        for dp, dn, fn in os.walk(root / sd):
            dn[:] = [d for d in dn if d != "__pycache__"]
            for f in fn:
                p = Path(dp) / f
                st = p.stat()
                snap[str(p)] = (st.st_size, st.st_mtime_ns)
    return snap


def protected_hashes():
    ident = A.default_identity()
    out = {rel: A.sha256_file(DONOR / rel) for rel in A.HASHED_DONOR_FILES}
    out.update({str(p): A.sha256_file(p) for p in ident.alias_paths()})
    out.update({f"frontier:{n}": A.sha256_file(REPO / "configs" / n) for n in ("cell.example.json", "terminal_heavy.json")})
    return out


def assert_halt_hygiene(run_dir):
    m = manifest(run_dir)
    assert m["exit_code"] == 3 and m["protected_sha256_unchanged"] is True


# ---------------------------------------------------------------------------
# profile authentication is a one-time preparation step, not a runtime prerequisite
# ---------------------------------------------------------------------------


def test_runtime_never_reads_the_historical_trees(tmp_path, donor):
    seen = []
    orig = Path.read_text

    def spy(self, *a, **k):
        seen.append(str(self))
        return orig(self, *a, **k)

    with mock.patch.object(Path, "read_text", spy):
        code, _, _ = run_cli(tmp_path, ScriptedTerminal(["q"]))
    assert code == A.EXIT_OK and not [p for p in seen if "stage_b_rollout_eval/run_" in p or "TERMINAL_HEAVY_HISTORICAL" in p]


def test_a_wrong_norm_hash_is_refused(tmp_path):
    ident = A.default_identity()
    wrong = dataclasses.replace(ident, norm_sha256="0" * 64)
    assert A.main(["--output-root", str(tmp_path / "o"), "--sim", "--profile-receipt", str(tmp_path / "x.json")], terminal=ScriptedTerminal(["q"]), identity=wrong) == A.EXIT_REFUSED


def test_profile_drift_against_a_receipt_is_refused(tmp_path):
    rec = tmp_path / "profile.json"
    r = {"runner_profile": dict(A.PINNED_PROFILE)}
    r["runner_profile"]["fps"] = 11
    rec.write_text(json.dumps(r))
    term = ScriptedTerminal(["1"])
    code = A.main(["--output-root", str(tmp_path / "out"), "--run-id", "d", "--sim", "--profile-receipt", str(rec)], terminal=term, sim_sink={})
    assert code == A.EXIT_REFUSED and term.asked == []  # refused before even the component menu
    # and a matching receipt is accepted, recorded in the manifest with an empty diff
    r["runner_profile"]["fps"] = 10
    rec.write_text(json.dumps(r))
    code, _, run_dir = run_cli(tmp_path, ScriptedTerminal(["1", "q"]), "--profile-receipt", str(rec))
    assert code == A.EXIT_OK and manifest(run_dir)["provenance"]["profile_vs_receipt"]["diff"] == {}


def test_the_pinned_profile_is_the_camera_ready_one_not_the_donor_defaults(donor, tmp_path):
    code, _, run_dir = run_cli(tmp_path, ScriptedTerminal(["1", "q"]))
    meta = json.loads((run_dir / "experiment_a" / "session_meta.json").read_text())["runner_profile"]
    assert (meta["fps"], meta["max_steps"], meta["open_loop_horizon"], meta["image_size"], meta["inference_obs_mode"], meta["inference_obs_max_wait_ms"]) == (10, 600, 10, 256, "and", 50.0)
    assert meta["gripper_cap_enabled"] is True and meta["gripper_cap_value_norm"] == 160 / 255 and meta["gripper_cap_components"] == ["cpu_fan", "ram", "connector", "graphic_card"]
    assert meta["binary_feedback"] is True and meta["disable_safety"] is False
    dflt = donor.runner.RolloutEvalConfig()
    assert dflt.gripper_cap_enabled is False and dflt.binary_feedback is False  # the donor class defaults really do differ
    prov = manifest(run_dir)["provenance"]
    assert prov["pinned_profile"]["mandatory_break_every"] == 0 and "servo_stop_before_every_reset" in " ".join(prov["deviations"])
    assert prov["source_baseline"]["present"] in (True, False) and prov["source_baseline"].get("differs", []) is not None


# ---------------------------------------------------------------------------
# package root
# ---------------------------------------------------------------------------


def test_one_src_root_per_process_foreign_root_refused(monkeypatch):
    foreign = types.ModuleType("src")
    foreign.__path__ = ["/elsewhere/collection-runtime/src"]
    monkeypatch.setitem(sys.modules, "src", foreign)
    with pytest.raises(A.Refused, match="one src root per process"):
        A.guard_package_roots(DONOR)
    with pytest.raises(A.Refused, match="one src root per process"):
        A.load_donor(DONOR)


def test_donor_modules_come_only_from_the_donor_root(donor):
    assert [str(Path(p)) for p in sys.modules["src"].__path__] == [str(DONOR / "src")]
    assert not any("collection-runtime" in str(getattr(m, "__file__", "") or "") for m in sys.modules.values())


# ---------------------------------------------------------------------------
# the operator's full sequence through the public CLI seam
# ---------------------------------------------------------------------------

OPERATOR_ANSWERS = [
    "1",  # choose cpu_fan (before any connection)
    "",  # Enter: start trial 0
    "1", "",  # after s: success, no note
    "",  # menu Enter: repeat from the CURRENT start (trial 1, native STOP)
    "2", "pose a little low",  # failure + note
    "2",  # menu: reposition the start with the joystick
    "",  # Enter: start trial 2 from the NEW start
    "1", "",
    "3", "5",  # menu: change component to cpu, keep the start
    "",  # Enter: start trial 3 (cpu)
    "2", "",
    "q",  # quit
]


def test_operator_sequence_full_loop(tmp_path, donor, monkeypatch):
    before_donor, before_hash = tree_snapshot(DONOR), protected_hashes()
    sink_ref, stop_calls, resets = {}, [], []
    term = ScriptedTerminal(OPERATOR_ANSWERS, stops=[S8, {}, {}, S8, {}], on_ask=lambda p: stop_calls_first.append("robot" in sink_ref) if not stop_calls_first else None)
    stop_calls_first = []
    orig_stop = donor.collection.LiveCollector._stop_after_model_rollout

    def spy_stop(self, src):
        stop_calls.append((src, len(term.asked)))
        return orig_stop(self, src)

    monkeypatch.setattr(donor.collection.LiveCollector, "_stop_after_model_rollout", spy_stop)
    run_dir_guess = tmp_path / "out" / "run_r1"
    orig_write, cur = A.Journal.write, {}

    def spy_write(self, event, **payload):
        robot = sink_ref.get("robot")
        if event == "reset_begin":  # result + sidecar must already be on disk
            cur.update(sid=payload["start_id"], b=len(robot.calls), rows=len(rows(run_dir_guess)), sidecars=len(list(run_dir_guess.glob("terminal_stop_heavy__cont9999_u10000/adhoc/*/trial_*/experiment_a_trial.json"))))
        if event == "reset_end":
            resets.append({**cur, "calls": robot.calls[cur["b"]:]})
        return orig_write(self, event, **payload)

    monkeypatch.setattr(A.Journal, "write", spy_write)
    code, sink, run_dir = run_cli(tmp_path, term, overrides={"native_stop_after": [0, 1, 0, 1]}, sink=sink_ref)
    assert code == A.EXIT_OK, term.shown[-5:]
    assert "Component" in term.asked[0] and stop_calls_first == [False]  # component asked before any runtime connection
    rs = rows(run_dir)
    assert [r["stop_source"] for r in rs] == ["manual_stop", "model_stop_token", "manual_stop", "model_stop_token"]
    assert [r["operator_label"] for r in rs] == ["success", "failure", "success", "failure"]
    assert [r["operator_note"] for r in rs] == ["", "pose a little low", "", ""]
    assert [r["component"] for r in rs] == ["cpu_fan", "cpu_fan", "cpu_fan", "cpu"]
    # donor stop primitive: one call per trial, correct stop_source, BEFORE that trial's label prompt
    assert [s for s, _ in stop_calls] == ["manual_stop", "model_stop_token", "manual_stop", "model_stop_token"]
    labels = [i for i, a in enumerate(term.asked) if "Did the approach succeed" in a]
    assert len(labels) == 4 and all(n <= i for (_, n), i in zip(stop_calls, labels))
    # result saved (summary row + sidecar) BEFORE each of the four post-trial resets
    assert [r["rows"] for r in resets] == [1, 2, 3, 4] and [r["sidecars"] for r in resets] == [1, 2, 3, 4]
    # starts: HOME, then a joystick start (parent = HOME)
    cur_start = json.loads((run_dir / "experiment_a" / "session_start.json").read_text())
    assert cur_start["start_id"] == "start_001_joystick" and cur_start["parent_start_id"] == "start_000_home" and cur_start["created_for_component"] == "cpu_fan"
    starts = {sid: json.loads((run_dir / "experiment_a" / "starts" / f"{sid}.json").read_text()) for sid in ("start_000_home", "start_001_joystick")}
    assert starts["start_001_joystick"]["joints"] != starts["start_000_home"]["joints"]
    assert [sidecar(run_dir, "cpu_fan", i)["start_class"] for i in range(3)] == ["ordinary_home", "ordinary_home", "joystick_near"]
    s_cpu = sidecar(run_dir, "cpu", 0)
    assert s_cpu["start_class"] == "retained_anchor_cross_component" and s_cpu["start"]["start_id"] == "start_001_joystick"
    # the donor reset primitive, retargeted to the session start, for EVERY start (HOME and joystick)
    lift, tol, gtol = donor.collection.POST_TRIAL_LIFT_Z_M, donor.collection.HOME_JOINT_TOL_RAD, donor.collection.HOME_GRIPPER_TOL
    lifts = [kw["pose"][2] for n, kw in sink["robot"].calls if n == "move_linear"]
    assert all(abs((b - a) - lift) < 1e-9 for a, b in zip(lifts, lifts[1:])) and lifts
    moving = [r for r in resets if any(n == "move_linear" for n, _ in r["calls"])]
    assert {r["sid"] for r in moving} == {"start_000_home", "start_001_joystick"}
    for r in moving:
        seq = [n for n, _ in r["calls"] if n in ("servo_stop", "get_tcp_pose_raw", "move_linear", "move_joints", "set_gripper")]
        assert seq == ["servo_stop", "get_tcp_pose_raw", "move_linear", "move_joints", "set_gripper"], seq
        st = starts[r["sid"]]
        assert dict(r["calls"][[n for n, _ in r["calls"]].index("move_joints")][1])["joints"] == pytest.approx(st["joints"])
        assert dict(r["calls"][[n for n, _ in r["calls"]].index("set_gripper")][1])["pos"] == st["gripper"]
    assert max(abs(a - b) for a, b in zip(sink["robot"].q.tolist(), cur_start["joints"])) <= tol and abs(sink["robot"].g - cur_start["gripper"]) <= gtol
    r_last = json.loads((trial_dir(run_dir, "cpu", 0) / "experiment_a_reset.json").read_text())
    assert r_last["return_check"]["ok"] and r_last["return_check"]["joint_tolerance_rad"] == tol
    # correct prompt / native STOP rule after the component switch
    tasks = donor.config.TASK_INSTRUCTIONS
    assert sidecar(run_dir, "cpu_fan", 0)["prompt"] == tasks["cpu_fan"] and s_cpu["prompt"] == tasks["cpu"]
    assert sidecar(run_dir, "cpu_fan", 0)["native_stop_params"]["grip_thresh"] == 0.95 and s_cpu["native_stop_params"] == {"n_consec": 3, "delta_thresh": 0.004, "grip_thresh": 0.97}
    assert [q["prompt"] for q in sink["policy_log"]][-1] == tasks["cpu"]
    # G never reaches the policy; the G-free run records geometry/instance as unknown
    assert all(q["keys"] == REQUEST_KEYS for q in sink["policy_log"])
    assert s_cpu["evaluator_reference"] == {"bound": False, "geometry": "unknown", "target_instance_attribution": "unknown", "used_by_policy": False}
    # nothing global/donor/cell changed
    m = manifest(run_dir)
    assert m["protected_sha256_unchanged"] is True and m["exit_code"] == 0 and m["identity_basis"] == "server_published_identity"
    assert protected_hashes() == before_hash and tree_snapshot(DONOR) == before_donor


def test_only_an_empty_enter_starts_a_trial(tmp_path):
    term = ScriptedTerminal(["1", "x", "go", " 1", " ", "", "1", "", " ", "x", "go", "2x", "Enter", "q"], stops=[S8])
    code, sink, run_dir = run_cli(tmp_path, term)
    assert code == A.EXIT_OK
    assert len(rows(run_dir)) == 1 and sum("=== TRIAL" in s for s in term.shown) == 1
    assert sum("invalid choice" in s for s in term.shown) == 4 + 5  # gate: x go ' 1' ' ' ; menu: ' ' x go 2x Enter
    assert sink["robot"].count("command_joint_state") > 0 and len(sink["policy_log"]) <= 10  # only the one trial ever queried the policy


def test_component_input_is_validated(tmp_path):
    term = ScriptedTerminal(["bogus", "1", "", "1", "", "q"], stops=[S8])
    code, sink, run_dir = run_cli(tmp_path, term)
    assert code == A.EXIT_OK and len(rows(run_dir)) == 1 and sum("unknown component" in s for s in term.shown) == 1


# ---------------------------------------------------------------------------
# halting: fault / q / Ctrl+C / unsettled / failed arrival: never a reset
# ---------------------------------------------------------------------------


def test_policy_fault_halts_without_reset(tmp_path):
    before = protected_hashes()
    code, sink, run_dir = run_cli(tmp_path, ScriptedTerminal(["1", ""]), overrides={"native_stop_after": 0, "fail_at_query": 1})
    assert code == A.EXIT_HALT
    assert not moves_after_last_command(sink["robot"]) and rows(run_dir) == []
    assert "fault during trial" in manifest(run_dir)["halt_reason"] and json.loads((run_dir / "progress.json").read_text())["num_failed"] == 1
    assert_halt_hygiene(run_dir)
    assert protected_hashes() == before


def test_q_is_hard_abort_saved_then_halt_without_reset(tmp_path):
    term = ScriptedTerminal(["1", "", "arm about to hit the board"], stops=[{6: "unsafe_abort"}])
    code, sink, run_dir = run_cli(tmp_path, term, overrides={"native_stop_after": 0})
    assert code == A.EXIT_HALT
    n = names_of(sink["robot"])
    assert "stop_linear" in n and "stop_joints" in n and "speed_stop" in n  # donor full stop stack (q path is the donor's own)
    assert not moves_after_last_command(sink["robot"])
    r = rows(run_dir)
    assert len(r) == 1 and r[0]["stop_source"] == "unsafe_abort" and r[0]["operator_label"] == "unsafe_abort" and r[0]["operator_note"] == "arm about to hit the board"
    assert sidecar(run_dir, "cpu_fan", 0)["hard_abort"] is True and not (trial_dir(run_dir, "cpu_fan", 0) / "experiment_a_reset.json").exists()
    assert_halt_hygiene(run_dir)


def test_ctrl_c_in_rollout_stops_through_a_fresh_client_and_never_resets(tmp_path):
    code, sink, run_dir = run_cli(tmp_path, ScriptedTerminal(["1", ""], stops=[{5: "ctrl_c"}]), overrides={"native_stop_after": 0})
    assert code == A.EXIT_HALT
    assert len(sink["fresh_clients"]) == 1 and sink["fresh_clients"][0].calls == ["speed_stop", "stop_linear", "stop_joints"] and sink["fresh_clients"][0].closed
    n = names_of(sink["robot"])
    assert "stop_linear" not in n and "stop_joints" not in n  # the old (possibly broken) client was not used for the stop
    assert not moves_after_last_command(sink["robot"]) and rows(run_dir) == []
    ev = events(run_dir)
    hs = next(e for e in ev if e["event"] == "hard_stop")
    assert hs["results"] == {"speed_stop": "delivered", "stop_linear": "delivered", "stop_joints": "delivered"} and "reset_begin" not in [e["event"] for e in ev[[e["event"] for e in ev].index("trial_begin"):]]
    assert_halt_hygiene(run_dir)


def test_failed_hard_stop_is_recorded_as_failed_not_done(tmp_path):
    code, sink, run_dir = run_cli(tmp_path, ScriptedTerminal(["1", ""], stops=[{5: "ctrl_c"}]), overrides={"native_stop_after": 0, "stop_client_fail": True})
    assert code == A.EXIT_HALT
    ev = events(run_dir)
    assert "hard_stop" not in [e["event"] for e in ev]
    failed = next(e for e in ev if e["event"] == "hard_stop_failed")
    assert all(v.startswith("failed") for v in failed["results"].values())


@pytest.mark.parametrize("which", ["initial_home", "post_trial_reset"])
def test_ctrl_c_during_a_reset_motion_hard_stops_through_a_fresh_client(tmp_path, capsys, which):
    n_target = 1 if which == "initial_home" else 2
    count = {"2": 0}

    def on_call(name, kw):
        if name == "move_joints":
            count["2"] += 1
            if count["2"] == n_target:
                raise KeyboardInterrupt

    term = ScriptedTerminal(["1", "", "1", ""], stops=[S8])
    code, sink, run_dir = run_cli(tmp_path, term, overrides={"native_stop_after": 0, "on_call": on_call})
    assert code == A.EXIT_HALT
    assert len(sink["fresh_clients"]) == 1 and sink["fresh_clients"][0].calls == ["speed_stop", "stop_linear", "stop_joints"]
    hs = next(e for e in events(run_dir) if e["event"] == "hard_stop")
    assert set(hs["results"].values()) == {"delivered"}
    err = capsys.readouterr().err
    assert "stop delivered" in err and "NO stop delivered" not in err and "issued" not in err
    n = names_of(sink["robot"])
    assert n.count("move_joints") == n_target and n[-1] == "move_joints"  # no motion after the interrupted call
    if which == "post_trial_reset":
        assert len(rows(run_dir)) == 1  # result saved before the reset that was interrupted
    assert "reset_end" not in [e["event"] for e in events(run_dir)]


def test_a_failed_hard_stop_during_reset_is_reported_as_not_delivered(tmp_path, capsys):
    count = {"2": 0}

    def on_call(name, kw):
        if name == "move_joints":
            count["2"] += 1
            if count["2"] == 2:
                raise KeyboardInterrupt

    code, sink, run_dir = run_cli(tmp_path, ScriptedTerminal(["1", "", "1", ""], stops=[S8]), overrides={"native_stop_after": 0, "on_call": on_call, "stop_client_fail": True})
    assert code == A.EXIT_HALT
    err = capsys.readouterr().err
    assert "NO stop delivered" in err and "hard_stop_failed" in [e["event"] for e in events(run_dir)]


def test_ctrl_c_at_the_questionnaire_uses_no_stop_stack_and_no_reset(tmp_path):
    def on_ask(prompt):
        if "Did the approach succeed" in prompt:
            raise KeyboardInterrupt

    code, sink, run_dir = run_cli(tmp_path, ScriptedTerminal(["1", ""], stops=[S8], on_ask=on_ask), overrides={"native_stop_after": 0})
    assert code == A.EXIT_HALT and sink["fresh_clients"] == []
    n = names_of(sink["robot"])
    assert "stop_linear" not in n and "stop_joints" not in n and "speed_stop" not in n[n.index("servo_stop"):] and "servo_stop" in n  # only the donor rollout servo release
    assert not moves_after_last_command(sink["robot"]) and rows(run_dir) == []


def test_ctrl_c_at_the_menu_halts_without_stop_stack_or_reset(tmp_path):
    def on_ask(prompt):
        if prompt.lstrip().startswith("Saved."):
            raise KeyboardInterrupt

    code, sink, run_dir = run_cli(tmp_path, ScriptedTerminal(["1", "", "1", ""], stops=[S8], on_ask=on_ask), overrides={"native_stop_after": 0})
    assert code == A.EXIT_HALT and sink["fresh_clients"] == [] and len(rows(run_dir)) == 1
    n = names_of(sink["robot"])
    assert "stop_linear" not in n and "stop_joints" not in n
    assert n.count("move_joints") == 2  # initial HOME + the one reset after the saved trial; nothing after the menu interrupt
    assert_halt_hygiene(run_dir)


def test_unsettled_arm_saves_result_then_halts_without_reset(tmp_path):
    code, sink, run_dir = run_cli(tmp_path, ScriptedTerminal(["1", "", "1", ""], stops=[S8]), overrides={"native_stop_after": 0, "drift_after_stop": 0.01})
    assert code == A.EXIT_HALT
    assert len(rows(run_dir)) == 1 and rows(run_dir)[0]["operator_label"] == "success"
    sc = sidecar(run_dir, "cpu_fan", 0)
    assert sc["settle"]["ok"] is False and sc["written_before_reset"] is True and not moves_after_last_command(sink["robot"])
    assert_halt_hygiene(run_dir)


def test_failed_arrival_check_halts_and_blocks_next_trial(tmp_path):
    holder = {}
    orig = A.SimRobot.__init__

    def spy(self, *a, **k):  # the terminal hook makes the reset "not arrive"
        orig(self, *a, **k)
        holder["robot"] = self

    def on_ask(prompt):
        if "Notes" in prompt:
            holder["robot"].ignore_move_joints = True

    with mock.patch.object(A.SimRobot, "__init__", spy):
        term = ScriptedTerminal(["1", "", "1", "", ""], stops=[S8], on_ask=on_ask)
        code, sink, run_dir = run_cli(tmp_path, term, overrides={"native_stop_after": 0})
    assert code == A.EXIT_HALT and len(rows(run_dir)) == 1
    rr = json.loads((trial_dir(run_dir, "cpu_fan", 0) / "experiment_a_reset.json").read_text())
    assert rr["return_check"]["ok"] is False
    assert not any(a.lstrip().startswith("Saved.") for a in term.asked)  # no menu, no next trial
    assert "return check failed" in manifest(run_dir)["halt_reason"]


def test_dispatch_is_suppressed_after_an_operator_stop_during_inference(tmp_path):
    term = ScriptedTerminal(["1", "", "1", ""], stops=[{1: "manual_stop"}])  # key lands between inference and dispatch
    code, sink, run_dir = run_cli(tmp_path, term, overrides={"native_stop_after": 0})
    assert code == A.EXIT_OK and rows(run_dir)[0]["stop_source"] == "manual_stop"
    assert "command_joint_state" not in names_of(sink["robot"])  # the already-inferred action was never sent
    trace = [json.loads(x) for x in (trial_dir(run_dir, "cpu_fan", 0) / "action_trace.jsonl").read_text().splitlines()]
    assert any(r["type"] == "dispatch_suppressed" and r["extra"]["dispatch_suppressed"] == "operator_stop_latched" for r in trace)
    assert not any(r["type"] == "executed_action" and (r.get("extra") or {}).get("dispatch_suppressed") for r in trace)


def test_existing_trial_dir_is_refused_before_any_motion(tmp_path):
    base = tmp_path / "out" / "run_r1" / "terminal_stop_heavy__cont9999_u10000" / "adhoc" / "cpu_fan"

    def on_ask(prompt):
        if "Enter = start trial" in prompt:
            (base / "trial_000").mkdir(parents=True, exist_ok=True)

    orig = A.ExperimentASession._next_trial
    with mock.patch.object(A.ExperimentASession, "_next_trial", lambda self: dataclasses.replace(orig(self), trial_index=0)):
        code, sink, run_dir = run_cli(tmp_path, ScriptedTerminal(["1", ""], on_ask=on_ask))
    assert code == A.EXIT_HALT and "already exists" in manifest(run_dir)["halt_reason"]
    assert sink["robot"].count("command_joint_state") == 0 and sink["policy_log"] == []


# ---------------------------------------------------------------------------
# refusals before motion: HOME file, served identity, ports, live gates
# ---------------------------------------------------------------------------


def test_home_sha_mismatch_is_refused_with_no_client_and_no_run_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "EXPECTED_HOME_SHA", "0" * 64)
    term = ScriptedTerminal(["1"])
    code, sink, run_dir = run_cli(tmp_path, term)
    assert code == A.EXIT_REFUSED and sink == {} and not run_dir.exists() and term.asked == []


def test_missing_home_file_is_refused_not_replaced_by_constants(tmp_path):
    fake = tmp_path / "donor"
    (fake / "configs").mkdir(parents=True)
    term = ScriptedTerminal(["1"])
    code, sink, run_dir = run_cli(tmp_path, term, "--donor-root", str(fake))
    assert code == A.EXIT_REFUSED and sink == {} and not run_dir.exists() and term.asked == []


def test_the_startup_identity_probe_websocket_is_closed_on_success_and_failure(tmp_path):
    code, sink, _ = run_cli(tmp_path, ScriptedTerminal(["1", "q"]))
    assert code == A.EXIT_OK and len(sink["probe_policies"]) == 1 and sink["probe_policies"][0].closed
    code, sink, _ = run_cli(tmp_path, ScriptedTerminal(["1", ""]), run_id="r2", overrides={"metadata": {"model_id": "x"}})
    assert code == A.EXIT_REFUSED and len(sink["probe_policies"]) == 1 and sink["probe_policies"][0].closed


def test_arrival_check_record_names_the_home_tolerances_only(tmp_path):
    code, sink, run_dir = run_cli(tmp_path, ScriptedTerminal(["1", "", "1", "", "q"], stops=[S8]), overrides={"native_stop_after": 0})
    rc = json.loads((trial_dir(run_dir, "cpu_fan", 0) / "experiment_a_reset.json").read_text())["return_check"]
    assert "CORRECTOR" not in rc["criterion"] and "HOME_JOINT_TOL_RAD" in rc["criterion"] and rc["joint_tolerance_rad"] == 0.02 and rc["gripper_tolerance"] == 12


def test_wrong_served_model_is_refused_before_any_motion(tmp_path):
    code, sink, run_dir = run_cli(tmp_path, ScriptedTerminal(["1", ""]), overrides={"metadata": {"model_id": "vanilla_sft_other_model"}})
    assert code == A.EXIT_REFUSED
    r = sink["robot"]
    assert r.count("move_joints") == 0 and r.count("move_linear") == 0 and r.count("command_joint_state") == 0 and sink["policy_log"] == []


def test_strict_sim_refuses_metadata_without_identity_fields(tmp_path):
    code, sink, _ = run_cli(tmp_path, ScriptedTerminal(["1", ""]), overrides={"metadata_absent": True})
    assert code == A.EXIT_REFUSED and sink["robot"].count("move_joints") == 0


def test_live_refusals_happen_before_any_client(tmp_path, donor):
    sentinel = mock.MagicMock(side_effect=AssertionError("client constructed"))
    with mock.patch.object(donor.robot_node, "ZMQClientRobot", sentinel), mock.patch.object(donor.camera_node, "ZMQClientCamera", sentinel):
        base = ["--output-root", str(tmp_path / "out"), "--live", "--profile-receipt", str(tmp_path / "n.json")]
        ok = ["--policy-host", "127.0.0.1", "--policy-port", "8000"]
        assert A.main(base + ok, terminal=ScriptedTerminal(["1"]), donor=donor) == A.EXIT_REFUSED  # no --confirm-hardware
        assert A.main(base + ok + ["--confirm-hardware"], terminal=ScriptedTerminal(["1"], tty=False), donor=donor) == A.EXIT_REFUSED  # non-TTY
        assert A.main(base + ["--confirm-hardware"], terminal=ScriptedTerminal(["1"]), donor=donor) == A.EXIT_REFUSED  # host/port not given
        assert A.main(base + ["--confirm-hardware", "--policy-host", "127.0.0.1", "--policy-port", "8010"], terminal=ScriptedTerminal(["1"]), donor=donor) == A.EXIT_REFUSED  # unrelated server
    sentinel.assert_not_called()


def test_live_requires_a_typed_go_before_the_initial_home_move(tmp_path, donor):
    term = ScriptedTerminal(["1", "0"])
    code, sink, run_dir = live_run(tmp_path, donor, term)
    assert code == A.EXIT_REFUSED
    assert sink["robot"].count("move_linear") == 0 and sink["robot"].count("move_joints") == 0 and any("Enter = move to HOME" in a for a in term.asked)


def test_initial_home_enter_confirms_zero_cancels_and_other_text_is_denied(tmp_path, donor):
    # "GO", " ", "y" are NOT confirmations: denied and re-asked, never dispatched
    term = ScriptedTerminal(["1", "GO", " ", "y", "0"])
    code, sink, _ = live_run(tmp_path, donor, term)
    assert code == A.EXIT_REFUSED and sink["robot"].count("move_joints") == 0 and sink["robot"].count("move_linear") == 0
    assert sum("Enter = move to HOME   0 = cancel" in a for a in term.asked) == 4 and sum("invalid choice" in x for x in term.shown) == 3
    tmp2 = tmp_path / "second"
    tmp2.mkdir()
    term2 = ScriptedTerminal(["1", "GO", "", "q"])  # invalid, then Enter confirms; the gate then quits
    code, sink, _ = live_run(tmp2, donor, term2)
    assert code == A.EXIT_OK and sink["robot"].count("move_joints") == 1


def test_launcher_identity_is_enter_or_zero_only(tmp_path, donor):
    term = ScriptedTerminal(["1", "TERMINAL_HEAVY", "0"])
    code, sink, _ = live_run(tmp_path, donor, term, meta="launcher")
    assert code == A.EXIT_REFUSED and sink["robot"].count("move_joints") == 0
    assert any("Enter = T3 banner shows terminal_stop_heavy__cont9999_u10000 and norm OK   0 = cancel" in a for a in term.asked)
    assert sum("invalid choice" in x for x in term.shown) == 1  # the typed word was denied, not accepted


def test_outcome_1_2_3_map_to_the_donor_labels_with_enter_skipped_notes(tmp_path):
    term = ScriptedTerminal(["1", "", "4", "y", "1", "", "", "2", "", "", "", "3", "", "", "", "3", "my note", "q"], stops=[S8, S8, S8, S8])
    code, sink, run_dir = run_cli(tmp_path, term, overrides={"native_stop_after": 0})
    assert code == A.EXIT_OK
    rs = rows(run_dir)
    assert [r["operator_label"] for r in rs] == ["success", "failure", "operator_uncertain_exclude", "operator_uncertain_exclude"]
    assert [r["operator_note"] for r in rs] == ["", "", "operator chose 3 (uncertain); no free-text note", "my note"]
    assert [sidecar(run_dir, "cpu_fan", i)["note_system_generated"] for i in range(4)] == [False, False, True, False]
    assert sum("invalid choice: enter 1, 2 or 3" in x for x in term.shown) == 2  # "4" and "y" re-prompted
    assert any("1 = success   2 = failure   3 = uncertain" in a for a in term.asked)


def test_post_trial_menu_zero_exits_q_is_an_alias_and_the_prompt_text_is_exact(tmp_path):
    term = ScriptedTerminal(["1", "", "1", "", "0"], stops=[S8])
    code, sink, run_dir = run_cli(tmp_path, term)
    assert code == A.EXIT_OK and len(rows(run_dir)) == 1
    menu = next(a for a in term.asked if a.lstrip().startswith("Saved."))
    assert menu.endswith("Enter = repeat cpu_fan   2 = joystick new start (R34 finishes)   3 = change component (keep start)   0 = exit : ")
    assert A.main.__module__  # q alias is exercised throughout the other tests


def test_live_tcp_precheck_failure_is_refused_without_motion(tmp_path, donor):
    code, sink, _ = live_run(tmp_path, donor, ScriptedTerminal(["1", ""]), conn=mock.MagicMock(side_effect=ConnectionRefusedError("no T3")))
    assert code == A.EXIT_REFUSED and sink["policy_log"] == [] and not [n for n in names_of(sink["robot"]) if n.startswith("move") or n == "command_joint_state"]


def test_live_launcher_basis_needs_the_typed_confirmation(tmp_path, donor):
    code, sink, _ = live_run(tmp_path, donor, ScriptedTerminal(["1", "0", ""]), meta="launcher")
    assert code == A.EXIT_REFUSED and sink["robot"].count("move_joints") == 0
    tmp2 = tmp_path / "second"
    tmp2.mkdir()
    term = ScriptedTerminal(["1", "", "", ""], stops=[S8])
    code, sink, run_dir = live_run(tmp2, donor, term, meta="launcher")
    assert code in (A.EXIT_OK, A.EXIT_HALT)
    assert manifest(run_dir)["identity_basis"] == "launcher_norm_check_plus_operator"
    assert json.loads((run_dir / "experiment_a" / "session_meta.json").read_text())["identity_basis"] == "launcher_norm_check_plus_operator"


def test_live_first_return_to_a_new_joystick_start_asks_go_once(tmp_path, donor):
    term = ScriptedTerminal(["1", "", "", "1", "", "2", "", "1", "", "", "", "1", "", "q"], stops=[S8, {}, S8, S8])
    code, sink, run_dir = live_run(tmp_path, donor, term, joystick_factory=lambda: A.SimJoystick())
    assert code == A.EXIT_OK, term.shown[-4:]
    assert sum("First return to the NEW start" in a for a in term.asked) == 1 and len(rows(run_dir)) == 3
    resets = [json.loads((trial_dir(run_dir, "cpu_fan", i) / "experiment_a_reset.json").read_text()) for i in range(3)]
    assert [r["first_use_confirmed"] for r in resets] == [None, True, None]
    assert all(r["return_check"]["joint_tolerance_rad"] == donor.collection.HOME_JOINT_TOL_RAD for r in resets)


def test_live_declined_first_return_halts_after_the_save_with_no_motion(tmp_path, donor):
    term = ScriptedTerminal(["1", "", "", "1", "", "2", "", "1", "", "0"], stops=[S8, {}, S8])
    code, sink, run_dir = live_run(tmp_path, donor, term, joystick_factory=lambda: A.SimJoystick())
    assert code == A.EXIT_HALT and len(rows(run_dir)) == 2 and "declined" in manifest(run_dir)["halt_reason"]
    assert not moves_after_last_command(sink["robot"]) and manifest(run_dir)["current_start"]["start_id"] == "start_001_joystick"  # no HOME substitution


# ---------------------------------------------------------------------------
# joystick: resolver, construct-once, calibration wait, ownership, halts
# ---------------------------------------------------------------------------


def test_guid_resolver_failure_refuses_option_2_and_the_menu_continues(tmp_path):
    made = []

    def resolver():
        raise SystemExit("left-stick GUID not found")

    term = ScriptedTerminal(["1", "", "1", "", "2", "q"], stops=[S8])
    code, sink, run_dir = run_cli(tmp_path, term, joystick_resolver=resolver, joystick_factory=lambda: made.append(1))
    assert code == A.EXIT_OK and made == [] and sink["robot"].count("command_cartesian_velocity") == 0
    assert any("cannot be resolved by GUID" in s for s in term.shown) and (run_dir / "experiment_a" / "session_start.json").exists()
    assert json.loads((run_dir / "experiment_a" / "session_start.json").read_text())["start_id"] == "start_000_home"


def test_agent_is_built_once_waits_hands_off_and_is_closed_at_exit(tmp_path):
    agents = []

    def factory():
        agents.append(A.SimJoystick())
        return agents[-1]

    term = ScriptedTerminal(["1", "", "1", "", "2", "", "1", "", "2", "", "1", "", "q"], stops=[S8, {}, S8, {}, S8])
    code, sink, run_dir = run_cli(tmp_path, term, joystick_factory=factory)
    assert code == A.EXIT_OK and len(agents) == 1 and agents[0].closed
    assert sum("HANDS OFF" in s for s in term.shown) == 1
    assert [e["event"] for e in events(run_dir)].count("joystick_provenance") == 1
    prov = next(e for e in events(run_dir) if e["event"] == "joystick_provenance")
    assert prov["module"].startswith(str(DONOR / "src")) and prov["correction_path"].endswith("button_mapping_stage_b_correction.json") and len(prov["correction_sha256"]) == 64
    assert agents[0].maps.count(str(DONOR / "configs" / "button_mapping_stage_b_correction.json")) == 2 and agents[0].maps[-1] == str(DONOR / "configs" / "button_mapping.json")
    assert json.loads((run_dir / "experiment_a" / "session_start.json").read_text())["start_id"] == "start_002_joystick"


def test_never_calibrating_joystick_is_refused_within_the_bound(tmp_path):
    agents = []

    def factory():
        agents.append(A.SimJoystick(calibrated=False))
        return agents[-1]

    term = ScriptedTerminal(["1", "", "1", "", "2", "q"], stops=[S8])
    t0 = time.time()
    code, sink, run_dir = run_cli(tmp_path, term, joystick_factory=factory, calibration_wait_s=0.3)
    assert code == A.EXIT_OK and time.time() - t0 < 30
    assert agents[0].closed and sink["robot"].count("command_cartesian_velocity") == 0 and any("did not finish calibrating" in s for s in term.shown)


def test_reposition_gripper_speed_first_and_speed_stop_after_the_last_velocity(tmp_path, donor):
    term = ScriptedTerminal(["1", "", "1", "", "2", "", "q"], stops=[S8, {}, S8])
    code, sink, run_dir = run_cli(tmp_path, term, overrides={"native_stop_after": 0}, joystick_factory=lambda: A.SimJoystick(polls_before_finish=40))
    calls = sink["robot"].calls
    n = [x for x, _ in calls]
    gs = n.index("set_gripper_speed")
    assert calls[gs][1]["speed"] == donor.collection.TELEOP_GRIPPER_SPEED == 80 and n.index("command_cartesian_velocity") > gs
    last_v = len(n) - 1 - n[::-1].index("command_cartesian_velocity")
    assert last_v > gs and "speed_stop" in n[last_v + 1:] and "command_cartesian_velocity" not in n[last_v + 1:]


@pytest.mark.parametrize("event", ["home_and_save", "interrupt"])
def test_donor_abort_buttons_halt_the_reposition(tmp_path, event):
    term = ScriptedTerminal(["1", "", "1", "", "2"], stops=[S8, {}])
    code, sink, run_dir = run_cli(tmp_path, term, joystick_factory=lambda: A.SimJoystick(polls_before_finish=10**6, events=[(event, None)]))
    assert code == A.EXIT_HALT and "speed_stop" in names_of(sink["robot"])[-3:]
    assert json.loads((run_dir / "experiment_a" / "session_start.json").read_text())["start_id"] == "start_000_home" and event in manifest(run_dir)["halt_reason"]


def test_reposition_timeout_halts_with_a_full_stop(tmp_path):
    term = ScriptedTerminal(["1", "", "1", "", "2"], stops=[S8, {}])
    code, sink, run_dir = run_cli(tmp_path, term, "--reposition-timeout-s", "0.3", joystick_factory=lambda: A.SimJoystick(polls_before_finish=10**6))
    assert code == A.EXIT_HALT and sink["fresh_clients"] and "stop_linear" in sink["fresh_clients"][0].calls and "not pressed" in manifest(run_dir)["halt_reason"]


def test_q_during_reposition_is_a_hard_abort_without_reset(tmp_path):
    term = ScriptedTerminal(["1", "", "1", "", "2"], stops=[S8, {3: "unsafe_abort"}])
    code, sink, run_dir = run_cli(tmp_path, term, overrides={"native_stop_after": 0}, joystick_factory=lambda: A.SimJoystick(polls_before_finish=10**6))
    assert code == A.EXIT_HALT and sink["fresh_clients"][0].calls == ["speed_stop", "stop_linear", "stop_joints"]
    assert names_of(sink["robot"]).count("move_joints") == 2  # initial HOME + reset after trial 0 only
    assert json.loads((run_dir / "experiment_a" / "session_start.json").read_text())["start_id"] == "start_000_home"


def test_reposition_with_the_real_donor_joystick_agent_releases_ownership(tmp_path, donor, monkeypatch):
    import numpy as np

    JA = donor.joystick.JoystickAgent

    def fake_loop(self):  # no pygame / device: pretend the donor calibration finished after a moment
        time.sleep(0.3)
        self._left_center = np.zeros(8) + 0.0

    monkeypatch.setattr(JA, "_read_loop", fake_loop)
    made = []

    def factory():
        agent = JA(button_map_path=str(DONOR / "configs" / "button_mapping.json"))
        made.append(agent)
        assert agent.resolve_button("R34") != ("system", "finish_recording")  # default map has no finish button
        threading.Timer(0.5, lambda: agent._btn_events.put(("system", "finish_recording"))).start()
        return agent

    term = ScriptedTerminal(["1", "", "1", "", "2", "", "1", "", "q"], stops=[S8, {}, S8])
    code, sink, run_dir = run_cli(tmp_path, term, overrides={"native_stop_after": 0}, joystick_factory=factory)
    assert code == A.EXIT_OK, term.shown[-4:]
    agent = made[0]
    assert agent._running is False  # closed at session exit = ownership released
    assert agent.resolve_button("R34") != ("system", "finish_recording")  # default map restored after the reposition
    n = names_of(sink["robot"])
    assert "command_cartesian_velocity" in n and "speed_stop" in n[n.index("command_cartesian_velocity"):]
    rel = next(e for e in events(run_dir) if e["event"] == "joystick_released")
    corr = JA.__new__(JA)
    corr._button_map = JA._load_button_map(corr, rel["maps"]["correction"])
    assert corr.resolve_button("R34") == ("system", "finish_recording") and corr._button_map["skills"] == {}
    assert json.loads((run_dir / "experiment_a" / "session_start.json").read_text())["start_id"] == "start_001_joystick"


# ---------------------------------------------------------------------------
# G handling, resume, other refusals
# ---------------------------------------------------------------------------


def test_g_is_evaluator_only_and_never_a_wrong_component_g(tmp_path):
    ref = tmp_path / "ref_cpu_fan.json"
    ref.write_text(json.dumps({"component": "cpu_fan", "reference_id": "ref_fan_1", "target_instance_id": "fan_screw_3", "board_id": "new_board"}))
    term = ScriptedTerminal(["1", "", "1", "", "3", "2", "", "1", "", "q"], stops=[S8, S8])
    code, sink, run_dir = run_cli(tmp_path, term, "--reference", f"cpu_fan={ref}", overrides={"native_stop_after": 0})
    assert code == A.EXIT_OK
    fan, ram = sidecar(run_dir, "cpu_fan", 0), sidecar(run_dir, "ram", 0)
    assert fan["evaluator_reference"]["bound"] is True and fan["evaluator_reference"]["reference_id"] == "ref_fan_1" and fan["evaluator_reference"]["used_by_policy"] is False
    assert ram["evaluator_reference"]["bound"] is False and ram["evaluator_reference"]["geometry"] == "unknown"
    assert all(q["keys"] == REQUEST_KEYS for q in sink["policy_log"]) and "fan_screw_3" not in json.dumps(sink["policy_log"])
    wrong = tmp_path / "ref_wrong.json"
    wrong.write_text(json.dumps({"component": "ram", "reference_id": "x"}))
    code2, sink2, _ = run_cli(tmp_path, ScriptedTerminal(["1"]), "--reference", f"cpu_fan={wrong}", run_id="r2")
    assert code2 == A.EXIT_REFUSED and sink2 == {}


def test_output_root_and_existing_run_are_refused(tmp_path):
    out = ["--sim", "--run-id", "x", "--profile-receipt", str(tmp_path / "n.json")]
    assert A.main(["--output-root", str(DONOR / "data" / "expA_must_not_exist")] + out, terminal=ScriptedTerminal(["1"])) == A.EXIT_REFUSED
    assert not (DONOR / "data" / "expA_must_not_exist").exists()
    code, _, run_dir = run_cli(tmp_path, ScriptedTerminal(["q"]), run_id="dup")
    assert code == A.EXIT_OK
    run_dir.mkdir(parents=True, exist_ok=True)
    assert run_cli(tmp_path, ScriptedTerminal(["q"]), run_id="dup")[0] == A.EXIT_REFUSED


def test_quit_at_component_menu_makes_no_connection(tmp_path):
    code, sink, run_dir = run_cli(tmp_path, ScriptedTerminal(["q"]))
    assert code == A.EXIT_OK and sink == {} and not run_dir.exists()


def test_resume_reenters_with_the_persisted_start_and_continues_numbering(tmp_path):
    term = ScriptedTerminal(["1", "", "1", "", "2", "", "1", "", "q"], stops=[S8, {}, S8])
    code, sink, run_dir = run_cli(tmp_path, term, overrides={"native_stop_after": 0, "joystick": {"polls_before_finish": 40}})
    assert code == A.EXIT_OK
    cur = json.loads((run_dir / "experiment_a" / "session_start.json").read_text())
    assert cur["start_id"] == "start_001_joystick"
    term2 = ScriptedTerminal(["1", "", "1", "", "q"], stops=[S8])
    sink2 = {}
    argv = ["--output-root", str(tmp_path / "out"), "--run-id", "r1", "--sim", "--resume", "--settle-timeout-s", "0.4", "--profile-receipt", str(tmp_path / "n.json")]
    code2 = A.main(argv, terminal=term2, sim_sink=sink2, sim_overrides={"fast": True, "native_stop_after": 0, "start_q": cur["joints"], "start_gripper": cur["gripper"]})
    assert code2 == A.EXIT_OK, term2.shown[-4:]
    assert sidecar(run_dir, "cpu_fan", 2)["start"]["start_id"] == "start_001_joystick"
    sink3 = {}
    code3 = A.main(argv, terminal=ScriptedTerminal(["1"]), sim_sink=sink3, sim_overrides={"fast": True, "start_q": [0.0] * 6})
    assert code3 == A.EXIT_REFUSED and sink3["robot"].count("move_joints") == 0  # arm elsewhere: refused, not silently re-homed


# ---------------------------------------------------------------------------
# prototype demotion (compat) and the real keyboard
# ---------------------------------------------------------------------------


def test_probe_cli_does_not_advertise_the_prototype_session(monkeypatch):
    from frontier_disassembly import probe

    monkeypatch.delenv(probe.PROTOTYPE_SESSION_ENV, raising=False)
    assert list(probe.build_parser()._subparsers._group_actions[0].choices) == ["show-config", "run"]
    monkeypatch.setenv(probe.PROTOTYPE_SESSION_ENV, "1")
    assert "session" in probe.build_parser()._subparsers._group_actions[0].choices


class PtyDriven(A.TerminalIO):
    """REAL TerminalIO on a REAL pty slave; a feeder writes scripted keystrokes to the master."""

    def __init__(self, fd, master, answers, stop_delays):
        super().__init__(fd=fd, out=io.StringIO())
        self.master, self.answers, self.stop_delays, self.asked, self.keys_entered = master, list(answers), list(stop_delays), [], 0

    def ask(self, prompt):
        self.asked.append(prompt)
        if not self.answers:
            return None
        threading.Timer(0.3, os.write, (self.master, (self.answers.pop(0) + "\n").encode())).start()
        return super().ask(prompt)

    @contextlib.contextmanager
    def keys(self):
        self.keys_entered += 1
        d = self.stop_delays.pop(0) if self.stop_delays else None
        with super().keys():
            if d is not None:
                threading.Timer(d, os.write, (self.master, b"s")).start()
            yield


def test_in_process_pty_stray_enter_during_reset_does_not_start_the_next_trial(tmp_path):
    import pty

    master, slave = pty.openpty()
    term = None
    try:
        def on_call(name, kw):
            if name == "move_joints" and term is not None and term.keys_entered:  # the post-trial reset
                os.write(master, b"\n\n")

        term = PtyDriven(slave, master, ["1", "", "1", "", "q"], [0.6])
        code, sink, run_dir = run_cli(tmp_path, term, overrides={"native_stop_after": 0, "fast": False, "on_call": on_call})
    finally:
        os.close(master)
        os.close(slave)
    assert code == A.EXIT_OK
    assert len(rows(run_dir)) == 1 and rows(run_dir)[0]["stop_source"] == "manual_stop"  # the real single `s` byte stopped it
    assert sink["robot"].count("move_joints") == 2 and sum(a.lstrip().startswith("Saved.") for a in term.asked) == 1  # the menu got `q`, not the stray Enter


def _pty_session(tmp_path, run_id, extra=()):
    import fcntl
    import pty
    import select as sel
    import termios

    out_root = tmp_path / "out"
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    master, slave = pty.openpty()

    def pre():
        os.setsid()
        fcntl.ioctl(slave, termios.TIOCSCTTY, 0)  # the slave becomes the controlling tty: ^C is a real SIGINT

    proc = subprocess.Popen([str(TELE_PY), "-B", "-m", "frontier_disassembly.experiment_a", "--output-root", str(out_root), "--run-id", run_id, "--sim", "--sim-native-stop-after", "0",
                             "--profile-receipt", str(tmp_path / "none.json"), *extra], stdin=slave, stdout=slave, stderr=slave, env=env, cwd=str(REPO), close_fds=True, preexec_fn=pre)
    os.close(slave)
    buf = bytearray()

    def expect(text, timeout=25.0):
        end = time.time() + timeout
        while time.time() < end:
            if text.encode() in buf:
                return
            if sel.select([master], [], [], 0.1)[0]:
                try:
                    chunk = os.read(master, 4096)
                except OSError:
                    break
                buf.extend(chunk)
            elif proc.poll() is not None and text.encode() not in buf:
                break
        proc.kill()
        raise AssertionError(f"waiting for {text!r}; tail={bytes(buf[-500:])!r}")

    return proc, master, buf, expect, out_root / f"run_{run_id}"


@pytest.mark.skipif(not TELE_PY.is_file(), reason="tele interpreter absent")
def test_real_pty_single_key_stop_buffered_input_discarded_stray_enter_ignored(tmp_path):
    before = {rel: A.sha256_file(DONOR / rel) for rel in A.HASHED_DONOR_FILES}
    proc, master, buf, expect, run_dir = _pty_session(tmp_path, "pty", ("--use-current-t3",))
    try:
        expect("Component (number or name")
        os.write(master, b"1\n")
        expect("Enter = start trial")
        os.write(master, b"\n")
        expect("s = stop (no Enter)")
        time.sleep(1.2)  # a few real control steps
        os.write(master, b"s")  # a single key, no Enter
        os.write(master, b"1\n")  # typed-ahead answer must be discarded, not accepted
        expect("Did the approach succeed?")
        time.sleep(0.5)
        assert b"Notes (optional" not in buf  # the buffered y did not answer the question
        os.write(master, b"2\n")
        expect("Notes (optional")
        os.write(master, b"pty note\n")
        os.write(master, b"\n")  # stray Enter while the reset runs
        expect("Saved. Arm is at start")
        time.sleep(1.0)
        assert buf.count(b"=== TRIAL") == 1  # the stray Enter did not start trial 2
        os.write(master, b"q\n")
        assert proc.wait(timeout=20) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        os.close(master)
    rs = rows(run_dir)
    assert len(rs) == 1 and rs[0]["stop_source"] == "manual_stop" and rs[0]["operator_label"] == "failure" and rs[0]["operator_note"] == "pty note"
    assert manifest(run_dir)["protected_sha256_unchanged"] is True and {rel: A.sha256_file(DONOR / rel) for rel in A.HASHED_DONOR_FILES} == before


@pytest.mark.skipif(not TELE_PY.is_file(), reason="tele interpreter absent")
def test_real_pty_s_sent_immediately_after_the_stop_ready_line_is_never_lost(tmp_path):
    """Regression: the stop-ready line used to be printed BEFORE cbreak/flush, so an immediate `s` was dropped. 20 trials, no sleeps."""
    n = 20
    proc, master, buf, expect, run_dir = _pty_session(tmp_path, "race", ("--use-current-t3",))

    def count_reaches(text, k, timeout=40.0):
        import select as sel

        end = time.time() + timeout
        while time.time() < end:
            if buf.count(text.encode()) >= k:
                return
            if sel.select([master], [], [], 0.05)[0]:
                buf.extend(os.read(master, 4096))
        proc.kill()
        raise AssertionError(f"waiting for {k}x {text!r}; tail={bytes(buf[-500:])!r}")

    try:
        expect("Component (number or name")
        os.write(master, b"1\n")
        count_reaches("Enter = start trial", 1)
        for i in range(1, n + 1):
            os.write(master, b"\n")  # Enter: start the trial (first gate, then the menu's repeat)
            os.write(master, b"1\n")  # stale answer typed BEFORE the stop-ready line: must be flushed, never used
            count_reaches("s = stop (no Enter)", i)
            os.write(master, b"s")  # immediately after the stop-ready line
            count_reaches("Did the approach succeed?", i)
            os.write(master, b"2\n")
            count_reaches("Notes (optional", i)
            os.write(master, b"\n")
            count_reaches("Saved. Arm is at start", i)
        os.write(master, b"q\n")
        assert proc.wait(timeout=30) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        os.close(master)
    rs = rows(run_dir)
    assert len(rs) == n and {r["stop_source"] for r in rs} == {"manual_stop"} and {r["operator_label"] for r in rs} == {"failure"}  # the stale y was never an answer


@pytest.mark.skipif(not TELE_PY.is_file(), reason="tele interpreter absent")
def test_real_pty_ctrl_c_halts_without_reset(tmp_path):
    before = {rel: A.sha256_file(DONOR / rel) for rel in A.HASHED_DONOR_FILES}
    proc, master, buf, expect, run_dir = _pty_session(tmp_path, "ctrlc", ("--use-current-t3",))
    try:
        expect("Component (number or name")
        os.write(master, b"1\n")
        expect("Enter = start trial")
        os.write(master, b"\n")
        expect("s = stop (no Enter)")
        time.sleep(0.8)
        os.write(master, b"\x03")  # real Ctrl+C through the line discipline (ISIG on in cbreak)
        assert proc.wait(timeout=20) == 3
    finally:
        if proc.poll() is None:
            proc.kill()
        os.close(master)
    ev = [e["event"] for e in events(run_dir)]
    assert "hard_stop" in ev and ev.count("reset_begin") == 0 and "halt" in ev and rows(run_dir) == []
    assert manifest(run_dir)["protected_sha256_unchanged"] is True and {rel: A.sha256_file(DONOR / rel) for rel in A.HASHED_DONOR_FILES} == before
