"""v2 shared cell I/O: real-PTY terminal lifecycle, real collection-runtime JoystickAgent against an inert pygame stub,
src-shadowing refusal and recorder-owned observation connections. CPU only; no sockets, no devices."""
from __future__ import annotations

import json
import os
import pty
import select
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from frontier_disassembly import cell as C
from frontier_disassembly import geometry as G
from test_cell import EXAMPLE_CELL, TEST_TRANSFORM, bound_cell_raw

REPO = Path(__file__).resolve().parents[1]
COLLECTION = Path(os.environ.get("COLLECTION_ROOT", REPO.parent / "collection-runtime"))
PY = sys.executable


def _env(*extra_paths: Path) -> dict:
    parts = [str(p) for p in extra_paths] + [str(REPO / "src")]
    return dict(os.environ, PYTHONPATH=os.pathsep.join(parts), CUDA_VISIBLE_DEVICES="")


# ---------------------------------------------------------------------------
# TerminalOperator through a real PTY
# ---------------------------------------------------------------------------

PTY_CHILD = textwrap.dedent(
    """
    import fcntl, os, sys, termios, time
    from frontier_disassembly.cell import TerminalOperator

    def ev(text):
        os.write(1, (text + "\\n").encode())

    mode = sys.argv[1]
    os.setsid()
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)  # the PTY slave is this process's controlling terminal (so ^C is a real SIGINT)
    op = TerminalOperator(fd=0, out=open(os.devnull, "w"))
    assert op.is_tty()
    before = termios.tcgetattr(0)

    def canon(a):
        return int(bool(a[3] & termios.ICANON))

    ev("READY canon=%d" % canon(before))
    if mode == "single_key":
        got = None
        with op.keys():
            ev("INKEYS canon=%d" % canon(termios.tcgetattr(0)))
            deadline = time.time() + 15
            while time.time() < deadline and got is None:
                got = op.poll()
                time.sleep(0.01)
        after = termios.tcgetattr(0)
        ev("GOT %s restored=%d canon=%d" % (got, int(after == before), canon(after)))
    elif mode == "buffered_line":
        with op.keys():
            ev("INKEYS canon=%d" % canon(termios.tcgetattr(0)))
            time.sleep(1.0)  # typed-ahead input arrives while nobody polls (the motion phase)
        ev("ASKING")
        ans = op.ask("Outcome? ")
        ev("ANSWER %r" % ans)
    elif mode == "raise_in_keys":
        try:
            with op.keys():
                ev("INKEYS canon=%d" % canon(termios.tcgetattr(0)))
                raise KeyboardInterrupt
        except KeyboardInterrupt:
            pass
        after = termios.tcgetattr(0)
        ev("RESTORED restored=%d canon=%d" % (int(after == before), canon(after)))
    elif mode == "real_ctrl_c":
        try:
            with op.keys():
                ev("INKEYS canon=%d" % canon(termios.tcgetattr(0)))
                time.sleep(20)
        except KeyboardInterrupt:
            ev("KEYBOARDINTERRUPT")
        after = termios.tcgetattr(0)
        ev("RESTORED restored=%d canon=%d" % (int(after == before), canon(after)))
    """
)


class PtyChild:
    def __init__(self, tmp_path: Path, mode: str):
        script = tmp_path / "pty_child.py"
        script.write_text(PTY_CHILD)
        self.master, slave = pty.openpty()
        self.proc = subprocess.Popen([PY, str(script), mode], stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_env())
        os.close(slave)
        self._buf = b""

    def next_event(self, timeout: float = 15.0) -> str | None:
        deadline = time.time() + timeout
        while b"\n" not in self._buf:
            left = deadline - time.time()
            if left <= 0:
                return None
            r, _, _ = select.select([self.proc.stdout], [], [], left)
            if not r:
                return None
            chunk = os.read(self.proc.stdout.fileno(), 4096)
            if not chunk:
                return None
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return line.decode()

    def expect(self, prefix: str, timeout: float = 15.0) -> str:
        ev = self.next_event(timeout)
        if ev is None or not ev.startswith(prefix):
            self.proc.kill()
            err = self.proc.stderr.read().decode(errors="replace")
            raise AssertionError(f"expected event {prefix!r}, got {ev!r}; stderr:\n{err}")
        return ev

    def send(self, data: bytes) -> None:
        os.write(self.master, data)

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait(timeout=5)
        finally:
            for fd in (self.master,):
                try:
                    os.close(fd)
                except OSError:
                    pass
            for f in (self.proc.stdout, self.proc.stderr):
                if f:
                    f.close()


@pytest.fixture
def pty_child(tmp_path):
    made: list[PtyChild] = []

    def make(mode: str) -> PtyChild:
        c = PtyChild(tmp_path, mode)
        made.append(c)
        return c

    yield make
    for c in made:
        c.close()


def test_pty_single_s_byte_without_newline_is_returned_by_poll(pty_child):
    c = pty_child("single_key")
    assert c.expect("READY canon=1")
    assert c.expect("INKEYS canon=0")  # cbreak while keys() is active
    c.send(b"s")  # one byte, NO newline
    ev = c.expect("GOT s")
    assert "restored=1" in ev and "canon=1" in ev


def test_pty_buffered_line_typed_during_keys_does_not_answer_next_ask(pty_child):
    c = pty_child("buffered_line")
    c.expect("READY")
    c.expect("INKEYS")
    c.send(b"y\n")  # typed while the motion phase is not reading
    c.expect("ASKING", timeout=10)
    assert c.next_event(timeout=0.6) is None, "the stale 'y\\n' must have been flushed, not consumed as the answer"
    c.send(b"n\n")
    assert c.expect("ANSWER").endswith("'n'")


def test_pty_attributes_restored_when_keys_exits_by_exception(pty_child):
    c = pty_child("raise_in_keys")
    c.expect("READY")
    c.expect("INKEYS canon=0")
    ev = c.expect("RESTORED")
    assert "restored=1" in ev and "canon=1" in ev


def test_pty_real_ctrl_c_is_kept_as_keyboard_interrupt_and_restores_attributes(pty_child):
    c = pty_child("real_ctrl_c")
    c.expect("READY")
    c.expect("INKEYS canon=0")
    c.send(b"\x03")  # ISIG stays on in cbreak: a real SIGINT from the PTY line discipline
    c.expect("KEYBOARDINTERRUPT")
    ev = c.expect("RESTORED")
    assert "restored=1" in ev and "canon=1" in ev


def test_terminal_operator_reads_lines_from_a_pipe_without_a_tty():
    r, w = os.pipe()
    os.write(w, b"hello world\nsecond\n")
    os.close(w)
    op = C.TerminalOperator(fd=r, out=open(os.devnull, "w"))
    assert not op.is_tty()
    with op.keys():
        assert op.poll() is None  # no single-key polling without a TTY
    assert op.ask("> ") == "hello world"
    assert op.ask("> ") == "second"
    assert op.ask("> ") is None  # EOF
    os.close(r)


# ---------------------------------------------------------------------------
# Observer ownership (sim)
# ---------------------------------------------------------------------------


def test_sim_observer_is_distinct_from_the_motion_and_main_clients(tmp_path):
    raw = bound_cell_raw()
    p = tmp_path / "cell.json"
    p.write_text(json.dumps(raw))
    cell = C.load_cell_config(p)
    clients = C.build_sim_clients(cell)
    obs = C.build_sim_observer(cell, clients)
    assert obs.owner == "recorder" and obs.mode == "sim"
    assert obs.obs is not clients.obs and obs.obs is not clients.robot
    assert all(obs.cameras[n] is not clients.cameras[n] for n in ("wrist", "base"))
    clients.robot.get_observations()
    obs.obs.get_observations()
    # the read-only view never touches the motion client's call log; calls are attributed to threads
    assert [m for m, _ in clients.robot.calls] == ["get_observations"]
    assert len(clients.robot.call_threads) == len(clients.robot.calls)
    assert obs.obs.calls and obs.obs.calls[0][0] == "get_observations"
    obs.close()
    assert obs.obs.closed and all(c.closed for c in obs.cameras.values())
    assert not clients.robot.closed  # closing the recorder's connections never closes the motion client


# ---------------------------------------------------------------------------
# Real collection-runtime JoystickAgent, inert pygame stub, subprocess
# ---------------------------------------------------------------------------

PYGAME_STUB = textwrap.dedent(
    '''
    """Inert pygame stand-in: two scripted sticks, no device, no SDL."""
    import os, time

    _T0 = [None]
    LEFT_GUID = os.environ["STUB_LEFT_GUID"]
    RIGHT_GUID = os.environ["STUB_RIGHT_GUID"]
    DEFLECT_AFTER = float(os.environ.get("STUB_DEFLECT_AFTER", "2.0"))
    PRESS_AFTER = float(os.environ.get("STUB_PRESS_AFTER", "2.8"))


    def _t():
        if _T0[0] is None:
            _T0[0] = time.time()
        return time.time() - _T0[0]


    class _Event:
        @staticmethod
        def pump():
            return None


    event = _Event()


    class _Joy:
        def __init__(self, guid, name, side):
            self._guid, self._name, self._side = guid, name, side

        def init(self):
            return None

        def get_guid(self):
            return self._guid

        def get_name(self):
            return self._name

        def get_numaxes(self):
            return 8

        def get_numbuttons(self):
            return 40

        def get_axis(self, i):
            if self._side == "left" and i == 0 and _t() >= DEFLECT_AFTER:
                return 0.6  # scripted +X deflection AFTER the agent's calibration window
            return 0.0

        def get_button(self, i):
            return bool(self._side == "right" and i == 34 and _t() >= PRESS_AFTER)  # R34


    # deliberately swapped order: index 0 is the RIGHT stick, so only the GUID resolver gets this right
    _STICKS = [_Joy(RIGHT_GUID, "stub right", "right"), _Joy(LEFT_GUID, "stub left", "left")]


    class _JoystickModule:
        @staticmethod
        def init():
            _t()

        @staticmethod
        def quit():
            return None

        @staticmethod
        def get_count():
            return len(_STICKS)

        @staticmethod
        def Joystick(i):
            return _STICKS[i]


    joystick = _JoystickModule()


    def init():
        _t()


    def quit():
        return None
    '''
)

JOY_RUNNER = textwrap.dedent(
    """
    import json, sys, time
    import numpy as np
    from pathlib import Path
    import pygame
    from frontier_disassembly import cell as C
    from frontier_disassembly import geometry as G

    mode = sys.argv[1]
    root = sys.argv[2]
    out = Path(sys.argv[3])
    tf = G.FixedTcpTransform.from_dict(json.loads(sys.argv[4]))
    home = json.loads(sys.argv[5])
    result = {"pygame_file": getattr(pygame, "__file__", None)}

    if mode == "foreign_src":
        foreign = Path(sys.argv[6])
        sys.path.insert(0, str(foreign))
        import src  # a DIFFERENT root's 'src' package, imported before anything canonical
        result["foreign_src_path"] = [str(p) for p in src.__path__]
        for name, fn in (
            ("load_class", lambda: C.load_canonical_joystick_class(root)),
            ("owner", lambda: C.LiveJoystickOwner(C.FakeRobot(home, tf), root, default_button_map=root + "/configs/button_mapping.json", correction_button_map=root + "/configs/button_mapping_collection_correction.json").run_until_finish(C.ScriptedOperator(), C.Journal(out / "j_foreign.jsonl"))),
            ("live_observer", lambda: C.build_live_observer(C.CellConfig(raw={"donor_root": root}), confirm_hardware=True, problems_fn=lambda: [])),
            ("live_clients", lambda: C.build_live_clients(C.CellConfig(raw={"donor_root": root}), [], confirm_hardware=True, problems_fn=lambda: [])),
        ):
            try:
                fn()
                result[name] = "NO_REFUSAL"
            except C.CellFault as exc:
                result[name] = "CellFault:" + str(exc)
        result["zmq_imported"] = "zmq" in sys.modules
        result["canonical_comms_imported"] = any(m.startswith("src.comms") or m.startswith("src.agents") for m in sys.modules)
    else:
        JA, prov = C.load_canonical_joystick_class(root)
        created = []
        orig_init = JA.__init__

        def spy_init(self, *a, **k):
            orig_init(self, *a, **k)
            created.append((self, dict(k)))

        JA.__init__ = spy_init
        reloads = []
        orig_reload = JA.reload_button_map

        def spy_reload(self, path):
            reloads.append(path)
            return orig_reload(self, path)

        JA.reload_button_map = spy_reload
        robot = C.FakeRobot(home, tf)
        cmds = []
        owner = C.LiveJoystickOwner(robot, root, default_button_map=root + "/configs/button_mapping.json", correction_button_map=root + "/configs/button_mapping_collection_correction.json", rate_hz=50.0, max_seconds=30.0, command_log=cmds.append)
        journal = C.Journal(out / "j.jsonl")
        t0 = time.time()
        receipt = owner.run_until_finish(C.ScriptedOperator(), journal)
        result["elapsed_s"] = time.time() - t0
        agent, kwargs = created[0]
        result.update({
            "receipt": receipt,
            "constructed_with": kwargs,
            "reloads": reloads,
            "agent_running_flag": agent._running,
            "agent_thread_alive": agent._thread.is_alive(),
            "agent_map_skills_after": agent._button_map["skills"],
            "agent_map_system_R34_after": agent._button_map["system"].get("R34"),
            "velocity_calls": [c[1]["velocity"] for c in robot.calls if c[0] == "command_cartesian_velocity"],
            "n_commands_logged": len(cmds),
            "first_nonzero_logged_velocity": next((c["velocity"] for c in cmds if any(abs(v) > 1e-9 for v in c["velocity"])), None),
            "journal_events": [json.loads(l)["event"] for l in (out / "j.jsonl").read_text().splitlines()],
        })
    (out / "result.json").write_text(json.dumps(result, default=str))
    """
)


def _run_joy(tmp_path: Path, mode: str, extra: list[str] | None = None) -> dict:
    stub_dir = tmp_path / "stub"
    (stub_dir / "pygame").mkdir(parents=True, exist_ok=True)
    (stub_dir / "pygame" / "__init__.py").write_text(PYGAME_STUB)
    runner = tmp_path / "joy_runner.py"
    runner.write_text(JOY_RUNNER)
    out = tmp_path / f"out_{mode}"
    out.mkdir()
    guids = json.loads((COLLECTION / "configs" / "joystick_mapping.json").read_text())
    env = _env(stub_dir)
    env["STUB_LEFT_GUID"], env["STUB_RIGHT_GUID"] = guids["left"], guids["right"]
    home = bound_cell_raw()["home"]["joints_rad"]
    cmd = [PY, str(runner), mode, str(COLLECTION), str(out), json.dumps(TEST_TRANSFORM), json.dumps(home), *(extra or [])]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(tmp_path), timeout=120)
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"
    return json.loads((out / "result.json").read_text())


@pytest.mark.skipif(not (COLLECTION / "src" / "agents" / "joystick_agent.py").exists(), reason="canonical collection-runtime not present")
def test_real_collection_runtime_joystick_agent_with_inert_pygame_stub_finishes_on_r34(tmp_path):
    res = _run_joy(tmp_path, "real_agent")
    # the stub, not a real pygame, supplied the devices
    assert res["pygame_file"].startswith(str(tmp_path / "stub"))
    rc = res["receipt"]
    assert rc["finish_event"] == "finish_recording"  # R34 resolved through the CORRECTION map's system section
    assert rc["finish_event_at"] is not None
    assert rc["button_map_restored"] is True and rc["agent_closed"] is True and rc["closed"] is True
    # canonical provenance: module, resolver, GUID mapping and both maps live under collection-runtime with matching SHA-256
    prov = rc["provenance"]
    for key, sha_key, rel in (
        ("module_file", "module_sha256", "src/agents/joystick_agent.py"),
        ("resolver_file", "resolver_sha256", "src/agents/joystick_resolver.py"),
        ("stick_guid_mapping", "stick_guid_mapping_sha256", "configs/joystick_mapping.json"),
        ("default_button_map", "default_button_map_sha256", "configs/button_mapping.json"),
        ("correction_button_map", "correction_button_map_sha256", "configs/button_mapping_collection_correction.json"),
    ):
        assert prov[key] == str((COLLECTION / rel).resolve()), key
        assert prov[sha_key] == C.file_sha256(COLLECTION / rel), key
    assert prov["donor_root"] == str(COLLECTION.resolve())
    # construction used the correction-only map (the skill-bound default map was never live), then restored default, then closed
    assert res["constructed_with"]["button_map_path"].endswith("button_mapping_collection_correction.json")
    assert [Path(p).name for p in res["reloads"]] == ["button_mapping.json"]
    default_map = json.loads((COLLECTION / "configs" / "button_mapping.json").read_text())
    assert res["agent_map_skills_after"] == default_map["skills"]
    assert res["agent_running_flag"] is False and res["agent_thread_alive"] is False
    # the scripted left-stick deflection reached the motion client only as a base-frame velocity command (GUID-resolved stick)
    vel = res["first_nonzero_logged_velocity"]
    assert vel is not None and vel[0] > 0 and all(abs(v) < 1e-9 for v in vel[1:])
    assert res["n_commands_logged"] == len(res["velocity_calls"]) > 0
    assert "joystick_owner_enabled" in res["journal_events"] and res["journal_events"][-1] == "joystick_owner_finish"


@pytest.mark.skipif(not (COLLECTION / "src" / "agents" / "joystick_agent.py").exists(), reason="canonical collection-runtime not present")
def test_foreign_src_package_already_imported_is_refused_everywhere(tmp_path):
    foreign = tmp_path / "foreign_root"
    (foreign / "src").mkdir(parents=True)
    (foreign / "src" / "__init__.py").write_text("")
    res = _run_joy(tmp_path, "foreign_src", [str(foreign)])
    for name in ("load_class", "owner", "live_observer", "live_clients"):
        assert res[name].startswith("CellFault:") and "shadowing" in res[name], (name, res[name])
    assert res["foreign_src_path"] == [str(foreign / "src")]
    # refusal happens before any donor/zmq import
    assert res["zmq_imported"] is False and res["canonical_comms_imported"] is False


def test_fake_joystick_owner_reports_finish_time_and_logs_commands_with_injected_clock(tmp_path):
    clk = [100.0]

    def now():
        clk[0] += 0.001
        return clk[0]

    tf = G.FixedTcpTransform.from_dict(TEST_TRANSFORM)
    robot = C.FakeRobot(bound_cell_raw()["home"]["joints_rad"], tf)
    log: list[dict] = []
    owner = C.FakeJoystickOwner(robot, moves=[([0.0, 0.0, -0.01, 0, 0, 0], 0.2)], command_log=log.append, clock=now)
    rc = owner.run_until_finish(C.ScriptedOperator(), C.Journal(tmp_path / "fj.jsonl"))
    assert rc["finish_event"] == "finish_recording" and rc["finish_event_at"] > 100.0
    assert log and all(0 < e["t"] < rc["finish_event_at"] for e in log)
    assert all(e["type"] == "velocity" for e in log)
